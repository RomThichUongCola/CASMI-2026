"""Vá engine để thêm bể ứng viên PubChem tier-2 (7,23 triệu cấu trúc, có sẵn FP).

Cơ chế: bể ứng viên của engine-2 = các cấu trúc lấy theo cửa sổ khối lượng quanh
khối lượng trung tính của phân tử truy vấn (±10 ppm, dự phòng ±30 ppm). Nên chỉ cần
thêm các cấu trúc nằm trong cửa sổ đó — như vậy nạp 6,3 GB fingerprint là không cần.

Vá ba chỗ trong `casmi_engine.py` (nhúng trong ô ENG_FILES):
  1. build_pool nhận thêm tham số qmass (khối lượng trung tính của các phân tử truy vấn).
  2. Thêm khối nối bể tier2, chỉ giữ dòng trong cửa sổ ±35 ppm.
  3. main() tính qmass trước khi dựng bể, và xoá đoạn đọc lại test.parquet trùng lặp.
"""

from __future__ import annotations

import argparse
import ast
import json
import shutil
from pathlib import Path

TIER2_BLOCK = r'''
    # ADDED (ours): PubChem tier-2 (ngdminh31/casmi26-pubchem-tier2-fp-public) — 7,231,264
    # cấu trúc PubChem với fingerprint 6930-bit đóng gói sẵn (cùng định dạng với COCONUT).
    # Chỉ giữ cấu trúc nằm trong cửa sổ khối lượng của các phân tử truy vấn (±35 ppm, rộng
    # hơn cửa sổ dùng thật ±10/±30 ppm) để không phải nạp 6.3 GB vào RAM.
    try:
        td = os.path.dirname(find("tier2_fp.npy"))
        tmass = np.load(os.path.join(td, "tier2_mass.npy"))
        tmeta = pickle.load(open(os.path.join(td, "tier2_meta.pkl"), "rb"))
        tkeys = tmeta["keys"]; tsmi = tmeta["smiles"]
        assert len(tmass) == len(tkeys) == len(tsmi), (len(tmass), len(tkeys), len(tsmi))
        if qmass is not None and len(qmass):
            qs = np.sort(np.asarray(qmass, np.float64))
            pos = np.searchsorted(qs, tmass)
            lo_i = np.clip(pos - 1, 0, len(qs) - 1); hi_i = np.clip(pos, 0, len(qs) - 1)
            near = np.minimum(qs[lo_i], qs[hi_i])
            keep = np.abs(tmass - near) <= near * 35e-6
        else:
            keep = np.ones(len(tmass), bool)
        idx = np.where(keep)[0]
        seen = set(co_keys)
        fresh = np.asarray([i for i in idx if tkeys[i] not in seen], np.int64)
        log(f"+ PubChem tier-2: {len(idx):,} trong cửa sổ, {len(fresh):,} cấu trúc mới")
        if len(fresh):
            _t2fp = np.load(os.path.join(td, "tier2_fp.npy"), mmap_mode="r")
            _fp = np.vstack([co_fp, np.asarray(_t2fp[fresh])])
            _ms = np.concatenate([co_mass, tmass[fresh]])
            _ks = np.concatenate([co_keys, np.asarray([tkeys[i] for i in fresh], dtype=object)])
            _sm = np.concatenate([co_smi, np.asarray([tsmi[i] for i in fresh], dtype=object)])
            assert len(_fp) == len(_ms) == len(_ks) == len(_sm), (len(_fp), len(_ms), len(_ks), len(_sm))
            co_fp, co_mass, co_keys, co_smi = _fp, _ms, _ks, _sm
            del _t2fp, _fp
        del tmeta, tkeys, tsmi
    except Exception as _te:
        log(f"PubChem tier-2 skipped: {_te!r}")
'''

QBLOCK = '''    te = pq.read_table(test_path).to_pandas()
    if limit:
        keep = sorted(te.molecule_id.unique())[:limit]; te = te[te.molecule_id.isin(keep)]
    _nm = pv.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.astype(str).values)
    _kf = np.isfinite(_nm)
    qmass = (pd.Series(_nm[_kf]).groupby(te.molecule_id.values[_kf]).median().values
             if _kf.any() else None)
    POOL = build_pool(L, workers, qmass=qmass)
'''

OLD_TE = '''    te = pq.read_table(test_path).to_pandas()
    if limit:
        keep = sorted(te.molecule_id.unique())[:limit]; te = te[te.molecule_id.isin(keep)]
'''


def find_dict_literal(src: str, name: str) -> tuple[int, int, str]:
    """Trả về (start, end, literal) của `name = {...}` — quét cân bằng ngoặc, bỏ qua chuỗi."""
    m = None
    for cand in (f"{name} = {{", f"{name}="):
        i = src.find(cand)
        if i >= 0:
            m = (i, len(cand))
            break
    if m is None:
        raise SystemExit(f"không tìm thấy {name}")
    start, j = m
    depth = 0
    in_str = None
    while j < len(src):
        ch = src[j]
        if in_str:
            if ch == "\\":
                j += 2
                continue
            if ch == in_str:
                in_str = None
        elif ch in "\"'":
            in_str = ch
        elif ch in "{[(":
            depth += 1
        elif ch in "}])":
            depth -= 1
            if depth == 0:
                return start, j + 1, src[start:j + 1]
        j += 1
    raise SystemExit("không cân bằng được ngoặc")


def patch_engine(engine: str) -> str:
    if "tier2_fp.npy" in engine:
        raise SystemExit("engine đã có bản vá tier2")
    old = "def build_pool(L, workers):"
    if old not in engine:
        raise SystemExit("không tìm thấy def build_pool(L, workers)")
    engine = engine.replace(old, "def build_pool(L, workers, qmass=None):", 1)

    anchor = '    tr = pd.DataFrame({"ik": L["ik"], "smi": L["smi"]}).dropna().drop_duplicates("ik")'
    if anchor not in engine:
        raise SystemExit("không tìm thấy chỗ chèn khối tier2")
    engine = engine.replace(anchor, TIER2_BLOCK.strip("\n") + "\n" + anchor, 1)

    old_call = "    POOL = build_pool(L, workers)\n"
    if old_call not in engine:
        raise SystemExit("không tìm thấy lời gọi build_pool")
    engine = engine.replace(old_call, QBLOCK, 1)

    if engine.count(OLD_TE) != 1:
        raise SystemExit(f"cần đúng 1 lần đọc test.parquet, thấy {engine.count(OLD_TE)}")
    # xoá lần đọc trùng (lần thứ hai trong main), giữ lại dòng log
    idx2 = engine.rfind(OLD_TE)
    engine = engine[:idx2] + engine[idx2 + len(OLD_TE):]

    ast.parse(engine)          # phải parse được thì mới dùng
    return engine


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="kaggle/submit-apexfull_ds_pub")
    ap.add_argument("--dst", default="kaggle/submit-apexfull_ds_t2")
    ap.add_argument("--slug", default="casmi26-sub-apexfull-ds-t2")
    ap.add_argument("--dataset", default="ngdminh31/casmi26-pubchem-tier2-fp-public")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    nb = json.load(open(src / "notebook.ipynb"))
    patched = False
    for c in nb["cells"]:
        if c.get("cell_type") != "code":
            continue
        s = "".join(c.get("source", []))
        if "ENG_FILES" not in s:
            continue
        a, b, literal = find_dict_literal(s, "ENG_FILES")
        files = ast.literal_eval(literal.split("=", 1)[1].strip())
        if "casmi_engine.py" not in files:
            continue
        files["casmi_engine.py"] = patch_engine(files["casmi_engine.py"])
        new_lit = "ENG_FILES = " + repr(files)
        c["source"] = (s[:a] + new_lit + s[b:]).splitlines(keepends=True)
        patched = True
        break
    if not patched:
        raise SystemExit("không tìm thấy ô chứa ENG_FILES")

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    json.dump(nb, open(dst / "notebook.ipynb", "w"), indent=1, ensure_ascii=False)
    m = json.load(open(dst / "kernel-metadata.json"))
    m["id"] = f"cngnguynhuuz/{args.slug}"
    m["title"] = args.slug
    m.pop("id_no", None)
    if args.dataset not in m["dataset_sources"]:
        m["dataset_sources"].append(args.dataset)
    json.dump(m, open(dst / "kernel-metadata.json", "w"), indent=2, ensure_ascii=False)
    print(f"✓ {dst}: slug={m['id']}")
    print(f"  datasets={len(m['dataset_sources'])} (+{args.dataset})")
    print("  engine đã vá: build_pool(L, workers, qmass=None) + khối tier2")


if __name__ == "__main__":
    main()
