"""Dựng biến thể "fastchan": song song hoá vòng `compute_channels` của engine.

ĐO ĐƯỢC (lượt holdout tb, xem docs/nhat-ky.md §59): một lượt chạy 10.411 s, trong đó
engine CPU 2.760 s. Bên trong engine:

    channels 400 phân tử   ~1.797 s   <- TUẦN TỰ (4,5 s/phân tử)
    MetFrag-lite 58k ứng viên  387 s   đã song song
    dựng bể 1,1M cấu trúc      256 s   đã song song
    ranker ta (4 GBM)          104 s
    ranker prvsiyan (8 GBM)    124 s

`build_pool`/`compute_frag`/`make_submissions` đều dùng `MPool(workers=4)`. Chỉ
`compute_channels` là vòng `for` tuần tự, vì mỗi phân tử vừa gọi `molecule_channels`
(CPU nặng) vừa gọi `pv_fp.molecule_logits` (CUDA) — không thể fork khi đã có CUDA context.

Vá: tách làm hai pha.
  1. Pha CPU, song song qua Pool(fork). `L` và `I` truyền qua `initializer` nên được
     kế thừa lúc fork, KHÔNG pickle mảng lớn cho từng tác vụ (bẫy kinh điển: truyền
     thẳng qua `mp.map` sẽ pickle cả bể 1,1M cấu trúc cho mỗi phân tử).
  2. Pha CUDA, tuần tự trong tiến trình cha.

`molecule_channels` là hàm THUẦN (chỉ đọc L, I; không sửa trạng thái toàn cục) nên kết
quả từng phân tử không đổi. Kỳ vọng tiết kiệm ~1,2 s * 400 ≈ 1.240 s/lượt.

    python scripts/build_fastchan_variant.py              # bản nộp
    python scripts/build_fastchan_variant.py --holdout     # bản holdout để đối chiếu MRR
"""
from __future__ import annotations

import argparse
import ast
import json
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1] if (Path(__file__).resolve().parent.name == "scripts") else Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "kaggle/submit-apexfull_ds_pub"

OLD_FUNC_START = "def compute_channels(L, I, models, te):"
OLD_FUNC_END = "    return mols, recs"

NEW_CODE = '''_CHAN = {}
_CHAN_WORKERS = 4


def _chan_init(L, I):
    _CHAN["L"] = L
    _CHAN["I"] = I


def _chan_one(task):
    specs, precs, poll, target = task
    return molecule_channels(_CHAN["L"], _CHAN["I"], specs, precs, poll, target)


def compute_channels(L, I, models, te):
    """CHAINS: vòng này từng TUẦN TỰ (1.797 s/lượt) vì trộn CPU với CUDA.

    Nay tách hai pha: (1) `molecule_channels` chạy song song trong Pool(fork) — L và I
    truyền qua initializer nên kế thừa lúc fork, không pickle mảng lớn cho từng tác vụ;
    (2) phần CUDA (`pv_fp.molecule_logits`) chạy tuần tự ở tiến trình cha, vì fork sau
    khi khởi tạo CUDA context là không an toàn. `molecule_channels` là hàm thuần nên
    kết quả từng phân tử KHÔNG đổi.
    """
    import multiprocessing as _mp
    import pv_fp
    import time as _time

    mols = list(te.groupby("molecule_id", sort=True))
    prep = []
    for mid, sub in mols:
        specs = []
        for r in sub.itertuples():
            a_ = np.asarray(r.ms2_mzs, np.float32); b_ = np.asarray(r.ms2_normalized_intensities, np.float32)
            k_ = a_ <= float(r.precursor_mz) + 2.0
            a_, b_ = a_[k_], b_[k_]
            specs.append((a_, b_ / b_.max() if len(b_) and b_.max() > 0 else b_))
        nms = pv.neutral_mass(sub.precursor_mz.values.astype(np.float64), sub.adduct.astype(str).values)
        nms = nms[np.isfinite(nms)]
        modes = np.where(sub.ionization_mode.astype(str).values == "positive", 1.0, -1.0)
        prep.append(dict(mid=mid, sub=sub, specs=specs, modes=modes,
                         precs=sub.precursor_mz.values.astype(np.float64),
                         target=float(np.median(nms)) if len(nms) else None))

    tasks = [(p["specs"], p["precs"], p["modes"], p["target"])
             for p in prep if p["target"] is not None]
    outs = []
    if tasks:
        _t0 = _time.time()
        _ctx = _mp.get_context("fork")
        _w = min(_CHAN_WORKERS, max(1, (_ctx.cpu_count() or 1)))
        with _ctx.Pool(_w, initializer=_chan_init, initargs=(L, I)) as mp:
            outs = mp.map(_chan_one, tasks, chunksize=4)
        log(f"  channels parallel: {len(tasks)} molecules on {_w} workers in "
            f"{_time.time() - _t0:.0f}s")

    took = iter(outs)
    recs = []
    for gi, p in enumerate(prep):
        mid, sub = p["mid"], p["sub"]
        rec = dict(mid=mid, cand=np.zeros(0, np.int64))
        if p["target"] is not None:
            target, modes, specs = p["target"], p["modes"], p["specs"]
            lib, ana, anapol = next(took)
            cand = pool_window(target, CFG.PPM_WIN)
            if len(cand) == 0: cand = pool_window(target, CFG.PPM_FALLBACK)
            ces = np.array([parse_ce(v) for v in sub.collision_energy_ev.values], np.float32)
            zlog = pv_fp.molecule_logits(models, specs, sub.precursor_mz.values.astype(np.float32),
                                         list(sub.adduct.astype(str).values), list(sub.instrument_type.astype(str).values),
                                         ces, modes)
            u, lmax, lmean, lsh, lcnt = lib
            pos = {int(x): i for i, x in enumerate(u)}
            ci = np.array([pos.get(int(c), -1) for c in cand], np.int64); has = ci >= 0
            rec.update(target=target, cand=cand, zlog=None if zlog is None else zlog.astype(np.float32), specs=specs,
                       mode=float(np.mean(modes)), modes=modes, adducts=list(sub.adduct.astype(str).values),
                       ana=ana, anapol=anapol)
            for nm_, arr in (("lib", lmax), ("lib_mean", lmean), ("libsh", lsh), ("lib_cnt", lcnt)):
                v = np.zeros(len(cand), np.float32); v[has] = arr[ci[has]]; rec[nm_] = v
        recs.append(rec)
        if gi % 50 == 0: log(f"  channels {gi}/{len(mols)}")
    return mols, recs'''


def patch_engine(text: str) -> str:
    i = text.find(OLD_FUNC_START)
    assert i >= 0, "không thấy compute_channels"
    j = text.find(OLD_FUNC_END, i)
    assert j >= 0, "không thấy điểm kết thúc compute_channels"
    j += len(OLD_FUNC_END)
    old = text[i:j]
    assert "molecule_logits" in old and "molecule_channels" in old, "thân hàm lạ, dừng"
    return text[:i] + NEW_CODE + text[j:]


def build(dst: Path, src: Path = SRC) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    nb_path = dst / "notebook.ipynb"
    nb = json.loads(nb_path.read_text())
    cells = nb["cells"]

    idx = None
    for i, c in enumerate(cells):
        if c.get("cell_type") == "code" and "ENG_FILES = {" in "".join(c.get("source", [])):
            idx = i
            break
    assert idx is not None, "không thấy ô chứa ENG_FILES"

    lines = "".join(cells[idx]["source"]).splitlines()
    li = next(k for k, ln in enumerate(lines) if ln.startswith("ENG_FILES = {"))
    assert lines[li].count("'casmi_engine.py'") == 1, "dòng ENG_FILES có cấu trúc lạ"
    eng = ast.literal_eval(lines[li].split("=", 1)[1])
    eng["casmi_engine.py"] = patch_engine(eng["casmi_engine.py"])
    lines[li] = "ENG_FILES = " + repr(eng)
    cells[idx]["source"] = "\n".join(lines).splitlines(keepends=True)

    nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    meta = json.loads((dst / "kernel-metadata.json").read_text())
    slug = f"casmi26-sub-apexfull-ds-pub-{dst.name.split('_')[-1]}"
    meta["id"] = f"cngnguynhuuz/{slug}"
    meta["title"] = slug
    meta.pop("id_no", None)
    (dst / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"✓ {dst.name}: {meta['id']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--src", default=str(SRC),
                    help="thư mục biến thể nguồn (mặc định: bản nền sạch)")
    ap.add_argument("--name", default="fastchan")
    args = ap.parse_args()
    src = Path(args.src)
    if args.holdout:
        if not src.exists():
            print("chưa có bản nộp — chạy không kèm --holdout trước")
            return
        subprocess.run(["uv", "run", "--no-project", "python", "scripts/build_holdout_notebook.py",
                        "--src", str(src / "notebook.ipynb"), "--name",
                        f"casmi26-ho-apexfull-ds-pub-{args.name}"], check=True, cwd=REPO)
        return
    dst = REPO / f"kaggle/submit-apexfull_ds_pub_{args.name}"
    build(dst, src)
    # kiểm cú pháp toàn bộ ô
    nb = json.loads((dst / "notebook.ipynb").read_text())
    for i, c in enumerate(nb["cells"]):
        if c.get("cell_type") == "code":
            compile("".join(c.get("source", [])), f"cell{i}", "exec")
    print("✓ mọi ô mã biên dịch được")


if __name__ == "__main__":
    main()
