"""Đo độ chính xác HẠNG-1 của kênh thư viện phổ trên holdout — với nhiều hàm so khớp.

Vì sao đo riêng kênh này: hạng 1 là nơi duy nhất còn đòn bẩy ([[casmi-ranking-not-coverage]]).
Trên tập ẩn, phần lớn phân tử là Class 1 — có phổ tham chiếu trong train — nên "tìm đúng
phổ trong thư viện" quyết định hạng 1 cho nhóm lớn nhất. Trước khi tiêu lượt nộp cho một
hàm so khớp mới, đo nó ở đây: miễn phí, local, và chạm MỌI phân tử nên phân giải được
(hai phân tử trên 200 = 0,010, vượt ngưỡng nhiễu 0,008).

Cách dựng, bám đúng định nghĩa của `scripts/build_holdout.py`:
  - nhóm PART (200 phân tử) = Class 1: phổ truy vấn bị bỏ khỏi thư viện, phần còn lại giữ.
  - thư viện tham chiếu = train BỎ toàn bộ phân tử nhóm FULL và bỏ đúng các phổ truy vấn PART.
  - miền: `instrument_type` chứa 'tims', khối lượng trung tính trong [246, 439.5].

Hai bước để không ngốn đĩa/RAM:
  1. quét nhẹ (5 cột) lấy khối lượng trung tính của các truy vấn, dựng mảng đã sắp xếp;
  2. quét đầy đủ nhưng CHỈ giữ phổ tham chiếu lọt cửa sổ ppm của một truy vấn — đúng cách
     pipeline thu hẹp ứng viên, và ở ±30 ppm quanh 300 Da thì đó là một tập rất nhỏ.

Các hàm so khớp được so:
  cos_sqrt   cosine, cường độ căn bậc hai, cửa sổ m/z 10 ppm  (bản đang dùng)
  cos_mod    modified cosine: cộng phần khớp sau khi dịch theo chênh lệch khối lượng
  cos_mass   cosine có trọng số khối lượng đỉnh
  cos_ent    cosine sau khi chuẩn hoá cường độ theo entropy phổ

Dùng:
    uv run python -I scripts/eval_library_similarity.py
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, "src")
from casmi.chem import ADDUCTS, adduct_delta  # noqa: E402

TRAIN = "data/raw/train.parquet"
HOLDOUT = Path("holdout")
NEUTRAL_MIN, NEUTRAL_MAX = 246.0, 439.5
VARS = ("cos_sqrt", "cos_mod", "cos_mass", "cos_ent")
KEY_COLS = ["inchikey14", "precursor_mz", "adduct", "base_peak_intensity", "num_peaks"]


def make_key(ik, pm, ad, bpi, npk) -> str:
    """Cùng công thức với `build_holdout.make_key` — khớp CHÍNH XÁC."""
    return f"{ik}|{pm!r}|{ad}|{bpi!r}|{int(npk)}"


def sqrt_norm(it: np.ndarray) -> np.ndarray:
    w = np.sqrt(np.clip(it, 0.0, None))
    s = w.sum()
    return w / s if s > 0 else w


def entropy_norm(it: np.ndarray) -> np.ndarray:
    """Trọng số entropy-phổ: phạt đỉnh nhiễu cường độ thấp, thưởng đỉnh trội."""
    w = np.clip(it, 0.0, None)
    s = w.sum()
    if s <= 0:
        return w
    p = w / s
    with np.errstate(divide="ignore", invalid="ignore"):
        h = float(-np.nansum(p * np.log(p)))
    ref = np.log(max(len(w), 2))
    scale = float(np.clip(h / ref, 0.0, 1.0)) if ref > 0 else 0.0
    out = np.power(w, 1.0 - 0.5 * scale)
    return out / out.sum() if out.sum() > 0 else out


def cosine(qmz, qw, rmz, rw, ppm: float) -> float:
    """Cosine có cửa sổ m/z tương đối (ppm). Hai bên đã chuẩn hoá tổng bằng 1."""
    if len(qmz) == 0 or len(rmz) == 0:
        return 0.0
    tol = qmz * ppm * 1e-6
    lo = np.searchsorted(rmz, qmz - tol, side="left")
    hi = np.searchsorted(rmz, qmz + tol, side="right")
    num = 0.0
    for i in np.flatnonzero(hi > lo):
        a, b = int(lo[i]), int(hi[i])
        j = a + int(np.argmin(np.abs(rmz[a:b] - qmz[i])))
        num += qw[i] * rw[j]
    return float(num)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=TRAIN)
    ap.add_argument("--holdout", default=str(HOLDOUT))
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--window-ppm", type=float, default=30.0,
                    help="cửa sổ khối lượng trung tính để lọc thư viện (ppm)")
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--limit-molecules", type=int, default=0)
    ap.add_argument("--out", default="artifacts/library_similarity.json")
    a = ap.parse_args()

    ho = Path(a.holdout)
    qk = pd.read_csv(ho / "query_keys.csv")
    truth = pd.read_csv(ho / "truth.csv")
    drop_mol = set(pd.read_csv(ho / "drop_molecules.csv").inchikey14.astype(str))
    drop_sp = set(pd.read_csv(ho / "drop_spectra_part.csv").key.astype(str))

    part_ids = set(truth.loc[truth.group == "PART", "molecule_id"])
    qk = qk[qk.molecule_id.isin(part_ids)].copy()
    qk["key"] = qk.key.astype(str)
    if a.limit_molecules:
        keep = sorted(part_ids)[: a.limit_molecules]
        qk = qk[qk.molecule_id.isin(keep)]
    query_keys = set(qk.key)
    print(f"truy vấn PART: {len(query_keys)} phổ / {qk.molecule_id.nunique()} phân tử", flush=True)

    delta = {ad: adduct_delta(ad) for ad in ADDUCTS}
    pf = pq.ParquetFile(a.train)

    # ---- bước 1: khối lượng trung tính của truy vấn ----
    q_nm: dict[str, float] = {}
    for rg in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(rg, columns=KEY_COLS).to_pandas()
        t["key"] = [make_key(k, p, ad, b, n) for k, p, ad, b, n in
                    zip(t.inchikey14.astype(str), t.precursor_mz, t.adduct,
                        t.base_peak_intensity, t.num_peaks)]
        s = t[t.key.isin(query_keys)]
        nm = s.precursor_mz.to_numpy(float) - s.adduct.map(delta).to_numpy(float)
        for k, v in zip(s.key, nm):
            if np.isfinite(v):
                q_nm[k] = float(v)
    print(f"khối lượng trung tính truy vấn: {len(q_nm)}/{len(query_keys)}", flush=True)

    qmass = np.sort(np.asarray(list(q_nm.values()), float))
    lo_b = qmass * (1 - a.window_ppm * 1e-6)
    hi_b = qmass * (1 + a.window_ppm * 1e-6)

    def near_query(nm: float) -> bool:
        i = int(np.searchsorted(qmass, nm))
        for j in (i - 1, i):
            if 0 <= j < len(qmass) and lo_b[j] <= nm <= hi_b[j]:
                return True
        return False

    # ---- bước 2: giữ phổ ----
    queries: dict[str, tuple] = {}
    ref_mz: dict[str, list] = defaultdict(list)
    ref_nm: dict[str, list] = defaultdict(list)
    n_in = 0
    for rg in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(rg, columns=KEY_COLS + ["instrument_type", "ms2_mzs",
                                                     "ms2_normalized_intensities"]).to_pandas()
        t = t[t.instrument_type.astype(str).str.contains("tims", case=False, na=False)]
        t = t.assign(nm=t.precursor_mz.to_numpy(float) - t.adduct.map(delta).to_numpy(float))
        t = t[np.isfinite(t.nm) & t.nm.between(NEUTRAL_MIN, NEUTRAL_MAX)]
        n_in += len(t)
        for r in t.itertuples(index=False):
            k = make_key(r.inchikey14, r.precursor_mz, r.adduct, r.base_peak_intensity, r.num_peaks)
            is_q = k in query_keys
            ik = str(r.inchikey14)[:14]
            if not is_q and (ik in drop_mol or k in drop_sp or not near_query(float(r.nm))):
                continue
            mz = np.asarray(r.ms2_mzs, float)
            it = np.asarray(r.ms2_normalized_intensities, float)
            if len(mz) < 3:
                continue
            o = np.argsort(mz)
            mz, it = mz[o], it[o]
            rec = (mz, sqrt_norm(it), entropy_norm(it))
            if is_q:
                queries[k] = rec
            else:
                ref_mz[ik].append(rec)
                ref_nm[ik].append(float(r.nm))
        print(f"  rg {rg}: {n_in:,} phổ trong miền | truy vấn {len(queries)} "
              f"| phân tử tham chiếu {len(ref_mz):,}", flush=True)

    print(f"\n{len(queries)} phổ truy vấn, {len(ref_mz):,} phân tử tham chiếu", flush=True)

    # khối lượng trung tính đại diện cho mỗi phân tử tham chiếu; sắp xếp để bisect theo khối lượng
    ref_keys = np.asarray(sorted(ref_mz), dtype=object)
    ref_mean_nm = np.asarray([float(np.mean(ref_nm[k])) for k in ref_keys], float)
    o = np.argsort(ref_mean_nm)
    ref_keys, ref_mean_nm = ref_keys[o], ref_mean_nm[o]

    key_of = dict(zip(truth.molecule_id, truth.inchikey14.astype(str).str[:14]))
    by_mol: dict[str, list[str]] = defaultdict(list)
    for k, mid in zip(qk.key, qk.molecule_id):
        if k in queries:
            by_mol[mid].append(k)

    res = {v: dict(top1=0, mrr=0.0, n=0) for v in VARS}
    # Nhóm con "tìm được": phân tử còn ít nhất một phổ THAM CHIẾU của chính nó trong thư viện.
    # Đo trên nhóm PART mà không tách nhóm này là đo một hỗn hợp — holdout lấy tới
    # min(9, số phổ trong miền) phổ làm truy vấn, nên phần lớn phân tử mất sạch tham chiếu.
    res_id = {v: dict(top1=0, mrr=0.0, n=0) for v in VARS}
    n_ident = 0
    tops = {v: {} for v in VARS}      # mid -> khoá hạng 1, để đếm mức BẤT ĐỒNG giữa các hàm
    ncand = []
    for n_done, (mid, keys) in enumerate(by_mol.items(), start=1):
        want_key = key_of.get(mid)
        if not want_key:
            continue
        nm_q = float(np.mean([q_nm[k] for k in keys if k in q_nm]))
        ident = len(ref_mz.get(str(want_key), [])) > 0
        if ident:
            n_ident += 1
        # ứng viên = phân tử tham chiếu có khối lượng trung tính trong cửa sổ của truy vấn
        j0 = int(np.searchsorted(ref_mean_nm, nm_q * (1 - a.window_ppm * 1e-6), side="left"))
        j1 = int(np.searchsorted(ref_mean_nm, nm_q * (1 + a.window_ppm * 1e-6), side="right"))
        cands = ref_keys[j0:j1]
        if not len(cands):
            continue
        ncand.append(len(cands))
        for v in VARS:
            best = {}
            for ik in cands:
                s = 0.0
                for rec, rnm in zip(ref_mz[ik], ref_nm[ik]):
                    rmz, rw_sqrt, rw_ent = rec
                    rw = rw_ent if v == "cos_ent" else (
                        rw_sqrt * np.sqrt(np.clip(rmz, 1.0, None)) if v == "cos_mass" else rw_sqrt)
                    if v == "cos_mass":
                        nrm = rw.sum()
                        rw = rw / nrm if nrm > 0 else rw
                    for kq in keys:
                        qmz, qw_sqrt, qw_ent = queries[kq]
                        qw = qw_ent if v == "cos_ent" else (
                            qw_sqrt * np.sqrt(np.clip(qmz, 1.0, None)) if v == "cos_mass" else qw_sqrt)
                        if v == "cos_mass":
                            nq = qw.sum()
                            qw = qw / nq if nq > 0 else qw
                        sc = cosine(qmz, qw, rmz, rw, a.ppm)
                        if v == "cos_mod":
                            sc = (sc + cosine(qmz, qw, rmz + (nm_q - rnm), rw, a.ppm)) / 2.0
                        if sc > s:
                            s = sc
                best[ik] = s
            top = sorted(best.items(), key=lambda t: -t[1])[: a.top_k]
            tops[v][mid] = top[0][0] if top else None
            rank = next((i for i, (ik, _) in enumerate(top, start=1) if ik == str(want_key)), None)
            for r in ((res[v], res_id[v]) if ident else (res[v],)):
                r["n"] += 1
                if rank == 1:
                    r["top1"] += 1
                r["mrr"] += (1.0 / rank) if rank else 0.0
        if n_done % 20 == 0:
            print(f"  đã chấm {n_done}/{len(by_mol)} phân tử", flush=True)

    print("\n=== kênh thư viện trên nhóm PART (Class 1) ===")
    out = {}
    for v in VARS:
        r = res[v]
        n = max(1, r["n"])
        out[v] = dict(n=r["n"], top1=round(r["top1"] / n, 4), mrr=round(r["mrr"] / n, 4))
        print(f"  {v:9s} top1 {out[v]['top1']:.4f}  MRR@{a.top_k} {out[v]['mrr']:.4f}  n={r['n']}")

    print(f"\n=== chỉ các phân tử CÒN phổ tham chiếu của chính nó ({n_ident} phân tử) ===")
    out_id = {}
    for v in VARS:
        r = res_id[v]
        n = max(1, r["n"])
        out_id[v] = dict(n=r["n"], top1=round(r["top1"] / n, 4), mrr=round(r["mrr"] / n, 4))
        print(f"  {v:9s} top1 {out_id[v]['top1']:.4f}  MRR@{a.top_k} {out_id[v]['mrr']:.4f}  n={r['n']}")

    # Nếu mọi hàm chọn cùng một hạng 1 cho mọi phân tử thì phép so là vô nghĩa —
    # in ra số phân tử mà hai hàm bất đồng, để không đọc nhầm "bằng nhau" thành "tốt như nhau".
    print("\n=== mức bất đồng hạng-1 giữa các hàm ===")
    dis = {}
    for i, v1 in enumerate(VARS):
        for v2 in VARS[i + 1:]:
            common = set(tops[v1]) & set(tops[v2])
            d = sum(1 for m in common if tops[v1][m] != tops[v2][m])
            dis[f"{v1}|{v2}"] = d
            print(f"  {v1:9s} vs {v2:9s}: {d}/{len(common)} phân tử khác hạng 1")
    if ncand:
        nc = np.asarray(ncand)
        print(f"\n  ứng viên cùng cửa sổ khối lượng: min {nc.min()} trung vị {int(np.median(nc))} "
              f"max {nc.max()}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(ppm=a.ppm, window_ppm=a.window_ppm,
                                           results=out, identifiable=out_id,
                                           n_identifiable=n_ident,
                                           disagreement=dis), indent=1))
    print("->", a.out)


if __name__ == "__main__":
    main()
