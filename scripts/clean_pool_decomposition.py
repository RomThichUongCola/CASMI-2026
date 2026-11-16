"""Phan ra diem mat tren BE SACH co that: 275k cau truc, khoa danh gia bi loai.

Vi sao co script nay
--------------------
`scripts/clean_domain_decomposition.py` chi co be 30k (cua so khoang 10 ung vien), qua hep de noi
diem mat o dau. O day dung ca tap train: 275.810 cau truc duy nhat, mot pho dai dien moi cau
truc, cua so khoi luong +-ppm — gan voi be that cua notebook hon.

Doc theo TUNG ROW GROUP va giu lai vector binned float16 ngay, vi doc ca file cung luc tung lam
tran RAM 15 GB tren may nay.

Tach hai loai mat:
  mat do PHU     : dap an khong nam trong danh sach (bai toan sinh / bo sung thu vien)
  mat do XEP HANG: co dap an nhung khong o hang 1 (bai toan cham diem)

Chay:
  python scripts/clean_pool_decomposition.py --queries 2000 --ppm 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from casmi.chem import neutral_mass  # noqa: E402
from train_gen_bf16 import N_BINS  # noqa: E402

COLS = ["inchikey14", "precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities"]


def bin_one(mz, it) -> np.ndarray:
    v = np.zeros(N_BINS, dtype=np.float32)
    if len(mz) == 0:
        return v
    idx = np.floor(np.asarray(mz, float) / 1000.0 * N_BINS).astype(np.int64)
    ok = (idx >= 0) & (idx < N_BINS)
    if not ok.any():
        return v
    w = np.sqrt(np.asarray(it, float)[ok])
    np.add.at(v, idx[ok], w)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=ROOT / "data/raw/train.parquet")
    ap.add_argument("--queries", type=int, default=2000)
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--topk", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts/clean_pool_decomposition.json")
    args = ap.parse_args()

    pf = pq.ParquetFile(args.train)
    best_peaks: dict[str, int] = {}
    vecs: dict[str, np.ndarray] = {}
    masses: dict[str, float] = {}
    for g in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(g, columns=COLS).to_pandas()
        for row in t.itertuples(index=False):
            key = str(row.inchikey14)
            mz = np.asarray(row.ms2_mzs, float)
            if key in best_peaks and best_peaks[key] >= len(mz):
                continue
            m = neutral_mass(float(row.precursor_mz), str(row.adduct))
            if m is None or not np.isfinite(m) or m <= 0:
                continue
            best_peaks[key] = len(mz)
            vecs[key] = bin_one(mz, np.asarray(row.ms2_normalized_intensities, float)).astype(np.float16)
            masses[key] = float(m)
        print(f"[pool] rowgroup {g + 1}/{pf.metadata.num_row_groups} keys={len(vecs)}", flush=True)

    keys = np.asarray(list(vecs.keys()))
    mat = np.stack([vecs[k] for k in keys]).astype(np.float32)
    mass = np.asarray([masses[k] for k in keys], dtype=np.float64)
    del vecs
    print(f"[pool] {len(keys)} cau truc, {mat.nbytes / 1e9:.2f} GB", flush=True)

    rng = np.random.default_rng(args.seed)
    qidx = rng.choice(len(keys), size=min(args.queries, len(keys)), replace=False)
    ranks, n_cand = [], []
    for q in qidx:
        tol = mass[q] * args.ppm * 1e-6
        cand = np.where(np.abs(mass - mass[q]) <= tol)[0]
        n_cand.append(int(len(cand)))
        if not cand.size:
            ranks.append(None)
            continue
        sim = mat[cand] @ mat[q]
        order = np.argsort(-sim)[: args.topk]
        pos = np.where(cand[order] == q)[0]
        ranks.append(int(pos[0]) + 1 if pos.size else None)
        if len(ranks) % 200 == 0:
            print(f"  {len(ranks)}/{len(qidx)}", flush=True)

    covered = [r for r in ranks if r is not None]
    n = len(ranks)
    mrr = sum(1.0 / r for r in covered) / n
    coverage = len(covered) / n
    top1 = sum(1 for r in covered if r == 1) / max(len(covered), 1)
    hist = {str(k): sum(1 for r in covered if r == k) for k in range(1, args.topk + 1)}
    result = {
        "train": str(args.train), "queries": n, "structures": int(len(keys)),
        "ppm": args.ppm, "topk": args.topk,
        "median_candidates": float(np.median(n_cand)),
        "coverage_at_25": round(coverage, 6), "covered": len(covered),
        "top1_given_covered": round(top1, 6), "mrr": round(mrr, 6),
        "loss_from_ranking": round(coverage - mrr, 6),
        "loss_from_coverage": round(1.0 - coverage, 6),
        "share_of_loss_from_ranking": round((coverage - mrr) / (1 - mrr), 4) if mrr < 1 else None,
        "rank_hist": hist,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    for k, v in result.items():
        if k != "rank_hist":
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
