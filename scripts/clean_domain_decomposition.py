"""Diem mat o dau: khong PHU duoc, hay phu roi XEP SAI? Do tren du lieu SACH.

Vi sao co script nay
--------------------
Holdout 400 khong tra loi duoc cau hoi nay: `holdout_diag_400/report.json` do duoc leakage
385/400 = 96,2% (chi 15 phan tu sach), vi be ung vien tinh va FPNet van chua chinh cac cau truc
danh gia. Moi con so "coverage 1,0" tren do la do ro ri, khong phai nang luc pipeline.

Script nay dung lai phep tach tren du lieu key-disjoint that:

    coverage@25      = ti le truy van co dap an trong be ung vien
    top-1 | phu      = trong so da phu, bao nhieu dung ngay hang 1
    MRR | phu        = chat luong xep hang khi da co dap an
    mat do phu       = so diem mat vi KHONG CO dap an trong danh sach
    mat do xep hang  = so diem mat vi CO nhung xep sai

Hai loai mat nay can hai cach chua khac nhau: mat do phu la bai toan sinh/bo sung thu vien (da
dong o phien nay), mat do xep hang la bai toan cham diem. Biết cai nao tran thi moi biet nen dau
tu vao dau.

Be ung vien o day la loc khoi luong +/- ppm tren cac cau truc KHAC trong cung tap, cham bang
cosine pho. Day la mot PROXY cua pipeline, khong phai pipeline that — no do truy hoi pho + loc
khoi luong, khong do cac kenh thong ke cua notebook. Nhung no sach, va do la dieu holdout 400
khong co.

Chay:
  python scripts/clean_domain_decomposition.py --train artifacts/gen_train_timstof_30k_meta.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_gen_bf16 import N_BINS, bin_spectrum  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path,
                    default=ROOT / "artifacts/gen_train_timstof_30k_meta.parquet")
    ap.add_argument("--queries", type=int, default=400)
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--topk", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts/clean_domain_decomposition.json")
    args = ap.parse_args()

    frame = pd.read_parquet(args.train)
    frame = frame[frame["neutral_mass"].astype(float) > 0].reset_index(drop=True)
    print(f"[dec] {len(frame)} pho", flush=True)

    # mot pho dai dien cho moi khoa: pho nhieu dinh nhat
    frame["npk"] = frame["mz"].map(len)
    rep = frame.sort_values("npk", ascending=False).drop_duplicates("key").reset_index(drop=True)
    print(f"[dec] {len(rep)} cau truc duy nhat", flush=True)

    mats = np.zeros((len(rep), N_BINS), dtype=np.float32)
    masses = np.zeros(len(rep), dtype=np.float64)
    for i, row in enumerate(rep.itertuples(index=False)):
        mz = np.asarray(row.mz, float)
        it = np.asarray(row.intensity, float)
        if not mz.size:
            continue
        it = it / max(float(it.max()), 1e-9)
        spec, _ = bin_spectrum(mz, it, float(row.precursor_mz))
        mats[i] = spec
        masses[i] = float(row.neutral_mass)
    norms = np.maximum(np.linalg.norm(mats, axis=1, keepdims=True), 1e-9)
    mats /= norms
    print("[dec] da binned", flush=True)

    rng = np.random.default_rng(args.seed)
    qidx = rng.choice(len(rep), size=min(args.queries, len(rep)), replace=False)
    ranks = []
    n_cand = []
    for q in qidx:
        tol = masses[q] * args.ppm * 1e-6
        # KHONG loai q: day la phep do suc phan biet cua cosine tren be ung vien cung cua so khoi
        # luong, nen dap an phai co mat. Loai q di thi coverage luon bang 0 va phep do vo nghia.
        cand = np.where(np.abs(masses - masses[q]) <= tol)[0]
        if not cand.size:
            ranks.append(None)
            n_cand.append(0)
            continue
        sim = mats[cand] @ mats[q]
        order = np.argsort(-sim)[: args.topk]
        pos = np.where(cand[order] == q)[0]
        ranks.append(int(pos[0]) + 1 if pos.size else None)
        n_cand.append(int(len(cand)))

    # coverage o day la ti le truy van tim thay chinh no, tuc be ung vien co dap an; no phai ~1,0
    # va dung de kiem phep dung chu khong phai de bao cao.
    covered = [r for r in ranks if r is not None]
    n = len(ranks)
    rr_sum = sum(1.0 / r for r in covered)
    top1 = sum(1 for r in covered if r == 1)
    coverage = len(covered) / n
    mrr = rr_sum / n
    ceiling = coverage  # neu xep hoan hao moi ca da phu
    result = {
        "train": str(args.train),
        "queries": n,
        "structures": len(rep),
        "ppm": args.ppm,
        "topk": args.topk,
        "median_candidates": float(np.median(n_cand)),
        "coverage_at_25": round(coverage, 6),
        "covered": len(covered),
        "top1_given_covered": round(top1 / max(len(covered), 1), 6),
        "mrr": round(mrr, 6),
        # Neu moi ca da phu deu duoc xep hang 1 thi MRR = coverage. Phan hut so voi muc do chia
        # lam hai: mat vi KHONG phu (1 - coverage) va mat vi phu roi XEP SAI (coverage - mrr).
        "mrr_ceiling_if_rank1": round(ceiling, 6),
        "loss_from_coverage": round(1.0 - coverage, 6),
        "loss_from_ranking": round(coverage - mrr, 6),
        "share_of_total_loss_from_coverage": (
            round((1.0 - coverage) / (1.0 - mrr), 4) if mrr < 1.0 else None
        ),
        "share_of_total_loss_from_ranking": (
            round((coverage - mrr) / (1.0 - mrr), 4) if mrr < 1.0 else None
        ),
        "rank_hist": {str(k): sum(1 for r in covered if r == k) for k in range(1, 26)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    for k, v in result.items():
        if k != "rank_hist":
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
