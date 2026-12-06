"""So bắt cặp hai lần chấm holdout đầu-cuối.

Holdout là TẤT ĐỊNH (danh sách 400 phân tử nằm trong dataset `casmi26-holdout-h1`),
nên hai kernel chạy trên đó chấm đúng cùng một tập phân tử. Nhờ vậy so được **bắt
cặp theo phân tử** — công cụ duy nhất đủ nhạy để phát hiện thay đổi nhỏ, thứ mà
bảng điểm LB không làm được (hiệu nhỏ nhất phát hiện được trên public LB là
7,6–11,6 điểm; xem docs/nhat-ky.md mục 1.3).

    uv run python scripts/compare_holdout.py holdout_e2e_casmi26_ho_probe3.csv \
                                             holdout_e2e_casmi26_libtau095.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ARTIFACTS = Path("artifacts")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", help="tệp kết quả thứ nhất (mốc so sánh)")
    ap.add_argument("b", help="tệp kết quả thứ hai (biến thể)")
    ap.add_argument("--n-boot", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pa = ARTIFACTS / args.a if not args.a.startswith("/") else Path(args.a)
    pb = ARTIFACTS / args.b if not args.b.startswith("/") else Path(args.b)
    A = pd.read_csv(pa).set_index("molecule_id")
    B = pd.read_csv(pb).set_index("molecule_id")
    common = A.index.intersection(B.index)
    if len(common) < len(A) or len(common) < len(B):
        print(f"CẢNH BÁO: chỉ {len(common)} phân tử chung "
              f"(A có {len(A)}, B có {len(B)}) — hai lần chạy khác holdout?")
    A, B = A.loc[common], B.loc[common]
    print(f"{len(common)} phân tử chung | A={args.a} | B={args.b}")
    print(f"  MRR A = {A.rr.mean():.4f}   (Class 1 {A[A.group=='PART'].rr.mean():.4f}, "
          f"Class 2 {A[A.group=='FULL'].rr.mean():.4f})")
    print(f"  MRR B = {B.rr.mean():.4f}   (Class 1 {B[B.group=='PART'].rr.mean():.4f}, "
          f"Class 2 {B[B.group=='FULL'].rr.mean():.4f})")

    ra, rb = A.rr.to_numpy(), B.rr.to_numpy()
    n = len(ra)
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, n, size=(args.n_boot, n))
    d = rb[idx].mean(axis=1) - ra[idx].mean(axis=1)
    lo, hi = np.quantile(d, [0.025, 0.975])
    print(f"\n  hiệu (B − A) = {rb.mean() - ra.mean():+.4f}  "
          f"khoảng tin cậy 95% [{lo:+.4f}; {hi:+.4f}]  "
          f"P(B tốt hơn) = {(d > 0).mean():.3f}")
    if lo > 0:
        print("  -> B TỐT HƠN có ý nghĩa.")
    elif hi < 0:
        print("  -> B TỆ HƠN có ý nghĩa.")
    else:
        print("  -> KHÔNG phân biệt được với nhiễu.")

    for g in ("PART", "FULL"):
        m = (A.group == g).to_numpy()
        if m.sum() < 5:
            continue
        dd = rb[idx][:, m].mean(axis=1) - ra[idx][:, m].mean(axis=1)
        l, h = np.quantile(dd, [0.025, 0.975])
        lab = "Class 1" if g == "PART" else "Class 2"
        print(f"  {lab}: hiệu {rb[m].mean() - ra[m].mean():+.4f} "
              f"[{l:+.4f}; {h:+.4f}]  P={float((dd > 0).mean()):.3f}")

    # Phân rã có ích: độ phủ × thứ hạng có điều kiện.
    print(f"\n  độ phủ: A {A.covered.mean():.3f}  B {B.covered.mean():.3f}")
    ca = A[A.covered].rr.mean() if A.covered.any() else float("nan")
    cb = B[B.covered].rr.mean() if B.covered.any() else float("nan")
    print(f"  thứ hạng có điều kiện: A {ca:.4f}  B {cb:.4f}")


if __name__ == "__main__":
    main()
