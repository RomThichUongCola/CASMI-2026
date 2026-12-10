"""Đo bộ validation ngoài: độ phủ trong bể ứng viên, rồi (tuỳ chọn) chất lượng xếp hạng.

Hai câu hỏi tách bạch, và thứ tự quan trọng:
  1. ĐỘ PHỦ — cấu trúc đáp án có nằm trong bể ứng viên mà pipeline tra không? Không có thì
     mọi cải thiện xếp hạng đều vô nghĩa. Đây là con số Class 2 thật, đo trên phân phối
     ngoài cuộc thi thay vì phân tử lấy từ train.
  2. XẾP HẠNG — với những cấu trúc có trong bể, bộ chấm có đưa đúng lên đầu hàng đồng phân
     cùng công thức không.

Bể dùng để đo là `artifacts/poolprobe/pool_meta.parquet` (710.701 cấu trúc: train +
COCONUT/ChEBI + 436.515 cấu trúc không có phổ) — đúng bể engine-2 dùng.

Dùng:
    uv run python -I scripts/eval_external_validation.py
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", default="artifacts/validation_external.parquet")
    ap.add_argument("--pool", default="artifacts/poolprobe/pool_meta.parquet")
    ap.add_argument("--out", default="artifacts/validation_external_report.json")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    df = pd.read_parquet(a.val)
    if a.limit:
        df = df.head(a.limit)
    print(
        f"{len(df):,} phổ | {df.key14.nunique():,} cấu trúc | "
        f"{df.neutral_mass.min():.0f}–{df.neutral_mass.max():.0f} Da"
    )

    pool = pd.read_parquet(a.pool, columns=["key", "formula", "src"])
    pool["key"] = pool.key.astype(str).str[:14]
    pool_keys = set(pool.key)
    pool["formula"] = pool.formula.astype(str)

    uni = df.drop_duplicates("key14")
    inpool = uni.key14.isin(pool_keys)
    print("\n=== 1. ĐỘ PHỦ ===")
    print(
        f"  cấu trúc có trong bể ứng viên : {int(inpool.sum()):,} / {len(uni):,} "
        f"({inpool.mean():.1%})"
    )
    print(
        f"  nguồn trong bể (src)          : "
        f"{pool[pool.key.isin(set(uni.key14))].src.value_counts().to_dict()}"
    )
    print(
        f"  src=2 nghĩa là cấu trúc KHÔNG có phổ train — đúng chỗ mô hình phải làm việc"
    )

    # công thức khớp: cấu trúc cùng công thức có trong bể không (điều kiện để có nhóm đồng phân)
    by_formula = Counter(pool.formula)
    f_present = [int(by_formula.get(str(f), 0)) for f in uni.formula]
    f_ok = np.array([c >= 2 for c in f_present])
    print(
        f"  công thức có ≥2 cấu trúc trong bể: {int(f_ok.sum()):,} / {len(uni):,} "
        f"({f_ok.mean():.1%})"
    )
    print(
        f"  số cấu trúc cùng công thức (trung vị): {int(np.median([c for c in f_present]))}"
    )

    both = inpool.to_numpy() & f_ok
    print(f"\n  ⇒ vừa có trong bể VỪA có nhóm đồng phân: {int(both.sum()):,} cấu trúc")

    rep = dict(
        n_spectra=int(len(df)),
        n_structures=int(uni.key14.nunique()),
        in_pool=int(inpool.sum()),
        in_pool_frac=round(float(inpool.mean()), 4),
        formula_group_ok=int(f_ok.sum()),
        formula_group_frac=round(float(f_ok.mean()), 4),
        both=int(both.sum()),
        by_instrument=df.instrument.value_counts().head(8).to_dict(),
        by_adduct=df.adduct.value_counts().head(8).to_dict(),
        by_mode=df.ion_mode.value_counts().to_dict(),
        n_peaks_median=float(df.n_peaks.median()),
    )
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1, default=str)
    print("->", a.out)


if __name__ == "__main__":
    main()
