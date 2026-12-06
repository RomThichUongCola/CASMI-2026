"""Truy nguyên 1.213 phổ placeholder về dòng gốc trong train.

Adversarial validation cho biết placeholder được rút theo *phân tử* trong một
cửa sổ khối lượng. Script này trả lời ba câu hỏi còn lại:

  1. Mỗi phổ placeholder ứng với dòng nào trong train? (khớp theo khóa ghép
     precursor_mz + adduct + kiểu ion hóa + cường độ đỉnh mạnh nhất + số đỉnh)
  2. Với 400 phân tử đó, train có tổng bao nhiêu phổ — tức ban tổ chức đã lọc
     bớt bao nhiêu phần trăm phổ của mỗi phân tử?
  3. Các dòng gốc đó có qua `filter_mask` không? Nếu không, chỉ mục tham chiếu
     của ta đang thiếu đúng những tham chiếu mà tập truy vấn cần.

Khóa ghép dùng cường độ đỉnh mạnh nhất vì đó là số thực đo được, gần như duy
nhất cho từng phổ; số đỉnh và m/z tiền chất chặn nốt phần còn lại.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from casmi.data import filter_mask  # noqa: E402

TRAIN = "data/raw/train.parquet"
TEST = "data/raw/test.parquet"
ARTIFACTS = Path("artifacts")

KEY_COLS = ["precursor_mz", "adduct", "ionization_mode", "base_peak_intensity", "num_peaks"]
TRAIN_COLS = KEY_COLS + [
    "inchikey14", "ingest_lib", "instrument_type", "molecular_formula",
    "precursor_error_ppm",
]


def load_train_scalars() -> pd.DataFrame:
    pf = pq.ParquetFile(TRAIN)
    parts = []
    for i in range(pf.metadata.num_row_groups):
        parts.append(pf.read_row_group(i, columns=TRAIN_COLS).to_pandas())
    return pd.concat(parts, ignore_index=True)


def load_test_keys() -> pd.DataFrame:
    t = pq.ParquetFile(TEST).read().to_pandas()
    t["num_peaks"] = t.ms2_mzs.map(len)
    return t


def main() -> None:
    print("đọc cột vô hướng toàn bộ train ...")
    tr = load_train_scalars()
    tr["_row"] = np.arange(len(tr))
    print(f"  {len(tr):,} dòng")
    te = load_test_keys()
    print(f"  test: {len(te):,} phổ / {te.molecule_id.nunique()} phân tử")

    # Khớp theo khóa ghép. m/z và cường độ là số thực nên làm tròn về 6 chữ số.
    for df in (tr, te):
        df["_k"] = (
            df.precursor_mz.round(6).astype(str) + "|" + df.adduct.astype(str) + "|"
            + df.ionization_mode.astype(str) + "|"
            + df.base_peak_intensity.round(6).astype(str) + "|"
            + df.num_peaks.astype(str)
        )
    lut = tr.drop_duplicates("_k").set_index("_k")
    hit = te["_k"].isin(lut.index)
    print(f"\nkhớp được {hit.sum():,}/{len(te):,} phổ placeholder với train "
          f"({hit.mean() * 100:.2f}%)")
    # Khóa ghép có thể trùng giữa nhiều dòng train; đo độ mơ hồ.
    dup = tr["_k"].duplicated(keep=False)
    print(f"  khóa ghép không duy nhất ở {dup.sum():,} dòng train "
          f"({dup.mean() * 100:.3f}%) — nếu cao thì kết luận dưới đây yếu")

    matched = te.loc[hit, ["molecule_id", "_k"]].join(lut, on="_k")

    # 1) Độ phủ phổ mỗi phân tử: placeholder lấy bao nhiêu trong số có sẵn.
    n_te = matched.groupby("molecule_id").size().rename("n_placeholder")
    n_tr = matched.groupby("molecule_id").inchikey14.nunique().rename("n_keys")
    keys = matched.groupby("molecule_id").inchikey14.first()
    avail = (
        tr[tr.inchikey14.isin(set(keys.dropna().tolist()))]
        .groupby("inchikey14").size().rename("n_train")
    )
    per_mol = pd.concat([n_te, keys, n_tr], axis=1)
    per_mol["n_train"] = per_mol.inchikey14.map(avail)
    per_mol["frac_used"] = per_mol.n_placeholder / per_mol.n_train

    print(f"\n400 phân tử placeholder, đối chiếu với toàn bộ train:")
    print(f"  phân tử khớp được inchikey14: {per_mol.inchikey14.notna().sum()}")
    print(f"  phổ có trong train (của chính các phân tử đó): "
          f"{per_mol.n_train.sum():,.0f}")
    print(f"  phổ placeholder dùng: {per_mol.n_placeholder.sum():,} "
          f"({per_mol.n_placeholder.sum() / per_mol.n_train.sum() * 100:.1f}%)")
    print(f"  tỉ lệ dùng mỗi phân tử: trung vị {per_mol.frac_used.median():.3f}, "
          f"p10 {per_mol.frac_used.quantile(.1):.3f}, "
          f"p90 {per_mol.frac_used.quantile(.9):.3f}")
    print(f"  phân tử dùng hết toàn bộ phổ có trong train: "
          f"{(per_mol.frac_used >= 0.999).sum()}")
    print(f"  phân tử bị lấy đúng 9 phổ (trần đề bài): "
          f"{(per_mol.n_placeholder == 9).sum()}")
    print(f"  số phân tử placeholder khớp >1 inchikey14: "
          f"{(per_mol.n_keys > 1).sum()}")

    # 2) Dòng gốc có qua bộ lọc dựng chỉ mục không?
    ok = filter_mask(matched)
    print(f"\nbộ lọc dựng chỉ mục trên các dòng gốc của placeholder:")
    print(f"  qua lọc: {ok.sum():,}/{len(matched):,} ({ok.mean() * 100:.2f}%)")
    reasons = {
        "m/z ngoài [100, 1200]": ~matched.precursor_mz.between(100.0, 1200.0),
        "|ppm| > 20": matched.precursor_error_ppm.abs() > 20.0,
        "ppm thiếu": matched.precursor_error_ppm.isna(),
        "dưới 3 đỉnh": matched.num_peaks < 3,
        "công thức thiếu": matched.molecular_formula.isna(),
        "inchikey14 thiếu": matched.inchikey14.isna(),
    }
    for k, v in reasons.items():
        n = int(np.asarray(v).sum())
        if n:
            print(f"  bị loại vì {k}: {n:,}")

    # 3) Thư viện nguồn của các dòng gốc.
    print("\nnguồn của dòng gốc (ingest_lib):")
    for k, v in matched.ingest_lib.value_counts().head(6).items():
        print(f"  {str(k):<14s} {v:,}")

    out = per_mol.reset_index()
    out.to_csv(ARTIFACTS / "placeholder_provenance.csv", index=False)
    matched.drop(columns=["_k"]).to_csv(ARTIFACTS / "placeholder_matched_rows.csv",
                                        index=False)
    print(f"\nđã ghi {ARTIFACTS}/placeholder_provenance.csv và "
          f"placeholder_matched_rows.csv")


if __name__ == "__main__":
    main()
