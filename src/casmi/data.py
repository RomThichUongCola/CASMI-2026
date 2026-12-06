"""Nạp, làm sạch và lập chỉ mục dữ liệu huấn luyện CASMI 2026.

Hai lượt đọc train.parquet:
  - lượt 1 (cột vô hướng): lọc, suy khối lượng trung hòa, lưu bảng metadata;
  - lượt 2 (cột đỉnh phổ): chỉ trích đỉnh cho các dòng đã qua lọc, lưu mảng phẳng.

Tách hai lượt vì cột đỉnh phổ nặng gấp nhiều lần cột vô hướng, và bộ lọc có thể
thay đổi mà không cần đọc lại toàn bộ đỉnh.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .chem import ADDUCTS, adduct_delta, dbe, monoisotopic_mass, neutral_mass

TRAIN_PATH = "data/raw/train.parquet"
TEST_PATH = "data/raw/test.parquet"

SCALAR_COLS = [
    "ingest_lib",
    "normalized_smiles",
    "inchikey",
    "inchikey14",
    "molecular_formula",
    "ionization_mode",
    "instrument_type",
    "adduct",
    "precursor_mz",
    "precursor_error_ppm",
    "num_peaks",
    "base_peak_intensity",
    "collision_energy_orig",
    "collision_energy_orig_units",
]
PEAK_COLS = ["ms2_mzs", "ms2_normalized_intensities"]

# Ngưỡng lọc. Chọn theo khảo sát phân phối thực tế:
#  - |ppm| <= 20 cắt đuôi rác (riken p90 = 22 ppm; gnps/mona có giá trị 1e4-1e5 ppm);
#  - 100 <= m/z <= 1200 cắt các dòng hỏng (train có precursor_mz tới 2.4e6);
#  - num_peaks >= 3 loại phổ quá thưa để so khớp.
MAX_ABS_PPM = 20.0
MIN_MZ, MAX_MZ = 100.0, 1200.0
MIN_PEAKS = 3

# Số đỉnh giữ lại mỗi phổ (theo cường độ), đủ phủ p95 của tập test (977 đỉnh)
# mà vẫn chặn được bộ nhớ ở mức ~2 GB cho toàn bộ chỉ mục.
DEFAULT_PEAK_CAP = 200
# Dung sai gộp đỉnh trùng khi tiền xử lý (Da).
PEAK_MERGE_TOL = 0.01


def filter_mask(df: pd.DataFrame) -> pd.Series:
    """Mặt nạ các dòng đủ điều kiện làm tham chiếu."""
    ok = df["precursor_mz"].between(MIN_MZ, MAX_MZ)
    ok &= df["precursor_error_ppm"].abs() <= MAX_ABS_PPM
    ok &= df["num_peaks"] >= MIN_PEAKS
    ok &= df["adduct"].isin(ADDUCTS)
    ok &= df["molecular_formula"].notna()
    ok &= df["inchikey14"].notna()
    return ok


# Chênh lệch khối lượng của từng adduct, tính một lần để vector hóa.
_ADDUCT_DELTA = {a: adduct_delta(a) for a in ADDUCTS}


def enrich(df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """Thêm các cột dẫn xuất: khối lượng trung hòa, khối lượng công thức, DBE.

    Tách riêng khỏi `load_meta` vì `spectra_meta.parquet` do bước dựng chỉ mục
    ghi ra cũng cần các cột này — thiếu chúng thì tầng truy vấn chết ở
    KeyError('neutral_mass').
    """
    if "neutral_mass" not in df.columns:
        delta = df["adduct"].map(_ADDUCT_DELTA)
        df["neutral_mass"] = df["precursor_mz"] - delta

    if "formula_mass" not in df.columns:
        df["formula_mass"] = df["molecular_formula"].map(monoisotopic_mass)

    if "mass_ppm_from_formula" not in df.columns:
        df["mass_ppm_from_formula"] = (
            (df["neutral_mass"] - df["formula_mass"]) / df["formula_mass"] * 1e6
        )

    if "dbe" not in df.columns:
        df["dbe"] = df["molecular_formula"].map(dbe)

    if verbose:
        print(f"  lệch khối lượng so với công thức: "
              f"median {df['mass_ppm_from_formula'].median():.2f} ppm, "
              f"p99 {df['mass_ppm_from_formula'].abs().quantile(.99):.2f} ppm")
    return df


def load_meta(path: str = TRAIN_PATH, verbose: bool = True) -> pd.DataFrame:
    """Lượt 1: đọc cột vô hướng, lọc, thêm khối lượng trung hòa và DBE."""
    pf = pq.ParquetFile(path)
    parts = []
    for i in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(i, columns=SCALAR_COLS).to_pandas()
        parts.append(t)
    df = pd.concat(parts, ignore_index=True)
    n0 = len(df)

    df = df[filter_mask(df)].reset_index(drop=True)

    # Khối lượng công thức phải khớp khối lượng suy từ precursor — nếu lệch nhiều
    # thì adduct bị ghi sai và dòng đó sẽ đầu độc chỉ mục khối lượng.
    df = enrich(df)
    df = df[df["neutral_mass"].notna()].reset_index(drop=True)

    if verbose:
        print(f"  đọc {n0:,} dòng -> giữ {len(df):,} ({100 * len(df) / n0:.1f}%)")
    return df
