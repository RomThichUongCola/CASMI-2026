"""Lượt 2: trích đỉnh phổ cho các dòng đã qua lọc và lưu chỉ mục dùng lại được.

Ghi theo lô xuống tệp nhị phân (không tích lũy trong RAM) để đỉnh của ~2 triệu
phổ không làm tràn bộ nhớ. Kết quả là ba tệp .bin + offsets, đọc lại bằng
np.memmap nên chỉ nạp đúng đoạn cần dùng khi truy vấn.
"""

from __future__ import annotations

import sys, time
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, "src")
from casmi.data import (
    DEFAULT_PEAK_CAP, PEAK_COLS, PEAK_MERGE_TOL, SCALAR_COLS, TRAIN_PATH,
    filter_mask,
)
from casmi.retrieval import preprocess

OUT = "artifacts"
CAP = DEFAULT_PEAK_CAP


def main() -> None:
    t0 = time.time()
    pf = pq.ParquetFile(TRAIN_PATH)
    n_groups = pf.metadata.num_row_groups

    f_mz = open(f"{OUT}/peaks_mz.bin", "wb")
    f_int = open(f"{OUT}/peaks_int.bin", "wb")
    offsets = [0]
    n_kept = 0
    total_peaks = 0
    meta_parts = []

    for i in range(n_groups):
        tbl = pf.read_row_group(i, columns=SCALAR_COLS + PEAK_COLS)
        df = tbl.to_pandas()
        mask = filter_mask(df).to_numpy()
        if not mask.any():
            continue
        df = df.loc[mask].reset_index(drop=True)
        mz_col = tbl.column("ms2_mzs").to_pylist()
        int_col = tbl.column("ms2_normalized_intensities").to_pylist()
        # to_pylist() trả về toàn bộ row group; lấy đúng các dòng được giữ.
        keep_idx = np.flatnonzero(mask)
        for j in keep_idx:
            mz, it = preprocess(mz_col[j], int_col[j])
            mz.tofile(f_mz)
            it.tofile(f_int)
            offsets.append(offsets[-1] + mz.size)
            total_peaks += mz.size
        meta_parts.append(df.drop(columns=PEAK_COLS))
        n_kept += len(df)
        print(f"  row group {i + 1}/{n_groups}: +{len(df):,} phổ "
              f"(tổng {n_kept:,}, {total_peaks / 1e6:.1f}M đỉnh, "
              f"{time.time() - t0:.0f}s)", flush=True)

    f_mz.close()
    f_int.close()
    np.save(f"{OUT}/peaks_offsets.npy", np.asarray(offsets, dtype=np.int64))

    import pandas as pd
    meta = pd.concat(meta_parts, ignore_index=True)
    meta.to_parquet(f"{OUT}/spectra_meta.parquet", index=False)

    print(f"\nXong: {n_kept:,} phổ, {total_peaks / 1e6:.1f}M đỉnh, "
          f"trung bình {total_peaks / max(n_kept, 1):.0f} đỉnh/phổ")
    print(f"  meta: {len(meta):,} dòng -> {OUT}/spectra_meta.parquet")
    print(f"  thời gian: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
