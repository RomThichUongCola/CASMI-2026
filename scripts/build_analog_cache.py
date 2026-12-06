"""Dựng chỉ mục cho lan truyền tương tự: ma trận phổ chia bin + fingerprint cấu trúc.

Giới hạn ở phổ timsTOF vì tập test đo trên timsTOF — hàng xóm cùng máy đo là
hàng xóm đáng tin hơn, đồng thời cắt bộ nhớ ma trận thưa xuống còn khoảng một
nửa. Ma trận phủ TOÀN BỘ phổ timsTOF; việc loại phổ của phân tử truy vấn được
làm lúc chấm điểm bằng mặt nạ, nên chỉ mục dựng một lần dùng cho mọi harness.
"""

from __future__ import annotations

import sys, time
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, "src")
from casmi.analog import build_fingerprints, build_matrix
from casmi.index import SpectrumStore

OUT = "artifacts"


def main() -> None:
    t0 = time.time()
    store = SpectrumStore.load()
    meta = store.meta
    rows = np.flatnonzero((meta["instrument_type"] == "timsTOF").to_numpy())
    print(f"{len(rows):,} phổ timsTOF làm nguồn hàng xóm")

    print("chia bin...")
    M = build_matrix(store, rows)
    print(f"  ma trận {M.shape}, {M.nnz:,} phần tử khác 0, "
          f"{M.data.nbytes / 1e9:.2f} GB ({time.time()-t0:.0f}s)")
    sp.save_npz(f"{OUT}/analog_bins.npz", M)
    np.save(f"{OUT}/analog_rows.npy", rows)

    # Fingerprint cho cấu trúc của các phổ nguồn, tra theo inchikey14.
    keys = meta["inchikey14"].to_numpy()[rows]
    uniq, inv = np.unique(keys, return_inverse=True)
    smiles = meta["normalized_smiles"].to_numpy()[rows]
    first = np.zeros(len(uniq), dtype=np.int64)
    seen = np.zeros(len(uniq), dtype=bool)
    for i, u in enumerate(inv):
        if not seen[u]:
            seen[u] = True
            first[u] = i
    print(f"tính Morgan fingerprint cho {len(uniq):,} cấu trúc...")
    fps, valid = build_fingerprints(list(smiles[first]))
    print(f"  hợp lệ: {valid.sum():,}/{len(valid):,} ({time.time()-t0:.0f}s)")
    np.save(f"{OUT}/analog_fp.npy", fps)
    np.save(f"{OUT}/analog_fp_valid.npy", valid)
    np.save(f"{OUT}/analog_uniq_keys.npy", uniq.astype(str))
    print(f"xong ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
