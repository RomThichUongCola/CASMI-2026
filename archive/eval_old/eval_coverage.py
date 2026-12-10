"""Đo nửa đầu của MRR: độ phủ của bể ứng viên theo dung sai khối lượng.

Chưa dùng tới mô hình nào. Nếu đáp án không nằm trong bể thì mọi tầng xếp hạng
phía sau đều vô nghĩa, nên đây là thứ phải đo trước khi viết ranker.

Chú ý về phạm vi: cơ sở dữ liệu cấu trúc ở đây dựng từ chính train (268k cấu
trúc), nhỏ hơn PubChem/COCONUT rất nhiều. Vì vậy độ phủ đo được là CẬN DƯỚI so
với cuộc thi thật — cuộc thi có nhiều ứng viên đúng hơn, nhưng cũng nhiều
nhiễu hơn.
"""

from __future__ import annotations

import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from casmi.data import load_meta
from casmi.index import StructureIndex
from casmi.metrics import recall_at_k, summarize_pool_sizes
from casmi.splits import sample_test_like_molecules

TOLERANCES = (1.0, 2.0, 3.0, 5.0, 10.0)
N_MOLECULES = 400
SEED = 0


def main() -> None:
    print("Nạp metadata train...")
    meta = load_meta()

    print(f"\nChọn {N_MOLECULES} phân tử giống test (timsTOF, 200-500 Da)...")
    holdout = sample_test_like_molecules(
        meta, n_molecules=N_MOLECULES, seed=SEED
    )
    print(f"  đã chọn {len(holdout)} phân tử")

    # Cơ sở dữ liệu cấu trúc = toàn bộ cấu trúc trong train (kể cả phân tử
    # truy vấn), mô phỏng việc cấu trúc có trong CSDL công khai nhưng không có
    # phổ tham chiếu — đúng định nghĩa Class 2 của ban tổ chức.
    db = StructureIndex.from_meta(meta)
    print(f"  CSDL cấu trúc: {len(db):,} cấu trúc")

    q = meta[meta["inchikey14"].isin(set(holdout.tolist()))]
    q = q[q["instrument_type"] == "timsTOF"]
    q = q[q["neutral_mass"].between(200, 500)]
    print(f"  phổ truy vấn: {len(q):,} thuộc {q['inchikey14'].nunique()} phân tử")

    keys = q["inchikey14"].to_numpy()
    masses = q["neutral_mass"].to_numpy()
    molid = pd.factorize(keys)[0]
    n_mol = molid.max() + 1

    print(f"\n{'ppm':>5} {'bể/phổ':>9} {'phủ/phổ':>9} {'bể/phân tử':>11} "
          f"{'phủ/phân tử':>12} {'recall@25':>10} {'bể<=25':>8}")
    print("-" * 74)
    rows = []
    for tol in TOLERANCES:
        sizes = np.empty(len(q), dtype=np.int64)
        inside = np.zeros(len(q), dtype=bool)
        for i, (m, k) in enumerate(zip(masses, keys)):
            sl = db.window(m, tol)
            sizes[i] = sl.stop - sl.start
            inside[i] = k in set(db.keys[sl].tolist())

        union_size = np.zeros(n_mol, dtype=np.int64)
        union_inside = np.zeros(n_mol, dtype=bool)
        for mi in range(n_mol):
            sel = molid == mi
            # Hợp các bể qua mọi phổ của phân tử, đúng như khi nộp một danh
            # sách duy nhất cho mỗi phân tử.
            cand = set()
            for m in masses[sel]:
                sl = db.window(m, tol)
                cand.update(db.keys[sl].tolist())
            union_size[mi] = len(cand)
            union_inside[mi] = keys[sel][0] in cand

        rows.append({
            "tol_ppm": tol,
            "median_pool_spectrum": float(np.median(sizes)),
            "coverage_spectrum": float(inside.mean()),
            "median_pool_molecule": float(np.median(union_size)),
            "coverage_molecule": float(union_inside.mean()),
            "recall25": recall_at_k(union_size, union_inside, 25),
            "frac_pool_le_25": float((union_size <= 25).mean()),
        })
        r = rows[-1]
        print(f"{tol:>5.0f} {r['median_pool_spectrum']:>9.0f} "
              f"{100 * r['coverage_spectrum']:>8.1f}% "
              f"{r['median_pool_molecule']:>11.0f} "
              f"{100 * r['coverage_molecule']:>11.1f}% "
              f"{100 * r['recall25']:>9.1f}% "
              f"{100 * r['frac_pool_le_25']:>7.1f}%")

    out = pd.DataFrame(rows)
    out.to_csv("artifacts/coverage.csv", index=False)
    print("\n-> artifacts/coverage.csv")


if __name__ == "__main__":
    main()
