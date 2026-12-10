"""Chạy engine cosine trên harness ba lớp và quét kịch bản tỷ lệ lớp.

Đo MRR theo từng lớp một lần, rồi suy MRR tổng cho mọi tỷ lệ lớp bằng trung bình
có trọng số — vì hành vi của engine với một phân tử chỉ phụ thuộc lớp của nó.
Nhờ vậy không phải chạy lại engine cho từng kịch bản.
"""

from __future__ import annotations

import argparse, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from casmi.harness import CLASS1, CLASS2, CLASS3, build, evaluate
from casmi.index import ReferenceIndex, SpectrumStore, StructureIndex
from casmi.retrieval import cosine, prep_spectrum

TOL_PPM, MAX_REFS = 5.0, 25


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--tol-ppm", type=float, default=TOL_PPM)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    store = SpectrumStore.load()
    meta = store.meta
    n = 3 * args.per_class
    h = build(meta, n_molecules=n, mix=(1 / 3, 1 / 3, 1 / 3), seed=args.seed)
    print(h.describe())

    ref_index = ReferenceIndex(meta.iloc[h.ref_rows], row_ids=h.ref_rows)
    db = StructureIndex.from_meta(meta)
    print(f"tham chiếu: {len(ref_index):,} cấu trúc | CSDL ứng viên: {len(db):,} "
          f"| cấu trúc bị giấu (Class 3): {len(h.hidden_keys)}")

    q_mass = meta["neutral_mass"].to_numpy()[h.query_rows]
    q_mol = pd.factorize(h.answer_key)[0]
    q_peaks = [prep_spectrum(*store.peaks(int(r))) for r in h.query_rows]

    cache: dict[int, tuple] = {}

    def ref_peaks(row: int):
        hit = cache.get(row)
        if hit is None:
            hit = prep_spectrum(*store.peaks(row))
            cache[row] = hit
        return hit

    def rank_of(rows: np.ndarray, true_key: str):
        cand: set[str] = set()
        for i in rows:
            m = q_mass[i]
            if np.isfinite(m):
                cand.update(db.keys[db.window(float(m), args.tol_ppm)].tolist())
        cand -= h.hidden_keys          # mô phỏng cấu trúc vắng khỏi CSDL công khai
        if not cand:
            return None
        cand_keys = np.array(sorted(cand))
        scores = np.full(len(cand_keys), -np.inf)
        for ci in np.flatnonzero(ref_index.has(cand_keys)):
            best = 0.0
            for r in ref_index.rows(cand_keys[ci])[:MAX_REFS]:
                bm, bi = ref_peaks(int(r))
                for i in rows:
                    am, ai = q_peaks[i]
                    c = cosine(am, ai, bm, bi, tol_da=0.01)
                    if c > best:
                        best = c
            scores[ci] = best
        order = np.argsort(-scores, kind="stable")
        pos = np.flatnonzero(cand_keys[order] == true_key)
        if pos.size == 0 or not np.isfinite(scores[cand_keys == true_key][0]):
            return None
        return int(pos[0]) + 1

    print("chấm điểm...")
    res = evaluate(h, rank_of)
    print(f"\n=== KẾT QUẢ THEO LỚP ({time.time()-t0:.0f}s) ===")
    for c, name in ((CLASS1, "Class 1 (có phổ tham chiếu)"),
                    (CLASS2, "Class 2 (cấu trúc có, phổ không)"),
                    (CLASS3, "Class 3 (vắng cả hai)")):
        print(f"  {name:>34}: n={res[f'n_class{c}']:>4}  "
              f"MRR={res[f'mrr_class{c}']:.4f}  top1={res.get(f'top1_class{c}', float('nan')):.3f}")
    print(f"  {'tổng (tỷ lệ cân bằng)':>34}: MRR={res['mrr']:.4f}  "
          f"xếp được {res['ranked']}/{res['n_molecules']}")

    m1, m2, m3 = res["mrr_class1"], res["mrr_class2"], res["mrr_class3"]
    print("\n=== MRR TỔNG THEO KỊCH BẢN TỶ LỆ LỚP ===")
    print(f"{'Class 1':>8} {'Class 2':>8} {'Class 3':>8} {'MRR tổng':>10}")
    for w1, w2, w3 in [(1, 0, 0), (0.6, 0.3, 0.1), (0.5, 0.3, 0.2), (0.4, 0.4, 0.2),
                       (0.34, 0.33, 0.33), (0.2, 0.4, 0.4), (0.1, 0.3, 0.6), (0, 0.5, 0.5)]:
        print(f"{w1:>8.0%} {w2:>8.0%} {w3:>8.0%} {w1*m1 + w2*m2 + w3*m3:>10.4f}")
    print("\nLưu ý: tỷ lệ lớp thật của tập test ẩn KHÔNG biết được, nên bảng này là "
          "bản đồ quyết định, không phải dự báo điểm.")
    pd.DataFrame([res]).to_csv("artifacts/harness_cosine.csv", index=False)
    print(f"-> artifacts/harness_cosine.csv  (tổng {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
