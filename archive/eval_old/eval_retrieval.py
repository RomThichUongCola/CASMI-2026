"""Baseline xếp hạng bằng cosine phổ, đo MRR@25 trên holdout khóa theo cấu trúc.

Hai chế độ, tương ứng hai lớp phân tử của ban tổ chức:
  --mode class1  giữ một phần phổ của phân tử truy vấn làm tham chiếu. Đo xem
                 cỗ máy tra cứu có xếp đúng không, khi có phổ tham chiếu.
  --mode class2  xóa toàn bộ phổ của phân tử truy vấn khỏi tham chiếu. Đo mức
                 mất mát khi cấu trúc có trong CSDL nhưng không có phổ.

Chênh lệch giữa hai chế độ chính là phần điểm mà tầng fingerprint/analog phải
gánh — và là lý do tồn tại của nó.
"""

from __future__ import annotations

import argparse, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from casmi.index import ReferenceIndex, SpectrumStore, StructureIndex
from casmi.metrics import decomposition
from casmi.retrieval import cosine, prep_spectrum
from casmi.splits import class1_split, class2_split, sample_test_like_molecules

TOL_PPM = 3.0
MAX_REFS_PER_STRUCT = 25
N_MOLECULES = 400


def build_split(store: SpectrumStore, mode: str, seed: int = 0):
    meta = store.meta
    holdout = sample_test_like_molecules(meta, n_molecules=N_MOLECULES, seed=seed)
    if mode == "class1":
        ref_mask, query_mask = class1_split(meta, holdout, frac_ref=0.5, seed=seed)
    else:
        ref_mask, query_mask = class2_split(meta, holdout)
    ref_mask = np.asarray(ref_mask).astype(bool)
    query_mask = np.asarray(query_mask).astype(bool)
    # Chỉ truy vấn trên phổ timsTOF trong dải khối lượng của test.
    query_mask &= (meta["instrument_type"] == "timsTOF").to_numpy()
    query_mask &= meta["neutral_mass"].between(200, 500).to_numpy()
    return ref_mask, query_mask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["class1", "class2"], default="class1")
    ap.add_argument("--tol-ppm", type=float, default=TOL_PPM)
    ap.add_argument("--n-molecules", type=int, default=N_MOLECULES)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    print("Nạp kho phổ...")
    store = SpectrumStore.load()
    meta = store.meta
    print(f"  {len(store):,} phổ, {time.time()-t0:.0f}s")

    ref_mask, query_mask = build_split(store, args.mode, args.seed)
    ref_rows = np.flatnonzero(ref_mask)
    q_rows = np.flatnonzero(query_mask)
    print(f"  tham chiếu: {len(ref_rows):,} phổ | truy vấn: {len(q_rows):,} phổ "
          f"thuộc {len(set(meta['inchikey14'].to_numpy()[q_rows]))} phân tử")

    ref_meta = meta.iloc[ref_rows]
    ref_index = ReferenceIndex(ref_meta, row_ids=ref_rows)
    db = StructureIndex.from_meta(meta)  # CSDL cấu trúc = toàn bộ train
    print(f"  CSDL cấu trúc: {len(db):,} | cấu trúc có phổ tham chiếu: {len(ref_index):,}")

    _cache: dict[int, tuple] = {}

    def ref_peaks(row: int):
        if row not in _cache:
            _cache[row] = prep_spectrum(*store.peaks(row))
        return _cache[row]

    q_keys = meta["inchikey14"].to_numpy()[q_rows]
    q_mass = meta["neutral_mass"].to_numpy()[q_rows]
    q_mol = pd.factorize(q_keys)[0]
    n_mol = q_mol.max() + 1

    query_peaks = [prep_spectrum(*store.peaks(int(r))) for r in q_rows]

    print(f"\nChấm điểm {n_mol} phân tử...")
    ranks: list[int | None] = []
    covered: list[bool] = []
    t1 = time.time()
    for mi in range(n_mol):
        sel = np.flatnonzero(q_mol == mi)
        true_key = q_keys[sel[0]]

        # Bể ứng viên = hợp các cửa sổ khối lượng qua mọi phổ của phân tử.
        cand: set[str] = set()
        for i in sel:
            sl = db.window(q_mass[i], args.tol_ppm)
            cand.update(db.keys[sl].tolist())
        covered.append(true_key in cand)
        if not cand:
            ranks.append(None)
            continue

        cand_keys = np.array(sorted(cand))
        has_ref = ref_index.has(cand_keys)

        scores = np.full(len(cand_keys), -np.inf)
        for ci in np.flatnonzero(has_ref):
            rows = ref_index.rows(cand_keys[ci])[:MAX_REFS_PER_STRUCT]
            best = 0.0
            for r in rows:
                bm, bi = ref_peaks(int(r))
                for i in sel:
                    am, ai = query_peaks[i]
                    c = cosine(am, ai, bm, bi, tol_da=0.01)
                    if c > best:
                        best = c
            scores[ci] = best

        order = np.argsort(-scores, kind="stable")
        pos = np.flatnonzero(cand_keys[order] == true_key)
        if pos.size == 0:
            ranks.append(None)
        else:
            scores_true = scores[cand_keys == true_key][0]
            if not np.isfinite(scores_true):
                ranks.append(None)  # đáp án không có phổ tham chiếu -> không xếp được
            else:
                ranks.append(int(pos[0]) + 1)

        if (mi + 1) % 50 == 0:
            print(f"  {mi+1}/{n_mol} ({time.time()-t1:.0f}s)", flush=True)

    res = decomposition(ranks, covered)
    print("\n=== KẾT QUẢ ({}) ===".format(args.mode))
    for k, v in res.items():
        print(f"  {k:>26}: {v:.4f}" if isinstance(v, float) else f"  {k:>26}: {v}")
    n_rankable = sum(1 for r in ranks if r is not None)
    print(f"  {'xếp được thứ hạng':>26}: {n_rankable}/{len(ranks)}")
    pd.DataFrame({"molecule": np.arange(n_mol), "rank": ranks,
                  "covered": covered}).to_csv(f"artifacts/ranks_{args.mode}.csv", index=False)
    print(f"\n-> artifacts/ranks_{args.mode}.csv  (tổng {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
