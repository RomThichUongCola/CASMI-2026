"""Chạy pipeline tra cứu trên TẬP TEST THẬT và sinh bài nộp.

Ngoài việc tạo submission, script này còn là một phép đo: phân phối điểm cosine
trên test cho biết bao nhiêu phần trăm phân tử test có phổ tham chiếu gần như
trùng trong thư viện (tức là lớp Class 1). Đó là con số mà ta không thể biết
nếu chỉ nhìn vào holdout dựng từ train.

Lưu ý: không tự chấm điểm được vì đáp án test không công bố. Chỉ đo được hình
dạng phân phối điểm và tạo file nộp hợp lệ.
"""

from __future__ import annotations

import argparse, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from casmi.chem import ADDUCTS, adduct_delta
from casmi.index import ReferenceIndex, SpectrumStore, StructureIndex
from casmi.retrieval import cosine, prep_spectrum, preprocess

TEST_PATH = "data/raw/test.parquet"
MAX_SUBMIT = 25
DELTA = {a: adduct_delta(a) for a in ADDUCTS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol-ppm", type=float, default=3.0)
    ap.add_argument("--max-refs", type=int, default=25)
    ap.add_argument("--out", default="artifacts/submission_cosine.csv")
    args = ap.parse_args()

    t0 = time.time()
    store = SpectrumStore.load()
    meta = store.meta
    ref_index = ReferenceIndex(meta)
    db = StructureIndex.from_meta(meta)
    print(f"{len(store):,} phổ tham chiếu, {len(db):,} cấu trúc, {time.time()-t0:.0f}s")

    te = pd.read_parquet(TEST_PATH)
    te["neutral_mass"] = te["precursor_mz"] - te["adduct"].map(DELTA)
    n_bad = te["neutral_mass"].isna().sum()
    if n_bad:
        print(f"  cảnh báo: {n_bad} phổ test có adduct lạ")
    print(f"tập test: {len(te)} phổ / {te.molecule_id.nunique()} phân tử, "
          f"{te.neutral_mass.notna().sum()} phổ chuyển được khối lượng trung hòa")

    # Phổ truy vấn phải đi qua CÙNG tiền xử lý như kho tham chiếu, nếu không
    # hai phía bị xử lý khác nhau và điểm cosine vô nghĩa.
    q_peaks = [prep_spectrum(*preprocess(mz, it))
               for mz, it in zip(te["ms2_mzs"], te["ms2_normalized_intensities"])]
    mol_ids = te["molecule_id"].to_numpy()
    groups = pd.Series(np.arange(len(te))).groupby(mol_ids).apply(list).to_dict()

    key_to_smiles = dict(zip(db.keys.tolist(), db.smiles.tolist()))

    # Cache phổ tham chiếu đã tiền xử lý: cùng một dòng bị chấm lại rất
    # nhiều lần qua các phân tử khác nhau, chuẩn hóa lại mỗi lần là lãng phí.
    prep_cache: dict[int, tuple] = {}

    def ref_peaks(row: int):
        hit = prep_cache.get(row)
        if hit is None:
            hit = prep_spectrum(*store.peaks(row))
            prep_cache[row] = hit
        return hit

    rows, diag = [], []
    t1 = time.time()
    for mi, (mol, idxs) in enumerate(groups.items()):
        idxs = list(idxs)
        masses = te["neutral_mass"].to_numpy()[idxs]
        cand: set[str] = set()
        for m in masses:
            if np.isfinite(m):
                sl = db.window(float(m), args.tol_ppm)
                cand.update(db.keys[sl].tolist())
        cand_keys = np.array(sorted(cand))

        if len(cand_keys):
            has_ref = ref_index.has(cand_keys)
            scores = np.full(len(cand_keys), -np.inf)
            for ci in np.flatnonzero(has_ref):
                rws = ref_index.rows(cand_keys[ci])[: args.max_refs]
                best = 0.0
                for r in rws:
                    bm, bi = ref_peaks(int(r))
                    for i in idxs:
                        am, ai = q_peaks[i]
                        c = cosine(am, ai, bm, bi, tol_da=0.01)
                        if c > best:
                            best = c
                scores[ci] = best
            order = np.argsort(-scores, kind="stable")
            top = [cand_keys[j] for j in order[:MAX_SUBMIT]
                   if np.isfinite(scores[j])]
            best_score = float(scores[order[0]]) if np.isfinite(scores[order[0]]) else 0.0
        else:
            top, best_score = [], 0.0

        picked = [key_to_smiles[k] for k in top if k in key_to_smiles][:MAX_SUBMIT]
        if not picked and len(cand_keys):
            # Không ứng viên nào có phổ tham chiếu để chấm điểm, nhưng đáp án
            # vẫn có thể nằm trong bể khối lượng. Nộp thẳng bể còn hơn để trống:
            # xác suất nhỏ vẫn lớn hơn không.
            picked = [key_to_smiles[k] for k in cand_keys[:MAX_SUBMIT]
                      if k in key_to_smiles]
        if not picked:
            picked = ["C"]  # bể rỗng: giữ đúng số dòng với SMILES hợp lệ
        rows.append({"molecule_id": mol, "smiles": ";".join(picked)})
        diag.append({"molecule_id": mol, "pool": len(cand_keys),
                     "n_scored": int(np.isfinite(scores).sum()) if len(cand_keys) else 0,
                     "best_cosine": best_score})

        if (mi + 1) % 50 == 0:
            print(f"  {mi+1}/{len(groups)} ({time.time()-t1:.0f}s)", flush=True)

    sub = pd.DataFrame(rows)
    sample = pd.read_csv("data/raw/sample_submission.csv")
    sub = sample[["molecule_id"]].merge(sub, on="molecule_id", how="left")
    sub["smiles"] = sub["smiles"].fillna("C")
    sub.to_csv(args.out, index=False)

    d = pd.DataFrame(diag)
    d.to_csv("artifacts/test_diagnostics.csv", index=False)
    print(f"\n-> {args.out} ({len(sub)} dòng, khớp mẫu: "
          f"{set(sub.molecule_id) == set(sample.molecule_id)})")

    # Phân phối điểm: thước đo trực tiếp tỷ lệ Class 1 trong tập test.
    print("\n=== Phân phối cosine tốt nhất mỗi phân tử test ===")
    for lo, hi in [(0.99, 1.01), (0.9, 0.99), (0.8, 0.9), (0.7, 0.8),
                   (0.5, 0.7), (0.3, 0.5), (0.0, 0.3)]:
        n = int(((d.best_cosine >= lo) & (d.best_cosine < hi)).sum())
        print(f"  [{lo:.2f},{hi:.2f}): {n:>4}  ({100*n/len(d):>5.1f}%)")
    print(f"  không chấm được điểm nào: {int((d.n_scored == 0).sum())}")
    print(f"  bể ứng viên trung vị: {d.pool.median():.0f}  "
          f"| cosine>=0.9: {int((d.best_cosine>=0.9).sum())} phân tử")
    print(f"\ntổng thời gian: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
