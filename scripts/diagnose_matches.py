"""Truy nguồn các phổ tham chiếu khớp nhất với tập test.

Câu hỏi: phổ khớp nhất đến từ `enveda-180` (thư viện do chính ban tổ chức cung
cấp trong train) hay từ các thư viện công khai (gnps, mona, massbank, riken...)?
Hai khả năng dẫn tới hai kết luận khác nhau về bản chất cuộc thi, nên phải đo
chứ không suy đoán.
"""

from __future__ import annotations

import sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from casmi.chem import ADDUCTS, adduct_delta
from casmi.index import ReferenceIndex, SpectrumStore, StructureIndex
from casmi.retrieval import cosine, prep_spectrum

DELTA = {a: adduct_delta(a) for a in ADDUCTS}
TOL_PPM, MAX_REFS = 3.0, 25


def main() -> None:
    t0 = time.time()
    store = SpectrumStore.load()
    meta = store.meta
    ref_index = ReferenceIndex(meta)
    db = StructureIndex.from_meta(meta)
    libs = meta["ingest_lib"].to_numpy()
    instr = meta["instrument_type"].to_numpy()

    te = pd.read_parquet("data/raw/test.parquet")
    te["neutral_mass"] = te["precursor_mz"] - te["adduct"].map(DELTA)
    q_peaks = [prep_spectrum(np.asarray(mz), np.asarray(it))
               for mz, it in zip(te["ms2_mzs"], te["ms2_normalized_intensities"])]
    groups = pd.Series(np.arange(len(te))).groupby(te["molecule_id"].to_numpy()).apply(list).to_dict()

    cache: dict[int, tuple] = {}

    def ref_peaks(row: int):
        hit = cache.get(row)
        if hit is None:
            hit = prep_spectrum(*store.peaks(row))
            cache[row] = hit
        return hit

    recs = []
    for mi, (mol, idxs) in enumerate(groups.items()):
        idxs = list(idxs)
        cand: set[str] = set()
        for m in te["neutral_mass"].to_numpy()[idxs]:
            if np.isfinite(m):
                cand.update(db.keys[db.window(float(m), TOL_PPM)].tolist())
        cand_keys = np.array(sorted(cand))
        best, best_row = 0.0, -1
        if len(cand_keys):
            for k in cand_keys[ref_index.has(cand_keys)]:
                for r in ref_index.rows(k)[:MAX_REFS]:
                    bm, bi = ref_peaks(int(r))
                    for i in idxs:
                        am, ai = q_peaks[i]
                        c = cosine(am, ai, bm, bi, tol_da=0.01)
                        if c > best:
                            best, best_row = c, int(r)
        recs.append({
            "molecule_id": mol, "best_cosine": best,
            "lib": libs[best_row] if best_row >= 0 else None,
            "instrument": instr[best_row] if best_row >= 0 else None,
        })
        if (mi + 1) % 100 == 0:
            print(f"  {mi+1}/{len(groups)} ({time.time()-t0:.0f}s)", flush=True)

    d = pd.DataFrame(recs)
    d.to_csv("artifacts/match_provenance.csv", index=False)

    print("\n=== Nguồn thư viện của phổ khớp nhất ===")
    print(d.lib.value_counts(dropna=False).to_string())
    print("\n=== Chỉ tính các ca khớp mạnh (cosine >= 0.90) ===")
    m = d[d.best_cosine >= 0.9]
    print(f"n = {len(m)}")
    print(m.lib.value_counts(dropna=False).to_string())
    print("\n=== Máy đo của phổ khớp nhất (cosine >= 0.90) ===")
    print(m.instrument.value_counts(dropna=False).head(8).to_string())
    print(f"\n-> artifacts/match_provenance.csv  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
