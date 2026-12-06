"""Bộ đánh giá CLASS 2: đáp án có cấu trúc trong bể nhưng KHÔNG có phổ tham chiếu.

Khác với Class 3 (đáp án vắng mọi CSDL) và Class 1 (có phổ):
  - Đáp án nằm trong bể ứng viên (pool 710k) hoặc trong COCONUT.
  - Nhưng không có phổ train nào ⇒ không thể tra cứu phổ.
  - Chỉ còn khối lượng + công thức + mô hình phổ→fingerprint để phân biệt.

Cách dựng: lấy phân tử có phổ train, ẨN phổ của nó khỏi mọi thứ (như thể Class 2), ứng viên =
các cấu trúc cùng công thức trong bể, trong đó có chính đáp án. Bể vào đây là
`pool_meta.parquet` gồm cả 436.515 cấu trúc không có phổ train (src=2) — đúng chỗ mô hình
phải làm việc.

Đầu ra: /tmp/rr_c2.pkl cùng định dạng rr_eval để dùng lại rr_features / eval_ckpt_rrf.
"""
from __future__ import annotations

import argparse
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--pool", default="artifacts/poolprobe/pool_meta.parquet")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--max-cands", type=int, default=48)
    ap.add_argument("--rowgroups", type=int, default=6)
    ap.add_argument("--out", default="/tmp/rr_c2.pkl")
    a = ap.parse_args()

    pool = pd.read_parquet(a.pool, columns=["key", "smiles", "formula", "src", "train_sid"])
    pool = pool.dropna(subset=["smiles", "formula"]).drop_duplicates("key")
    nostruct = pool
    print(f"[c2] be: {len(pool):,} cau truc | khong co pho train: "
          f"{int((pool.src == 2).sum()):,}", flush=True)

    by_formula = defaultdict(list)
    for k, f, src in zip(nostruct.key.astype(str), nostruct.formula.astype(str), nostruct.src):
        by_formula[f].append(k)
    pool_smi = dict(zip(pool.key.astype(str), pool.smiles.astype(str)))

    COLS = ["inchikey14", "normalized_smiles", "molecular_formula", "precursor_mz", "adduct",
            "ionization_mode", "instrument_type", "ms2_mzs", "ms2_normalized_intensities"]
    pf = pq.ParquetFile(a.train)
    cases = []
    seen = set()
    for rg in range(min(a.rowgroups, pf.metadata.num_row_groups)):
        d = pf.read_row_group(rg, columns=COLS).to_pandas()
        d = d[d.instrument_type.astype(str).str.contains("tims", case=False, na=False)]
        for k, g in d.groupby("inchikey14", sort=False):
            if len(cases) >= a.n:
                break
            key = str(k)[:14]
            if key in seen:
                continue
            f = str(g.molecular_formula.iloc[0])
            sibs = [x for x in by_formula.get(f, []) if x != key]
            if len(sibs) < 8:
                continue
            cands = [(pool_smi[x], x, 0) for x in sibs[:a.max_cands]]
            ans = pool_smi.get(key) or str(g.normalized_smiles.iloc[0])
            cands = [(ans, key, 1)] + cands
            spectra = [dict(mz=np.asarray(r.ms2_mzs, np.float64),
                            it=np.asarray(r.ms2_normalized_intensities, np.float64),
                            prec=float(r.precursor_mz), adduct=str(r.adduct),
                            mode=1 if str(r.ionization_mode).lower().startswith("pos") else -1)
                       for r in g.head(6).itertuples()]
            cases.append(dict(key=key, formula=f, spectra=spectra, cands=cands))
            seen.add(key)
        print(f"[c2] rg {rg}: {len(cases)} ca", flush=True)
        if len(cases) >= a.n:
            break

    pickle.dump(cases, open(a.out, "wb"))
    nc = np.array([len(c["cands"]) for c in cases]) if cases else np.array([0])
    print(f"[c2] {len(cases)} ca | ung vien: min {nc.min()} median {int(np.median(nc))} max {nc.max()}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
