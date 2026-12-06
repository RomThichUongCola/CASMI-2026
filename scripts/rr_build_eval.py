"""Dựng bộ đánh giá offline cho reranker CÙNG CÔNG THỨC.

Ý tưởng: lỗi chủ đạo của pipeline là hạng 1<->2 giữa các ứng viên *cùng công thức*
(khối lượng không phân biệt được chúng, chỉ mẫu mảnh phổ mới phân biệt). Bộ đánh giá này
tạo đúng tình huống đó: mỗi phân tử có nhãn, danh sách ứng viên = các cấu trúc cùng công
thức lấy từ bể, gồm cả đáp án.

Đầu ra: /tmp/rr_eval.pkl gồm list các case:
  {'key': inchikey14 thật, 'formula': ..., 'spectra': [{mz,it,prec,adduct,mode,ce}],
   'cands': [(smiles, key, n_spectra), ...]}  # cands[0] KHÔNG phải đáp án (xáo)
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

COLS = ["inchikey14", "molecular_formula", "precursor_mz", "adduct", "ionization_mode",
        "instrument_type", "ms2_mzs", "ms2_normalized_intensities"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--structs", default="artifacts/datasets/id_folds/structures.parquet")
    ap.add_argument("--n-mol", type=int, default=300)
    ap.add_argument("--max-cands", type=int, default=48)
    ap.add_argument("--min-cands", type=int, default=8)
    ap.add_argument("--row-groups", type=int, default=8)
    ap.add_argument("--out", default="/tmp/rr_eval.pkl")
    a = ap.parse_args()

    st = pd.read_parquet(a.structs, columns=["inchikey14", "smiles", "formula", "mono_mass", "n_spectra"])
    st = st.dropna(subset=["smiles", "formula"]).drop_duplicates("inchikey14")
    by_formula = {f: g for f, g in st.groupby("formula", sort=False)}
    print(f"[rr] {len(st):,} cau truc, {len(by_formula):,} cong thuc", flush=True)

    pf = pq.ParquetFile(a.train)
    ng = min(a.row_groups, pf.metadata.num_row_groups)
    per = max(1, a.n_mol // ng)
    cases = []
    for rg in range(ng):
        d = pf.read_row_group(rg, columns=COLS).to_pandas()
        d = d[d.instrument_type.astype(str).str.contains("tims", case=False, na=False)]
        if not len(d):
            continue
        keys = d.inchikey14.unique()
        pick = np.linspace(0, len(keys) - 1, min(per * 3, len(keys))).round().astype(int)
        for k in keys[pick]:
            if len(cases) >= a.n_mol:
                break
            g = d[d.inchikey14 == k]
            formula = str(g.molecular_formula.iloc[0])
            grp = by_formula.get(formula)
            if grp is None or len(grp) < a.min_cands:
                continue
            row = st[st.inchikey14 == str(k)[:14]]
            if not len(row):
                continue
            cands = grp.sort_values("n_spectra", ascending=False).head(a.max_cands)
            if str(k)[:14] not in set(cands.inchikey14):
                cands = pd.concat([cands, row], ignore_index=True).drop_duplicates("inchikey14")
            spectra = []
            for r in g.head(8).itertuples():
                ce = getattr(r, "collision_energy_ev", None)
                spectra.append(dict(
                    mz=np.asarray(r.ms2_mzs, np.float64),
                    it=np.asarray(r.ms2_normalized_intensities, np.float64),
                    prec=float(r.precursor_mz), adduct=str(r.adduct),
                    mode=1 if str(r.ionization_mode).lower().startswith("pos") else -1))
            cases.append(dict(key=str(k)[:14], formula=formula, spectra=spectra,
                              cands=[(str(s), str(kk), int(nn)) for s, kk, nn in
                                     zip(cands.smiles, cands.inchikey14, cands.n_spectra)]))
        print(f"[rr] rg {rg}: {len(cases)} case", flush=True)
        if len(cases) >= a.n_mol:
            break

    pickle.dump(cases, open(a.out, "wb"))
    n_c = np.array([len(c["cands"]) for c in cases])
    print(f"[rr] {len(cases)} case | ung vien: min {n_c.min()} median {int(np.median(n_c))} max {n_c.max()}")
    print(f"[rr] so pho/case: {np.median([len(c['spectra']) for c in cases]):.0f} (median)")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
