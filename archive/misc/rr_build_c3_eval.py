"""Bộ đánh giá CLASS 3: đáp án là cấu trúc KHÔNG có trong train, chỉ có trong Enveda-180.

Vì sao làm được: 198/200 cấu trúc Enveda mới có công thức trùng với pool ⇒ bể đồng phân
cùng công thức tồn tại, nhưng đáp án đúng KHÔNG nằm trong đó. Đây đúng là tình huống
Class 3: khối lượng không phân biệt được, chỉ mẫu mảnh phổ mới phân biệt được.

Hai loại ca:
  (A) truy vấn = phổ Enveda của chính cấu trúc mới (Q-TOF), ứng viên = đồng phân trong pool
      + chính cấu trúc đó. Đo "reranker có tìm ra cấu trúc ngoài bể không".
  (B) truy vấn = phổ train của một phân tử cùng công thức, ứng viên = đồng phân pool.
Đầu ra: /tmp/rr_c3.pkl, cùng định dạng rr_eval để dùng lại rr_features/rr_train.
"""
from __future__ import annotations

import argparse
import collections
import pickle

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ev", default="artifacts/datasets/enveda180/filtered.parquet")
    ap.add_argument("--structs", default="artifacts/datasets/id_folds/structures.parquet")
    ap.add_argument("--pool", default="artifacts/poolprobe/pool_meta.parquet")
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--max-cands", type=int, default=48)
    ap.add_argument("--out", default="/tmp/rr_c3.pkl")
    a = ap.parse_args()

    st = pd.read_parquet(a.structs, columns=["inchikey14", "formula", "n_spectra"])
    st = st.drop_duplicates("inchikey14")
    tr_keys = set(st.inchikey14.astype(str))
    by_formula = collections.defaultdict(list)
    for k, f, n in zip(st.inchikey14.astype(str), st.formula.astype(str), st.n_spectra):
        if f and f != "nan":
            by_formula[f].append((k, int(n)))

    pool = pd.read_parquet(a.pool, columns=["key", "smiles"])
    pool_smi = dict(zip(pool.key.astype(str), pool.smiles.astype(str)))

    # cấu trúc Enveda KHÔNG có trong train, kèm công thức và phổ
    ev = pd.read_parquet(a.ev, columns=["inchikey", "smiles", "formula", "pepmass", "adduct",
                                        "ionmode", "mzs", "intensities"])
    ev["k14"] = ev.inchikey.astype(str).str[:14]
    ev = ev[~ev.k14.isin(tr_keys)]
    ev = ev.dropna(subset=["formula", "smiles"])
    print(f"[c3] pho Enveda cua cau truc MOI: {len(ev):,} / {ev.k14.nunique():,} cau truc", flush=True)

    # chọn truy vấn: (A) phổ Enveda của cấu trúc mới; (B) phổ train cùng công thức
    cases = []
    seen = set()
    for k, g in ev.groupby("k14", sort=False):
        if len(cases) >= a.n:
            break
        formula = str(g.formula.iloc[0])
        sibs = [x for x in by_formula.get(formula, []) if x[0] != k]
        if len(sibs) < 6:
            continue
        cands = [(pool_smi.get(x[0]) or "") for x in sorted(sibs, key=lambda t: -t[1])[:a.max_cands]]
        cands = [(s, kk) for (s, kk) in zip(cands, [x[0] for x in sorted(sibs, key=lambda t: -t[1])[:a.max_cands]]) if s]
        if not cands:
            continue
        row = g.iloc[0]
        spectra = []
        for r in g.head(6).itertuples():
            try:
                _pm = float(str(r.pepmass))
            except (TypeError, ValueError):
                _pm = 0.0
            if not np.isfinite(_pm) or _pm <= 0:
                continue
            spectra.append(dict(mz=np.asarray(r.mzs, np.float64),
                                it=np.asarray(r.intensities, np.float64),
                                prec=_pm,
                                adduct=str(r.adduct) if pd.notna(r.adduct) else "[M+H]+",
                                mode=1 if str(r.ionmode).lower().startswith(("esi pos", "positive", "pos")) else -1))
        if len(spectra) < 1:
            continue
        truth_smi = str(row.smiles)
        cases.append(dict(key=k, formula=formula, spectra=spectra,
                          cands=[(truth_smi, k, 0)] + [(s, kk, int(n)) for s, kk in
                                                       zip([c[0] for c in cands], [c[1] for c in cands])]))
        seen.add(k)
    print(f"[c3] {len(cases)} ca (truy van = pho Enveda cua cau truc ngoai be)", flush=True)
    pickle.dump(cases, open(a.out, "wb"))
    nc = np.array([len(c["cands"]) for c in cases]) if cases else np.array([0])
    print(f"[c3] ung vien/ca: min {nc.min()} median {int(np.median(nc))} max {nc.max()}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
