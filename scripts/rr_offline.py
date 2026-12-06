"""Chạy overlay reranker OFFLINE trên một submission.csv có sẵn.

Mục đích: sửa lỗi tích hợp mà không tốn 21 phút GPU mỗi vòng. Đầu vào cần:
  --sub   submission.csv (danh sách 25 ứng viên/phân tử)
  --test  test.parquet (phổ)
  --libmax  tsv/json {molecule_id: lib_max}  (nếu thiếu thì coi mọi phân tử là yếu)
  --pack  thư mục rrpack (model.txt, config.json, rr_features_runtime.py)
In audit giống hệt kernel: weak / regroups / changed / changed_top1.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="/tmp/pubv28_out/submission.csv")
    ap.add_argument("--test", default="data/raw/test.parquet")
    ap.add_argument("--libmax", default="")
    ap.add_argument("--pack", default="kaggle/rrpack")
    ap.add_argument("--lib-tau", type=float, default=0.9)
    ap.add_argument("--min-group", type=int, default=9)
    ap.add_argument("--lock-top1", action="store_true", help="khong bao gio doi hang 1")
    ap.add_argument("--out", default="/tmp/rr_offline_sub.csv")
    a = ap.parse_args()

    import lightgbm as lgb
    sys.path.insert(0, a.pack)
    import rr_features_runtime as F
    cfg = json.load(open(os.path.join(a.pack, "config.json")))
    model = lgb.Booster(model_file=os.path.join(a.pack, "model.txt"))
    feats = list(cfg["features"])

    te = pd.read_parquet(a.test)
    spec = {}
    for r in te.itertuples(index=False):
        spec.setdefault(str(r.molecule_id), []).append(dict(
            mz=np.asarray(r.ms2_mzs, np.float64),
            it=np.asarray(r.ms2_normalized_intensities, np.float64),
            prec=float(r.precursor_mz), adduct=str(r.adduct),
            mode=1 if str(r.ionization_mode).lower().startswith("pos") else -1))

    libmax = {}
    if a.libmax:
        libmax = json.load(open(a.libmax))

    sub = pd.read_csv(a.sub, dtype=str, keep_default_na=False)

    def canon(x):
        try:
            m = F.Chem.MolFromSmiles(str(x))
            return F.Chem.MolToSmiles(m) if m is not None else None
        except Exception:
            return None

    aud = dict(rows=0, weak=0, regroups=0, changed=0, changed_top1=0, fails=0, seconds=0.0,
               no_formula=0, groups_ge_min=0)
    t0 = time.time()
    for i, row in sub.iterrows():
        mid = str(row.molecule_id)
        lm = libmax.get(mid, 0.0)
        if lm >= a.lib_tau:
            continue
        aud["weak"] += 1
        sp = spec.get(mid)
        toks = [x for x in str(row.smiles).split(";") if x]
        if not sp or len(toks) < 2:
            continue
        forms = []
        for x in toks:
            m = F.Chem.MolFromSmiles(str(x))
            forms.append(F.CalcMolFormula(m) if m is not None else None)
            if m is None:
                aud["no_formula"] += 1
        groups = {}
        for j, f in enumerate(forms):
            if f is None:
                continue
            if a.lock_top1 and j == 0:
                continue          # hang 1 khong bao gio doi
            groups.setdefault(f, []).append(j)
        order = {j: j for j in range(len(toks))}
        moved = 0
        for f, idx in groups.items():
            if len(idx) < a.min_group:
                continue
            aud["groups_ge_min"] += 1
            X = []
            for j in idx:
                inf = F.frag_info(toks[j])
                if inf is None:
                    X.append(None); continue
                masses, molm, nfrag, nring, pairs = inf
                fe = F.features_for(masses, pairs, sp, ppm=cfg.get("ppm", 10.0))
                fe["f_nring"] = float(nring)
                X.append(fe)
            ok = [(j, x) for j, x in zip(idx, X) if x is not None]
            if len(ok) < 2:
                continue
            mat = pd.DataFrame([x for _, x in ok])[feats]
            sc = model.predict(mat)
            slots = sorted([j for j, _ in ok])
            ranked = [j for j, _ in sorted(zip(slots, sc.tolist()), key=lambda t: -t[1])]
            for slot, src in zip(slots, ranked):
                if slot != src:
                    moved += 1
                order[slot] = src
            aud["regroups"] += 1
        if moved == 0:
            continue
        new = [toks[order[j]] for j in range(len(toks))]
        seen, out = [], []
        for x in new:
            k = canon(x)
            if k and k in seen:
                continue
            if k:
                seen.append(k)
            out.append(x)
        if out[:1] != toks[:1]:
            aud["changed_top1"] += 1
        if out != toks:
            sub.at[i, "smiles"] = ";".join(out[:25])
            aud["changed"] += 1
            aud["rows"] += 1
    aud["seconds"] = round(time.time() - t0, 1)
    sub.to_csv(a.out, index=False)
    print(json.dumps(aud, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
