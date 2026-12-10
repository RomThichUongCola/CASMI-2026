#!/usr/bin/env python3
"""Evaluate GLACIER ZS vs GLACIER-ft (Fold 0) on all 400 clean-val molecules across ALL 6 positive adducts."""
import json
import sys
import time
import types
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi as Inchi

RDLogger.DisableLog("rdApp.*")
PKG = "/workspace/gl_pkg"
sys.path.insert(0, "/workspace/fiora_train")
import torch
from finetune_glacier_infonce import init_glacier_env

gl = init_glacier_env(PKG)
gl.COV = ("[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+")
ADDUCT_ALIAS = {"[M-2H2O+H]+": "[M-H4O2+H]+"}


def setup_gl_env():
    pass


def eval_scores(scores_dict, cands, truth, cls_map, test_df):
    add_by_mid = {str(m): set(g["adduct"].astype(str)) for m, g in test_df.groupby("molecule_id")}
    stats = {c: {"n": 0, "top1": 0, "mrr": 0.0} for c in ("C1", "C2", "C3")}
    nh4 = {"n": 0, "top1": 0, "mrr": 0.0}
    for mid, cl in cls_map.items():
        d = scores_dict.get(mid) or {}
        sc = {s: v for s, v in d.items() if v is not None}
        if not sc:
            continue
        ranked = sorted(sc.keys(), key=lambda s: -sc[s])
        tr = truth.get(mid)
        tr_rk = None
        for rk, smi in enumerate(ranked, 1):
            mol = Chem.MolFromSmiles(smi)
            if mol is not None and Inchi.MolToInchiKey(mol)[:14] == tr:
                tr_rk = rk
                break
        stats[cl]["n"] += 1
        if tr_rk == 1:
            stats[cl]["top1"] += 1
        if tr_rk is not None:
            stats[cl]["mrr"] += 1.0 / tr_rk
        if "[M+NH4]+" in add_by_mid.get(mid, set()):
            nh4["n"] += 1
            if tr_rk == 1:
                nh4["top1"] += 1
            if tr_rk is not None:
                nh4["mrr"] += 1.0 / tr_rk
    parts = []
    for c in ("C1", "C2", "C3"):
        d = stats[c]
        n = max(1, d["n"])
        parts.append(f"{c}={d['top1']}/{d['n']}({d['mrr']/n:.3f})")
    nn = max(1, nh4["n"])
    parts.append(f"NH4={nh4['top1']}/{nh4['n']}({nh4['mrr']/nn:.3f})")
    return " | ".join(parts)


def main():
    t0 = time.time()
    setup_gl_env()
    test = pd.read_parquet("/workspace/fiora_train/val_test.parquet")
    cands = json.load(open("/workspace/fiora_train/cands_h17.json"))
    truth = json.load(open("/workspace/fiora_train/truth_h17.json"))
    cls_map = json.load(open("/workspace/fiora_train/cls_h17.json"))

    plans = {}
    all_jobs = set()
    canon_map = {}
    for mid, g in test.groupby("molecule_id", sort=False):
        mid = str(mid)
        cs = cands.get(mid, [])[:25]
        c_ok = []
        for s in cs:
            if s not in canon_map:
                ok, _ = gl.smiles_ok(s)
                canon_map[s] = s if ok else None
            if canon_map[s]:
                c_ok.append(s)
        spectra = []
        for r in g.itertuples():
            ad = ADDUCT_ALIAS.get(str(r.adduct), str(r.adduct))
            if ad not in gl.COV:
                continue
            spectra.append({
                "mz": np.asarray(r.ms2_mzs, float).tolist(),
                "it": np.asarray(r.ms2_normalized_intensities, float).tolist(),
                "prec": float(r.precursor_mz),
                "adduct": ad,
                "mode": +1,
                "instrument": str(getattr(r, "instrument_type", "QTOF")),
                "ce_ev": np.atleast_1d(np.asarray(r.collision_energy_ev, float)).tolist(),
                "ce_orig": str(getattr(r, "collision_energy_orig", "")),
                "ce_units": str(getattr(r, "collision_energy_units", "eV")),
            })
        plan = gl.molecule_plan({"spectra": spectra})
        if plan and c_ok:
            plans[mid] = (plan, cs, c_ok)
            all_jobs |= gl.molecule_jobs(plan, c_ok)

    print(f"Prepared {len(plans)} Pos-covered mols, {len(all_jobs)} unique jobs in {time.time()-t0:.1f}s", flush=True)

    # 1. GLACIER ZS (optional)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/workspace/fiora_train/out/glacier_h20_f0_inten_fp32.pt")
    ap.add_argument("--out", default="/workspace/fiora_train/out/eval_glacier_ft_soup5.json")
    ap.add_argument("--skip-zs", action="store_true")
    args = ap.parse_args()

    out_zs = {}
    if not args.skip_zs:
        m_zs = gl.load_model(PKG, "cuda", print)
        pred_zs = gl.Predictor(m_zs, "cuda", 32, print)
        pred_zs.predict(sorted(all_jobs), time.time() + 1800)
        cache_zs = pred_zs.cache
        for mid, (plan, cs, _) in plans.items():
            sc_c = gl.score_molecule(plan, [canon_map[s] for s in cs if canon_map[s]], cache_zs)
            out_zs[mid] = {s: sc_c.get(canon_map[s]) for s in cs}
        print(f"GLACIER ZS ({time.time()-t0:.1f}s): {eval_scores(out_zs, cands, truth, cls_map, test)}", flush=True)
        del m_zs, pred_zs, cache_zs
        torch.cuda.empty_cache()

    # 2. GLACIER-ft
    m_ft = gl.load_model(PKG, "cuda", print)
    ft_sd = torch.load(args.ckpt, map_location="cuda", weights_only=True)
    m_ft.load_state_dict(ft_sd, strict=False)
    m_ft.eval()
    pred_ft = gl.Predictor(m_ft, "cuda", 32, print)
    pred_ft.predict(sorted(all_jobs), time.time() + 1800)
    cache_ft = pred_ft.cache
    out_ft = {}
    for mid, (plan, cs, _) in plans.items():
        sc_c = gl.score_molecule(plan, [canon_map[s] for s in cs if canon_map[s]], cache_ft)
        out_ft[mid] = {s: sc_c.get(canon_map[s]) for s in cs}
    print(f"GLACIER-ft ({args.ckpt}, {time.time()-t0:.1f}s): {eval_scores(out_ft, cands, truth, cls_map, test)}", flush=True)

    json.dump({"zs": out_zs, "ft": out_ft}, open(args.out, "w"))
    print(f"Saved {args.out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
