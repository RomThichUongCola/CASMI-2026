#!/usr/bin/env python3
"""1-pass 5-fold Contrastive FIORA evaluation on all 400 clean-val molecules."""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi as Inchi

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/workspace/fiora/source")
sys.path.insert(0, "/workspace/fiora")
sys.path.insert(0, "/workspace/fiora/scorer")
sys.path.insert(0, "/workspace/fiora_site")

import torch
import fiora_score as fs
from fiora.GNN.FioraModel import FioraModel


def main():
    t0 = time.time()
    fs.setup(device="cuda")
    base_pt = "/workspace/fiora/models/fiora_OS_v1.0.0_state.pt".replace("_state.pt", ".pt")
    if not Path(base_pt).exists():
        # fallback glob
        hits = list(Path("/workspace/fiora").rglob("fiora_OS_v1.0.0_state.pt"))
        assert hits, "Cannot find fiora_OS_v1.0.0_state.pt"
        base_pt = str(hits[0]).replace("_state.pt", ".pt")

    ckpts = [f"/workspace/fiora_train/out/h20_5fold/fiora_h20_f{k}_contrastive_fp16.pt" for k in range(5)]
    for p in ckpts:
        assert Path(p).exists(), f"Missing {p}"

    models = []
    for p in ckpts:
        m = FioraModel.load_from_state_dict(base_pt).eval().to("cuda")
        m.load_state_dict(torch.load(p, map_location="cuda", weights_only=False), strict=False)
        models.append(m)
    print(f"Loaded {len(models)} contrastive fold heads in {time.time()-t0:.1f}s", flush=True)

    test = pd.read_parquet("/workspace/fiora_train/val_test.parquet")
    cands = json.load(open("/workspace/fiora_train/cands_h17.json"))
    truth = json.load(open("/workspace/fiora_train/truth_h17.json"))
    cls_map = json.load(open("/workspace/fiora_train/cls_h17.json"))
    spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test.groupby("molecule_id", sort=False)}

    out_mean = {}
    out_folds = {f"f{k}": {} for k in range(5)}
    mids = list(cands.keys())

    for gi, mid in enumerate(mids):
        cs = cands[mid][:25]
        out_mean[mid] = {}
        for k in range(5):
            out_folds[f"f{k}"][mid] = {}

        rows_g = spec_by_mid.get(mid, [])
        specs = []
        for r in rows_g:
            if r.adduct not in fs.MODES:
                continue
            ev = fs.energy_ev(r.collision_energy_ev)
            if ev is None:
                continue
            mz, it = fs._clean(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
            if len(mz):
                specs.append((r.adduct, ev, mz, it))
        conds = sorted({(a, e) for a, e, _, _ in specs})
        if not conds:
            continue

        for smi in cs:
            m_obj = fs.make_metabolite(smi, *conds[0])
            if m_obj is None:
                continue
            try:
                sims_per_model = [[] for _ in range(5)]
                for adduct, ev in conds:
                    m_obj.add_metadata(fs._meta(adduct, ev), fs._S["setup_enc"], fs._S["rt_enc"])
                    preds = []
                    with torch.no_grad():
                        for mod in models:
                            so = fs._S["sim"].simulate_and_score(
                                m_obj, mod, "compiled_probsALL", query_peaks=None
                            )["sim_peaks"]
                            pm = np.asarray(so["mz"], float)
                            pi = np.asarray(so["intensity"], float)
                            ord_i = np.argsort(pm)
                            preds.append((pm[ord_i], pi[ord_i]))
                    for adduct_s, ev_s, mz_s, it_s in specs:
                        if adduct_s == adduct and ev_s == ev:
                            for mi, (pm, pi) in enumerate(preds):
                                sims_per_model[mi].append(fs.entropy_sim(mz_s, it_s, pm, pi))
                fold_means = [float(np.mean(sims_per_model[k])) for k in range(5)]
                for k in range(5):
                    out_folds[f"f{k}"][mid][smi] = fold_means[k]
                out_mean[mid][smi] = float(np.mean(fold_means))
            except Exception:
                continue

        if (gi + 1) % 40 == 0:
            print(f"[{gi+1}/{len(mids)}] elapsed={time.time()-t0:.1f}s", flush=True)

    out_path = "/workspace/fiora_train/out/eval_h20_5fold_contr.json"
    json.dump({"mean": out_mean, "folds": out_folds}, open(out_path, "w"))

    stats = {c: {"n": 0, "top1": 0, "mrr": 0.0} for c in ("C1", "C2", "C3")}
    for mid, cl in cls_map.items():
        d = out_mean.get(mid) or {}
        scores = {s: v for s, v in d.items() if v is not None}
        if not scores:
            continue
        stats[cl]["n"] += 1
        ranked = sorted(scores.keys(), key=lambda s: -scores[s])
        tr = truth.get(mid)
        tr_rk = None
        for rk, smi in enumerate(ranked, 1):
            mol = Chem.MolFromSmiles(smi)
            if mol is not None and Inchi.MolToInchiKey(mol)[:14] == tr:
                tr_rk = rk
                break
        if tr_rk == 1:
            stats[cl]["top1"] += 1
        if tr_rk is not None:
            stats[cl]["mrr"] += 1.0 / tr_rk

    for cl in ("C1", "C2", "C3"):
        d = stats[cl]
        n = max(1, d["n"])
        print(f"{cl}: {d['top1']}/{d['n']} = {d['top1']/n:.3f} | MRR={d['mrr']/n:.3f}", flush=True)
    print(f"Saved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
