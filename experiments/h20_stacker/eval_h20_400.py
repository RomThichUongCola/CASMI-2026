#!/usr/bin/env python3
"""Evaluate a FIORA checkpoint on ALL 400 clean-val molecules (C1, C2, C3 top-1 & MRR + corr with ZS)."""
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

import fiora_score as fs
from fiora.GNN.FioraModel import FioraModel


def main():
    ckpt = os.environ["FT_CKPT"]
    t0 = time.time()
    fs.setup(device="cuda")
    ft = FioraModel.load_from_state_dict(ckpt.replace("_state.pt", ".pt")).eval().to("cuda")
    fs._S["model"] = ft
    print("Loaded ft:", ckpt, flush=True)

    test = pd.read_parquet("/workspace/fiora_train/val_test.parquet")
    cands = json.load(open("/workspace/fiora_train/cands_h17.json"))
    truth = json.load(open("/workspace/fiora_train/truth_h17.json"))
    cls_map = json.load(open("/workspace/fiora_train/cls_h17.json"))
    zs_path = Path("/workspace/ppr/eval/fiora_scores.json")
    zs_scores = json.load(open(zs_path)) if zs_path.exists() else None

    out = fs.score_candidates(test, cands, max_cands=25, log_every=40)
    out_json = os.environ.get("OUT_JSON", "")
    if out_json:
        json.dump(out, open(out_json, "w"))

    stats = {c: {"n": 0, "top1": 0, "mrr": 0.0} for c in ("C1", "C2", "C3")}
    ft_vals, zs_vals = [], []
    for mid, cl in cls_map.items():
        d = out.get(mid) or {}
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
        if zs_scores and mid in zs_scores:
            zm = zs_scores[mid]
            for s, v in scores.items():
                if s in zm and zm[s] is not None:
                    ft_vals.append(float(v))
                    zs_vals.append(float(zm[s]))

    for cl in ("C1", "C2", "C3"):
        d = stats[cl]
        n = max(1, d["n"])
        print(f"{cl}: {d['top1']}/{d['n']} = {d['top1']/n:.3f} | MRR={d['mrr']/n:.3f}", flush=True)
    if len(ft_vals) > 10:
        print(f"corr(ft, zs)={np.corrcoef(ft_vals, zs_vals)[0,1]:.4f} ({len(ft_vals)} pairs)", flush=True)
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
