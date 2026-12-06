"""Benchmark Phase H7 PubChem 100M Consensus-Formula Exact-Mass (±0.5ppm) Wide Recall
+ SpecCrossRanker-(v7+v8) Filtering -> Top-8 -> GLACIER + ICEBERG Forward MS2 Scoring
on ALL 203 unlocked molecules of the clean 50/25/25 benchmark!
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, "/workspace/c2c3_dev/runtime")
from casmi.specgraphnet_v3 import expand_mol_feat_v3_torch
from casmi.specmolgnn import expand_atom_feat_v1_torch
from phase_h2_overlay import _encode_query_spectra, _ik14, _load_model
from phase_h3_overlay import _feat_worker

VAL_DIR = Path("/kaggle/input/casmi26-offline-pipeline-val")
CACHE_DIR = Path("/workspace/stage_cache_502525_clean")


def _tanimoto_filter_worker(args):
    mid, seed_smis, ex_iks, smi_bytes_list, ik_list, top_k = args
    seed_fps = []
    for s in seed_smis:
        m = Chem.MolFromSmiles(s)
        if m:
            seed_fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024))
    if not seed_fps:
        return mid, []
    scored = []
    seen = set(ex_iks)
    for b_smi, cik in zip(smi_bytes_list, ik_list):
        if not cik or cik in seen:
            continue
        s = b_smi.decode("ascii", "ignore")
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
        sim = float(np.mean(DataStructs.BulkTanimotoSimilarity(fp, seed_fps)))
        seen.add(cik)
        scored.append((sim, cik, s))
    scored.sort(key=lambda x: -x[0])
    return mid, scored[:top_k]


def main() -> None:
    t0 = time.time()
    union_df = pd.read_parquet("/workspace/c2c3_dev/clean502525_union_features.parquet")
    gt = pd.read_parquet(VAL_DIR / "ground_truth.parquet")
    test_df = pd.read_parquet(VAL_DIR / "test.parquet")
    sub = pd.read_csv(CACHE_DIR / "submission.csv").set_index("molecule_id")

    gt_map = dict(zip(gt["molecule_id"], gt["inchikey14"]))
    cls_map = dict(zip(gt["molecule_id"], gt["class_label"]))
    subc_map = dict(zip(gt["molecule_id"], gt["subclass"]))

    lock85 = (union_df["mol_lib_max"] >= 0.85) | (union_df["extlib_promo"] == 1)
    active_mids = union_df.loc[~lock85, "molecule_id"].unique().tolist()
    existing_by_mid = union_df.groupby("molecule_id")["ik14"].apply(set).to_dict()

    # Load PubChem 100M arrays (fast mmap / RAM!)
    pc_mass = np.load("/kaggle/input/casmi26-attributed-v4g-reproduction-assets/pubchem_tier__pc_mass.npy")
    pc_off = np.load("/kaggle/input/casmi26-attributed-v4g-reproduction-assets/pubchem_tier__pc_off.npy")
    pc_smi = np.load("/kaggle/input/casmi26-attributed-v4g-reproduction-assets/pubchem_tier__pc_smiles.npy", mmap_mode="r")
    pc_ik = np.load("/kaggle/input/casmi26-pubchem-popularity-prior/pc_ik14.npy", mmap_mode="r")

    # 1. Extract ±0.5ppm consensus-formula PubChem 100M windows & filter to Top-150 by Tanimoto-to-Top5 on 14 CPUs!
    tasks = []
    for mid in active_mids:
        smis = [s.strip() for s in str(sub.loc[mid, "smiles"]).split(";") if s.strip()][:5]
        ms = [rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(s)) for s in smis if Chem.MolFromSmiles(s)]
        if not ms:
            continue
        cm = Counter([round(x, 4) for x in ms]).most_common(1)[0][0]
        tol = max(0.0005, cm * 0.5e-6)
        lo = int(np.searchsorted(pc_mass, cm - tol, side="left"))
        hi = min(lo + 12000, int(np.searchsorted(pc_mass, cm + tol, side="right")))
        if hi <= lo:
            continue
        offs = pc_off[lo : hi + 1]
        smis_b = [bytes(pc_smi[offs[i] : offs[i + 1]]) for i in range(hi - lo)]
        iks_s = [x.decode("ascii", "ignore") for x in pc_ik[lo:hi]]
        tasks.append((str(mid), smis, existing_by_mid.get(str(mid), set()), smis_b, iks_s, 150))

    print(f"[H7-PC] Built {len(tasks)} PubChem 100M exact-mass windows in {time.time()-t0:.1f}s; filtering Top-150 on 14 CPUs...", flush=True)
    pc_rows = []
    with ProcessPoolExecutor(max_workers=14) as ex:
        for mid, items in ex.map(_tanimoto_filter_worker, tasks):
            gik = str(gt_map[mid])[:14]
            for sim, cik, s in items:
                pc_rows.append({
                    "molecule_id": mid,
                    "smiles": s,
                    "ik14": cik,
                    "tan_top5": sim,
                    "class_label": cls_map[mid],
                    "subclass": subc_map[mid],
                    "is_gt": int(cik == gik),
                })
    pc_df = pd.DataFrame(pc_rows)
    print(f"[H7-PC] Filtered to {len(pc_df)} NEW PubChem 100M candidates in {time.time()-t0:.1f}s | NEW GT hits: {pc_df['is_gt'].sum()} (by class: {pc_df.groupby('class_label')['is_gt'].sum().to_dict()})", flush=True)

    # 2. Score all NEW PubChem 100M candidates with SpecCrossRanker-v7 & v8 on RTX 3060!
    uniq_smis = pc_df["smiles"].unique().tolist()
    smi_to_idx, mol_feats = {}, []
    with ProcessPoolExecutor(max_workers=14) as ex:
        for s, val in ex.map(_feat_worker, uniq_smis, chunksize=128):
            if val is not None:
                smi_to_idx[s] = len(mol_feats)
                mol_feats.append(val)
    print(f"[H7-PC] Featurized {len(mol_feats)}/{len(uniq_smis)} PubChem SMILES in {time.time()-t0:.1f}s", flush=True)

    spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test_df.groupby("molecule_id", sort=False)}
    dev = torch.device("cuda")
    amp_dtype = torch.bfloat16

    @torch.inference_mode()
    def _encode_mols(net, bs=512):
        n = len(mol_feats)
        cs = torch.empty((n, 16, 128), dtype=amp_dtype, device=dev)
        zm = torch.empty((n, 512), dtype=amp_dtype, device=dev)
        for st in range(0, n, bs):
            ch = mol_feats[st : st + bs]
            r2 = torch.from_numpy(np.stack([x[0] for x in ch])).to(dev)
            r3 = torch.from_numpy(np.stack([x[1] for x in ch])).to(dev)
            ap_a = torch.from_numpy(np.stack([x[2] for x in ch])).to(dev)
            mc = torch.from_numpy(np.stack([x[3] for x in ch])).to(dev)
            at = torch.from_numpy(np.stack([x[4] for x in ch])).to(dev)
            na = torch.from_numpy(np.asarray([x[5] for x in ch], dtype=np.uint8)).to(dev)
            pt = torch.from_numpy(np.stack([x[6] for x in ch])).to(dev)
            with torch.autocast("cuda", dtype=amp_dtype):
                mf = expand_mol_feat_v3_torch(r2, r3, ap_a, mc)[0]
                af = expand_atom_feat_v1_torch(at, na.to(torch.int32))
                mo = net.encode_molecules(mf, af, na.to(torch.int32), pt)
                cs[st : st + len(ch)] = mo["c_slots"].to(amp_dtype)
                zm[st : st + len(ch)] = mo["z_mol"].to(amp_dtype)
        return cs, zm

    for tag, ck_p in [
        ("v7", "/workspace/c2c3_dev/ckpts/v7/speccrossranker_v7_timstof_realiso_ema.pt"),
        ("v8", "/workspace/c2c3_dev/ckpts/v8/speccrossranker_v8_purereal_55k_ema.pt"),
    ]:
        tm = time.time()
        net = _load_model(ck_p, dev)
        c_all, z_all = _encode_mols(net)
        p_arr = np.full(len(pc_df), np.nan, dtype=np.float32)
        c_arr = np.full(len(pc_df), np.nan, dtype=np.float32)
        for mid, grp in pc_df.groupby("molecule_id", sort=False):
            so = _encode_query_spectra(net, spec_by_mid.get(str(mid), []), dev, amp_dtype)
            if so is None:
                continue
            q_s, q_z = so["q_slots"][0], so["z_spec"][0]
            r_idxs = grp.index.to_numpy()
            m_idxs = [smi_to_idx.get(s, -1) for s in grp["smiles"].tolist()]
            vpos = [p for p, mi in enumerate(m_idxs) if mi >= 0]
            if not vpos:
                continue
            mi_t = torch.tensor([m_idxs[p] for p in vpos], dtype=torch.long, device=dev)
            with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype):
                ps = net.pair_head.score_query_candidates(q_s, c_all[mi_t], q_z, z_all[mi_t], chunk_size=256).detach().float().cpu().numpy()
                co = (q_z.float().unsqueeze(0) * z_all[mi_t].float()).sum(dim=-1).detach().cpu().numpy()
            for j, p in enumerate(vpos):
                p_arr[r_idxs[p]] = ps[j]
                c_arr[r_idxs[p]] = co[j]
        pc_df[f"scr_{tag}_pair"] = p_arr
        pc_df[f"scr_{tag}_cos"] = c_arr
        del net, c_all, z_all
        torch.cuda.empty_cache()
        print(f"[H7-PC] Scored {tag} on {len(pc_df)} PubChem cands in {time.time()-tm:.1f}s", flush=True)

    pc_df["v78_score"] = (
        0.30 * pc_df["scr_v7_cos"].fillna(0) + 0.30 * pc_df["scr_v8_cos"].fillna(0)
        + 0.20 * pc_df["scr_v7_pair"].fillna(0) + 0.20 * pc_df["scr_v8_pair"].fillna(0)
    )
    pc_df.to_parquet("/workspace/c2c3_dev/clean502525_pc100m_new.parquet", index=False)

    for k in (4, 8, 12, 20):
        tk = pc_df.sort_values("v78_score", ascending=False).groupby("molecule_id", sort=False).head(k)
        print(f"[H7-PC] v7+v8 Top-{k:<2} NEW PubChem 100M recovery: {tk['is_gt'].sum()} GT hits ({tk.groupby('class_label')['is_gt'].sum().to_dict()})")


if __name__ == "__main__":
    main()
