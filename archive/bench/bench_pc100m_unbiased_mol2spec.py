"""Test Unbiased PubChem 100M ±0.5ppm Wide Recall (Popularity Top-250 + Tanimoto Top-150)
scored directly by Mol2Spec-DualMode-timsTOF-600k (zero scaffold-bias trap, covers BOTH Pos & Neg!)
on all 203 unlocked molecules of Clean 50/25/25!
"""
from __future__ import annotations

import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/workspace/c2c3_dev/runtime")
from casmi.mol2spec import BIN_SCALE, FRAG_BINS, NL_BINS, Mol2SpecDualMode, map_adduct_id, map_inst_id
from casmi.specgraphnet_v3 import expand_mol_feat_v3_torch, featurize_molecule_v3

VAL_DIR = Path("/kaggle/input/casmi26-offline-pipeline-val")
CACHE_DIR = Path("/workspace/stage_cache_502525_clean")
WORK_DIR = Path("/workspace/c2c3_dev")


def _unbiased_filter_worker(args):
    mid, seed_smis, ex_iks, smi_bytes_list, ik_list, pop_list, k_pop, k_tan = args
    seed_fps = []
    for s in seed_smis:
        m = Chem.MolFromSmiles(s)
        if m:
            seed_fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024))

    # Deduplicate & exclude existing
    seen = set(ex_iks)
    cands = []
    for b_smi, cik, pop in zip(smi_bytes_list, ik_list, pop_list):
        if not cik or cik in seen:
            continue
        seen.add(cik)
        cands.append((float(pop), cik, b_smi.decode("ascii", "ignore")))

    if not cands:
        return mid, []

    # 1) Top-k_pop by PubChem popularity (ZERO scaffold bias!)
    cands.sort(key=lambda x: -x[0])
    chosen = {}
    for pop, cik, s in cands[:k_pop]:
        chosen[cik] = (pop, -1.0, s, 1)

    # 2) Top-k_tan by Tanimoto-to-Top5
    if seed_fps and k_tan > 0:
        tan_list = []
        for pop, cik, s in cands:
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
            sim = float(np.mean(DataStructs.BulkTanimotoSimilarity(fp, seed_fps)))
            tan_list.append((sim, pop, cik, s))
        tan_list.sort(key=lambda x: -x[0])
        for sim, pop, cik, s in tan_list[:k_tan]:
            if cik in chosen:
                chosen[cik] = (pop, sim, s, 3)
            else:
                chosen[cik] = (pop, sim, s, 2)

    out = [(cik, v[2], v[0], v[1], v[3]) for cik, v in chosen.items()]
    return mid, out


def _feat_v3_worker(smi: str):
    mf = featurize_molecule_v3(smi, canonicalize_tautomer=False)
    if mf is None:
        return smi, None
    return smi, (mf["fp_r2_u8"], mf["fp_r3_pack"], mf["fp_ap_pack"], mf["maccs_desc_fp16"])


def main():
    t0 = time.time()
    union_df = pd.read_parquet(WORK_DIR / "clean502525_union_features.parquet")
    gt = pd.read_parquet(VAL_DIR / "ground_truth.parquet")
    test_df = pd.read_parquet(VAL_DIR / "test.parquet")
    sub = pd.read_csv(CACHE_DIR / "submission.csv").set_index("molecule_id")

    gt_map = dict(zip(gt["molecule_id"], gt["inchikey14"]))
    cls_map = dict(zip(gt["molecule_id"], gt["class_label"]))
    neg_mids = {str(m) for m, g in test_df.groupby("molecule_id") if all(str(a).endswith("-") for a in g["adduct"].tolist())}

    lock85 = (union_df["mol_lib_max"] >= 0.85) | (union_df["extlib_promo"] == 1)
    active_mids = union_df.loc[~lock85, "molecule_id"].unique().tolist()
    existing_by_mid = union_df.groupby("molecule_id")["ik14"].apply(set).to_dict()

    pc_mass = np.load("/kaggle/input/casmi26-attributed-v4g-reproduction-assets/pubchem_tier__pc_mass.npy")
    pc_off = np.load("/kaggle/input/casmi26-attributed-v4g-reproduction-assets/pubchem_tier__pc_off.npy")
    pc_smi = np.load("/kaggle/input/casmi26-attributed-v4g-reproduction-assets/pubchem_tier__pc_smiles.npy", mmap_mode="r")
    pc_ik = np.load("/kaggle/input/casmi26-pubchem-popularity-prior/pc_ik14.npy", mmap_mode="r")
    pc_np = np.load("/kaggle/input/casmi26-pubchem-popularity-prior/pc_np.npy", mmap_mode="r")
    pc_lotus = np.load("/kaggle/input/casmi26-pubchem-popularity-prior/pc_lotus_refs.npy", mmap_mode="r")
    pc_lpmid = np.load("/kaggle/input/casmi26-pubchem-popularity-prior/pc_lpmid.npy", mmap_mode="r")
    pc_lsid = np.load("/kaggle/input/casmi26-pubchem-popularity-prior/pc_lsid.npy", mmap_mode="r")
    pc_lsyn = np.load("/kaggle/input/casmi26-pubchem-popularity-prior/pc_lsynonyms.npy", mmap_mode="r")

    tasks = []
    for mid in active_mids:
        smis = [s.strip() for s in str(sub.loc[mid, "smiles"]).split(";") if s.strip()][:5]
        ms = [rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(s)) for s in smis if Chem.MolFromSmiles(s)]
        if not ms:
            continue
        cm = Counter([round(x, 4) for x in ms]).most_common(1)[0][0]
        tol = max(0.0005, cm * 0.5e-6)
        lo = int(np.searchsorted(pc_mass, cm - tol, side="left"))
        hi = min(lo + 15000, int(np.searchsorted(pc_mass, cm + tol, side="right")))
        if hi <= lo:
            continue
        offs = pc_off[lo : hi + 1]
        smis_b = [bytes(pc_smi[offs[i] : offs[i + 1]]) for i in range(hi - lo)]
        iks_s = [x.decode("ascii", "ignore") for x in pc_ik[lo:hi]]
        pops = (
            2.0 * pc_np[lo:hi].astype(np.float32)
            + 1.5 * np.log1p(pc_lotus[lo:hi].astype(np.float32))
            + 1.0 * pc_lpmid[lo:hi].astype(np.float32)
            + 0.5 * pc_lsid[lo:hi].astype(np.float32)
            + 0.3 * pc_lsyn[lo:hi].astype(np.float32)
        ).tolist()
        tasks.append((str(mid), smis, existing_by_mid.get(str(mid), set()), smis_b, iks_s, pops, 250, 150))

    rows = []
    with ProcessPoolExecutor(max_workers=14) as ex:
        for mid, items in ex.map(_unbiased_filter_worker, tasks):
            gik = str(gt_map[mid])[:14]
            for cik, s, pop, sim, src in items:
                rows.append({
                    "molecule_id": mid, "ik14": cik, "smiles": s, "pop": pop, "tan": sim, "src": src,
                    "class_label": cls_map[mid], "is_neg": int(mid in neg_mids), "is_gt": int(cik == gik),
                })
    df = pd.DataFrame(rows)
    print(f"[Unbiased-PC100M] {len(df)} NEW cands in {time.time()-t0:.1f}s | TOTAL NEW GT HITS: {df['is_gt'].sum()} "
          f"| by class: {df.groupby('class_label')['is_gt'].sum().to_dict()} "
          f"| NEG NEW GT HITS: {df.loc[df['is_neg']==1, 'is_gt'].sum()} "
          f"| by src (1=pop,2=tan,3=both): {df.groupby('src')['is_gt'].sum().to_dict()}", flush=True)

    # Featurize & score ALL with Mol2Spec-DualMode-timsTOF-600k!
    t1 = time.time()
    uniq_smis = df["smiles"].unique().tolist()
    smi_to_idx, mfs = {}, []
    with ProcessPoolExecutor(max_workers=14) as ex:
        for s, val in ex.map(_feat_v3_worker, uniq_smis, chunksize=256):
            if val is not None:
                smi_to_idx[s] = len(mfs)
                mfs.append(val)
    print(f"[Unbiased-PC100M] Featurized {len(mfs)}/{len(uniq_smis)} SMILES in {time.time()-t1:.1f}s", flush=True)

    dev = torch.device("cuda")
    ck = torch.load(WORK_DIR / "ckpts/mol2spec_v1/mol2spec_dualmode_timstof_ema.pt", map_location="cpu", weights_only=False)
    net = Mol2SpecDualMode().to(dev)
    net.load_state_dict(ck["state_dict"])
    net.eval()

    # Pre-encode all molecules to 1024-d hidden once!
    n_m = len(mfs)
    d_model = 1024
    mol_h = torch.empty((n_m, d_model), dtype=torch.bfloat16, device=dev)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for st in range(0, n_m, 1024):
            ch = mfs[st : st + 1024]
            r2 = torch.from_numpy(np.stack([x[0] for x in ch])).to(dev)
            r3 = torch.from_numpy(np.stack([x[1] for x in ch])).to(dev)
            ap = torch.from_numpy(np.stack([x[2] for x in ch])).to(dev)
            mc = torch.from_numpy(np.stack([x[3] for x in ch])).to(dev)
            mf = expand_mol_feat_v3_torch(r2, r3, ap, mc)[0]
            mol_h[st : st + len(ch)] = net.mol_in(mf).to(torch.bfloat16)

    def _build_q(rows_q):
        out_q = []
        for r in rows_q:
            mzs = np.asarray(r.ms2_mzs, dtype=np.float32)
            its = np.asarray(r.ms2_normalized_intensities, dtype=np.float32)
            if len(mzs) == 0:
                continue
            pmz = float(r.precursor_mz)
            fv = np.zeros(FRAG_BINS, dtype=np.float32)
            nv = np.zeros(NL_BINS, dtype=np.float32)
            w = np.sqrt(np.clip(its, 0.0, None))
            fb = np.rint(mzs * BIN_SCALE).astype(np.int64)
            ok = (fb >= 0) & (fb < FRAG_BINS)
            np.add.at(fv, fb[ok], w[ok])
            nb = np.rint((pmz - mzs) * BIN_SCALE).astype(np.int64)
            okn = (nb >= 0) & (nb < NL_BINS)
            np.add.at(nv, nb[okn], w[okn])
            fn = float(np.linalg.norm(fv))
            nn_ = float(np.linalg.norm(nv))
            if fn > 1e-6:
                fv /= fn
            if nn_ > 1e-6:
                nv /= nn_
            ce_v = getattr(r, "collision_energy_ev", 20.0)
            if isinstance(ce_v, (list, np.ndarray)):
                ce_f = float(np.nanmean(ce_v)) if len(ce_v) > 0 else 20.0
            else:
                ce_f = float(ce_v) if np.isfinite(ce_v) else 20.0
            pol = 1 if str(r.adduct).strip().endswith("-") or "neg" in str(r.ionization_mode).lower() else 0
            out_q.append({
                "adduct_id": map_adduct_id(str(r.adduct)),
                "pol_id": pol,
                "inst_id": map_inst_id(str(getattr(r, "instrument_type", "timsTOF"))),
                "ce_ev": ce_f,
                "prec_mz": pmz,
                "frag": fv,
                "nl": nv,
            })
        return out_q

    # Score per molecule against query spectra!
    spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test_df.groupby("molecule_id", sort=False)}
    m2s_comb = np.full(len(df), np.nan, dtype=np.float32)
    m2s_frag = np.full(len(df), np.nan, dtype=np.float32)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for mid, grp in df.groupby("molecule_id", sort=False):
            q_specs = _build_q(spec_by_mid.get(str(mid), []))
            if not q_specs:
                continue
            r_idxs = grp.index.to_numpy()
            m_idxs = [smi_to_idx.get(s, -1) for s in grp["smiles"].tolist()]
            vpos = [p for p, mi in enumerate(m_idxs) if mi >= 0]
            if not vpos:
                continue
            mi_t = torch.tensor([m_idxs[p] for p in vpos], dtype=torch.long, device=dev)
            h_sub = mol_h[mi_t]
            f_sum = np.zeros(len(vpos), dtype=np.float32)
            c_sum = np.zeros(len(vpos), dtype=np.float32)
            B = len(vpos)
            for q in q_specs:
                cond = net.encode_condition(
                    torch.full((B,), q["adduct_id"], dtype=torch.long, device=dev),
                    torch.full((B,), q["pol_id"], dtype=torch.long, device=dev),
                    torch.full((B,), q["inst_id"], dtype=torch.long, device=dev),
                    torch.full((B,), q["ce_ev"], dtype=torch.float32, device=dev),
                    torch.full((B,), q["prec_mz"], dtype=torch.float32, device=dev),
                )
                h = h_sub
                for blk in net.blocks:
                    h = blk(h, cond)
                h = net.final_norm(h)
                pf = F.softplus(net.frag_head(h).float())
                pnl = F.softplus(net.nl_head(h).float())
                pf = pf * (net.frag_grid.unsqueeze(0) <= (q["prec_mz"] + 2.5)).to(pf.dtype)
                pnl = pnl * (net.nl_grid.unsqueeze(0) <= max(20.0, q["prec_mz"] - 10.0)).to(pnl.dtype)
                pf = F.normalize(pf, p=2, dim=-1, eps=1e-6)
                pnl = F.normalize(pnl, p=2, dim=-1, eps=1e-6)
                qf = torch.from_numpy(q["frag"]).to(dev)
                qnl = torch.from_numpy(q["nl"]).to(dev)
                sf = (pf @ qf.to(pf.dtype)).float().cpu().numpy()
                snl = (pnl @ qnl.to(pnl.dtype)).float().cpu().numpy()
                f_sum += sf
                c_sum += 0.65 * sf + 0.35 * snl
            f_sum /= len(q_specs)
            c_sum /= len(q_specs)
            for j, p in enumerate(vpos):
                m2s_frag[r_idxs[p]] = f_sum[j]
                m2s_comb[r_idxs[p]] = c_sum[j]

    df["m2s_frag"] = m2s_frag
    df["m2s_comb"] = m2s_comb
    df["m2s_pop_score"] = df["m2s_comb"].fillna(0) + 0.025 * df["pop"].clip(0, 10)
    print(f"[Unbiased-PC100M] Mol2Spec-DualMode scored ALL {len(df)} cands in {time.time()-t1:.1f}s!!", flush=True)
    for col in ("m2s_comb", "m2s_pop_score"):
        for k in (4, 8, 12, 20):
            tk = df.sort_values(col, ascending=False).groupby("molecule_id", sort=False).head(k)
            print(f"  [{col:<13}] Top-{k:<2}: {tk['is_gt'].sum():2d} GT hits ({tk.groupby('class_label')['is_gt'].sum().to_dict()}) | NEG={tk.loc[tk['is_neg']==1, 'is_gt'].sum()}", flush=True)

    df.to_parquet(WORK_DIR / "clean502525_pc100m_unbiased.parquet", index=False)


if __name__ == "__main__":
    main()
