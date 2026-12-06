"""Train SpecCrossRanker-v7-timsTOF-RealIso on Vast.ai RTX 3060 (14 CPUs + 225 GB RAM).

Key upgrades over v4/v5/v6:
  1. INCLUDES real Bruker timsTOF (`enveda-180`) + Orbitrap/QTOF spectra from `train.parquet`
     (v4/v5/v6 excluded all 1.15M timsTOF spectra!).
  2. Strict zero-leak exclusion of ALL 400 clean 50/25/25 val keys + all eval keys.
  3. Real + Positional Hard Negatives (15 negatives/mol):
       - Up to 10 REAL same-formula isomers from `train.parquet` (ranked by highest Morgan Tanimoto
         similarity to the positive molecule — matching the exact C2/C3 retrieval task!)
       - Remaining filled with synthetic positional-isomer edits (`_mutate_posiso`).
  4. Joint loss: `1.0 * GroupCE(pair_logits) + 0.7 * GroupCE(cos_logits) + 0.5 * InBatchInfoNCE(z_spec, z_mol)`.
  5. Pre-flight optimized for RTX 3060: BF16 autocast, torch.compile, AdamW(fused=True),
     pre-packed RAM tensors (225 GB RAM), batched compiled score_bg_fn, foreach EMA.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, "/workspace/c2c3_dev/runtime")
from casmi.nvidia_kernels import augment_peaks_timstof_np, detect_nvidia_caps
from casmi.speccrossranker import SpecCrossRankerV1
from casmi.specgraphnet_v3 import (
    FP_AP_DIM,
    FP_R2_DIM,
    FP_R3_DIM,
    MACCS_DESC_DIM,
    MAX_PEAKS,
    META_DIM,
    expand_mol_feat_v3_torch,
    expand_peaks_v3_torch,
    featurize_molecule_v3,
    featurize_spectrum_v3,
)
from casmi.specmolgnn import MAX_ATOMS, PAIR_TRIU_LEN, expand_atom_feat_v1_torch, featurize_graph_v1

# Reuse battle-tested positional isomer mutator from train_speccrossranker_posiso
sys.path.insert(0, "/workspace/c2c3_dev")
from train_speccrossranker_posiso import ADDUCT_DELTAS, _mutate_posiso

# Global shared map for forked ProcessPool workers (zero pickling overhead on Linux!)
_FORMULA_POOL: dict[str, list[tuple[str, str]]] = {}


def _realiso_group_worker(args: tuple[str, str, str, int, int]):
    ik14, smi, form, k_neg, n_real_target = args
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    fp_pos = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)

    # 1. Pick up to n_real_target hardest REAL same-formula isomers by Morgan Tanimoto
    pool = _FORMULA_POOL.get(form, [])
    scored_real = []
    if len(pool) > 1:
        # Subsample if formula bucket is huge (>150) for fast worker throughput
        cand_list = pool if len(pool) <= 150 else pool[:150]
        for cik, csmi in cand_list:
            if cik == ik14:
                continue
            cm = Chem.MolFromSmiles(csmi)
            if cm is None:
                continue
            cfp = AllChem.GetMorganFingerprintAsBitVect(cm, 2, nBits=1024)
            sim = DataStructs.TanimotoSimilarity(fp_pos, cfp)
            scored_real.append((sim, cik, csmi))
        scored_real.sort(key=lambda x: -x[0])

    negs: list[str] = []
    seen_ik = {ik14}
    for _, cik, csmi in scored_real:
        if cik not in seen_ik:
            seen_ik.add(cik)
            negs.append(csmi)
            if len(negs) >= n_real_target:
                break

    # 2. Fill remaining negatives with synthetic positional isomers
    need_syn = k_neg - len(negs)
    if need_syn > 0:
        syn = _mutate_posiso(smi, k_neg=need_syn + 3)
        for s2 in syn:
            m2 = Chem.MolFromSmiles(s2)
            if m2 is None:
                continue
            ik2 = Chem.MolToInchiKey(m2)[:14]
            if ik2 not in seen_ik:
                seen_ik.add(ik2)
                negs.append(s2)
                if len(negs) >= k_neg:
                    break

    if len(negs) < 4:
        return None
    while len(negs) < k_neg:
        negs.append(negs[len(negs) % len(negs)])

    group_smis = [smi] + negs[:k_neg]
    r2_l, r3_l, ap_l, mc_l, at_l, na_l, pt_l = [], [], [], [], [], [], []
    for s in group_smis:
        mf = featurize_molecule_v3(s, canonicalize_tautomer=False)
        gf = featurize_graph_v1(s, canonicalize_tautomer=False)
        if mf is None or gf is None:
            return None
        r2_l.append(mf["fp_r2_u8"])
        r3_l.append(mf["fp_r3_pack"])
        ap_l.append(mf["fp_ap_pack"])
        mc_l.append(mf["maccs_desc_fp16"])
        at_l.append(gf["atom_u8"])
        na_l.append(np.uint8(gf["n_atoms"]))
        pt_l.append(gf["pair_triu_u8"])
    return (
        ik14,
        np.stack(r2_l), np.stack(r3_l), np.stack(ap_l), np.stack(mc_l),
        np.stack(at_l), np.asarray(na_l, dtype=np.uint8), np.stack(pt_l),
    )


def build_v7_dataset(
    train_parquet: str,
    exclude_keys: set[str],
    n_mols: int,
    k_neg: int,
    n_real: int,
    n_workers: int,
    seed: int = 77,
):
    global _FORMULA_POOL
    t0 = time.time()
    rng = np.random.default_rng(seed)

    # Read metadata columns fast (0.6s!) to build full same-formula isomer pool AND pick 60% timsTOF + 40% other
    meta = pd.read_parquet(
        train_parquet,
        columns=["inchikey14", "normalized_smiles", "molecular_formula", "adduct", "instrument_type"],
    )
    meta = meta[meta["adduct"].isin(ADDUCT_DELTAS.keys())].copy()
    meta["ik14"] = meta["inchikey14"].astype(str).str[:14]
    meta = meta[~meta["ik14"].isin(exclude_keys)]

    # Build full same-formula isomer pool across ALL non-excluded train.parquet molecules!
    uniq_mols = meta.drop_duplicates("ik14")
    form_pool: dict[str, list[tuple[str, str]]] = {}
    for r in uniq_mols.itertuples(index=False):
        f = str(r.molecular_formula)
        if f and f != "None":
            form_pool.setdefault(f, []).append((str(r.ik14), str(r.normalized_smiles)))
    _FORMULA_POOL = form_pool

    # Select n_mols*1.3 candidate molecules: 65% timsTOF + 35% Orbitrap/QTOF, preferring formulas with >=5 real isomers!
    uniq_mols = uniq_mols.copy()
    uniq_mols["n_iso"] = uniq_mols["molecular_formula"].map(lambda f: len(form_pool.get(str(f), [])))
    is_tof = uniq_mols["instrument_type"].astype(str).str.contains("timsTOF", case=False, na=False)
    tof_mols = uniq_mols[is_tof & (uniq_mols["n_iso"] >= 3)].sample(frac=1.0, random_state=seed)
    oth_mols = uniq_mols[(~is_tof) & (uniq_mols["n_iso"] >= 3)].sample(frac=1.0, random_state=seed + 1)
    n_tof = int(n_mols * 0.65 * 1.25)
    n_oth = int(n_mols * 0.35 * 1.25)
    pick_df = pd.concat([tof_mols.head(n_tof), oth_mols.head(n_oth)], ignore_index=True).drop_duplicates("ik14")
    target_iks = set(pick_df["ik14"].tolist())
    mol_smi = dict(zip(pick_df["ik14"], pick_df["normalized_smiles"]))
    mol_form = dict(zip(pick_df["ik14"], pick_df["molecular_formula"]))
    print(f"[v7-data] Selected {len(target_iks)} mols ({min(n_tof, len(tof_mols))} timsTOF + {min(n_oth, len(oth_mols))} other) in {time.time()-t0:.1f}s", flush=True)

    # Stream spectra for target_iks (up to 4 spectra/mol)
    pf = pq.ParquetFile(train_parquet)
    use_cols = ["inchikey14", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev"]
    mol_specs: dict[str, list[tuple]] = {}
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=use_cols).to_pandas()
        tbl["ik14"] = tbl["inchikey14"].astype(str).str[:14]
        tbl = tbl[tbl["ik14"].isin(target_iks)]
        if len(tbl) == 0:
            continue
        for r in tbl.itertuples(index=False):
            ik = r.ik14
            if len(mol_specs.get(ik, [])) >= 4:
                continue
            add = str(r.adduct)
            if add not in ADDUCT_DELTAS:
                continue
            ce = getattr(r, "collision_energy_ev", None)
            ce_v = 20.0 if ce is None or (isinstance(ce, (list, np.ndarray)) and len(ce) == 0) else float(np.nanmean(ce))
            pol = 1 if "pos" in str(r.ionization_mode).lower() or "+" in add else -1
            pmz = float(r.precursor_mz)
            nm = pmz - ADDUCT_DELTAS[add]
            f = featurize_spectrum_v3(np.asarray(r.ms2_mzs), np.asarray(r.ms2_normalized_intensities), pmz, nm, add, ce_ev=ce_v, polarity=pol)
            if f is not None:
                mol_specs.setdefault(ik, []).append((f["peaks_mz"], f["peaks_it_u16"], f["meta"], f["adduct_id"], f["peak_len"]))

    cand_iks = [ik for ik in mol_smi if ik in mol_specs]
    rng.shuffle(cand_iks)
    print(f"[v7-data] Featurized spectra for {len(cand_iks)} mols in {time.time()-t0:.1f}s; building {k_neg}-neg groups ({n_real} real + {k_neg-n_real} posiso) on {n_workers} CPUs...", flush=True)

    work = [(ik, mol_smi[ik], str(mol_form[ik]), k_neg, n_real) for ik in cand_iks]
    groups = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_realiso_group_worker, work, chunksize=64):
            if res is not None:
                groups.append(res)
                if len(groups) >= n_mols:
                    break
    print(f"[v7-data] Built {len(groups)} clean {k_neg+1}-way timsTOF+RealIso groups in {time.time()-t0:.1f}s!", flush=True)
    return groups, mol_specs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", required=True)
    ap.add_argument("--warm-ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-mols", type=int, default=32000)
    ap.add_argument("--k-neg", type=int, default=15)
    ap.add_argument("--n-real", type=int, default=10)
    ap.add_argument("--batch-groups", type=int, default=36)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--backbone-lr", type=float, default=1.2e-5)
    ap.add_argument("--head-lr", type=float, default=1.2e-4)
    ap.add_argument("--n-workers", type=int, default=14)
    ap.add_argument("--cos-weight", type=float, default=0.70)
    ap.add_argument("--glob-weight", type=float, default=0.50)
    ap.add_argument("--bench-steps", type=int, default=0)
    ap.add_argument("--save-name", default="speccrossranker_v7_timstof_realiso_ema.pt")
    args = ap.parse_args()

    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.cache_size_limit = 32
    caps = detect_nvidia_caps()
    print(f"[v7] caps={caps}", flush=True)
    dev = torch.device("cuda")

    # Strict zero-leak exclude set (clean 50/25/25 val ground_truth)
    ex_keys: set[str] = set()
    gt_p = Path("/kaggle/input/casmi26-offline-pipeline-val/ground_truth.parquet")
    if gt_p.exists():
        gt = pd.read_parquet(gt_p)
        ex_keys.update(gt["inchikey14"].astype(str).str[:14])
    print(f"[v7] Excluded {len(ex_keys)} clean-val keys (zero leak!)", flush=True)

    groups, mol_specs = build_v7_dataset(
        args.train_parquet, ex_keys, args.n_mols, args.k_neg, args.n_real, args.n_workers
    )
    n_val = min(1000, max(16, len(groups) // 20))
    val_groups = groups[:n_val]
    tr_groups = groups[n_val:]
    K = args.k_neg + 1
    Bg = args.batch_groups

    # Pre-pack into contiguous RAM tensors (we have 225 GB RAM!)
    def pack_split(glist):
        N = len(glist)
        r2 = torch.from_numpy(np.stack([g[1] for g in glist]))
        r3 = torch.from_numpy(np.stack([g[2] for g in glist]))
        ap_a = torch.from_numpy(np.stack([g[3] for g in glist]))
        mc = torch.from_numpy(np.stack([g[4] for g in glist]))
        at = torch.from_numpy(np.stack([g[5] for g in glist]))
        na = torch.from_numpy(np.stack([g[6] for g in glist]))
        pt = torch.from_numpy(np.stack([g[7] for g in glist]))
        # Pack up to 4 spectra per mol
        mz = torch.zeros((N, 4, MAX_PEAKS), dtype=torch.float32)
        it = torch.zeros((N, 4, MAX_PEAKS), dtype=torch.int32)
        mt = torch.zeros((N, 4, META_DIM), dtype=torch.float32)
        ad = torch.zeros((N, 4), dtype=torch.long)
        pl = torch.zeros((N, 4), dtype=torch.int32)
        sv = torch.zeros((N, 4), dtype=torch.bool)
        for i, g in enumerate(glist):
            sps = mol_specs[g[0]][:4]
            for j, (pmz, pit, pmt, pad, ppl) in enumerate(sps):
                mz[i, j] = torch.from_numpy(pmz)
                it[i, j] = torch.from_numpy(pit.astype(np.int32))
                mt[i, j] = torch.from_numpy(pmt)
                ad[i, j] = int(pad)
                pl[i, j] = int(ppl)
                sv[i, j] = True
        return (mz, it, mt, ad, pl, sv, r2, r3, ap_a, mc, at, na, pt)

    tr_ram = pack_split(tr_groups)
    val_ram = pack_split(val_groups)
    print(f"[v7] Pre-packed RAM tensors: train={len(tr_groups)}, val={len(val_groups)}, K={K}, Bg={Bg}", flush=True)

    def fetch_batch(ram, idx_t):
        mz, it, mt, ad, pl, sv, r2, r3, ap_a, mc, at, na, pt = ram
        b = len(idx_t)
        return (
            mz[idx_t].to(dev, non_blocking=True),
            it[idx_t].to(dev, non_blocking=True),
            mt[idx_t].to(dev, non_blocking=True),
            ad[idx_t].to(dev, non_blocking=True),
            pl[idx_t].to(dev, non_blocking=True),
            sv[idx_t].to(dev, non_blocking=True),
            r2[idx_t].reshape(b * K, -1).to(dev, non_blocking=True),
            r3[idx_t].reshape(b * K, -1).to(dev, non_blocking=True),
            ap_a[idx_t].reshape(b * K, -1).to(dev, non_blocking=True),
            mc[idx_t].reshape(b * K, -1).to(dev, non_blocking=True),
            at[idx_t].reshape(b * K, *at.shape[2:]).to(dev, non_blocking=True),
            na[idx_t].reshape(b * K).to(dev, non_blocking=True),
            pt[idx_t].reshape(b * K, *pt.shape[2:]).to(dev, non_blocking=True),
        )

    # Load warm checkpoint (v5 EMA)
    net = SpecCrossRankerV1().to(dev)
    ck = torch.load(args.warm_ckpt, map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if "state_dict" in ck else ck
    net.load_state_dict(sd, strict=True)
    print(f"[v7] Loaded warm ckpt: {args.warm_ckpt}", flush=True)

    def score_bg_pair(q_slots, c_slots, z_spec, z_mol, k_val: int):
        bg, p_dim, _ = q_slots.shape
        m_dim = c_slots.shape[1]
        h_n = net.pair_head.nhead
        h_d = net.pair_head.head_dim
        qh_b = net.pair_head.q_proj(q_slots).view(bg, p_dim, h_n, h_d).permute(0, 2, 1, 3)
        qh_all = qh_b.repeat_interleave(k_val, dim=0)
        ch_all = net.pair_head.c_proj(c_slots).view(bg * k_val, m_dim, h_n, h_d).permute(0, 2, 1, 3)
        q_rep = q_slots.repeat_interleave(k_val, dim=0)
        cos_all = (z_spec.repeat_interleave(k_val, dim=0) * z_mol).sum(dim=-1)
        pair_sc = net.pair_head._score_from_preproj(q_rep, c_slots, qh_all, ch_all, cos_all).view(bg, k_val)
        return pair_sc, cos_all.view(bg, k_val)

    has_cc = bool(shutil.which("gcc") or shutil.which("clang") or shutil.which("cc"))
    if has_cc:
        compiled_net = torch.compile(net, mode="default")
        score_bg_fn = torch.compile(score_bg_pair, mode="default")
        print("[v7] torch.compile ENABLED (C compiler found)", flush=True)
    else:
        compiled_net = net
        score_bg_fn = score_bg_pair
        print("[v7] No C compiler found -> running fast eager BF16 + fused AdamW", flush=True)

    @torch.inference_mode()
    def eval_val(model):
        model.eval()
        mrr_p, top1_p, mrr_c, top1_c = [], [], [], []
        for st in range(0, len(val_groups), Bg):
            idx_t = torch.arange(st, min(st + Bg, len(val_groups)), dtype=torch.long)
            mz, it, mt, ad, pl, sv, r2, r3, ap_a, mc, at, na, pt = fetch_batch(val_ram, idx_t)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tpk = expand_peaks_v3_torch(mz, it, mt, pl)
                so = model.encode_spectra(tpk, mt, ad, pl, sv)
                mf = expand_mol_feat_v3_torch(r2, r3, ap_a, mc)[0]
                af = expand_atom_feat_v1_torch(at, na.to(torch.int32))
                mo = model.encode_molecules(mf, af, na.to(torch.int32), pt)
                ps, cs = score_bg_pair(so["q_slots"], mo["c_slots"], so["z_spec"], mo["z_mol"], K)
            for row in ps.float().cpu().numpy():
                rk = int(np.sum(row > row[0])) + 1
                mrr_p.append(1.0 / rk); top1_p.append(float(rk == 1))
            for row in cs.float().cpu().numpy():
                rk = int(np.sum(row > row[0])) + 1
                mrr_c.append(1.0 / rk); top1_c.append(float(rk == 1))
        return {
            "pair_mrr16": round(float(np.mean(mrr_p)), 5),
            "pair_top1": round(float(np.mean(top1_p)), 4),
            "cos_mrr16": round(float(np.mean(mrr_c)), 5),
            "cos_top1": round(float(np.mean(top1_c)), 4),
        }

    base_ev = eval_val(net)
    print(f"[v7] Baseline (v5 warm) on real-isomer val: {base_ev}", flush=True)

    head_params = [p for n, p in net.named_parameters() if "pair_head" in n or "scale" in n]
    bb_params = [p for n, p in net.named_parameters() if not ("pair_head" in n or "scale" in n)]
    opt = torch.optim.AdamW(
        [{"params": bb_params, "lr": args.backbone_lr}, {"params": head_params, "lr": args.head_lr}],
        weight_decay=1e-4,
        fused=True,
    )

    if args.bench_steps > 0:
        compiled_net.train()
        for step in range(3):
            idx_t = torch.arange(step * Bg, (step + 1) * Bg, dtype=torch.long)
            mz, it, mt, ad, pl, sv, r2, r3, ap_a, mc, at, na, pt = fetch_batch(tr_ram, idx_t)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tpk = expand_peaks_v3_torch(mz, it, mt, pl)
                so = compiled_net.encode_spectra(tpk, mt, ad, pl, sv)
                mf = expand_mol_feat_v3_torch(r2, r3, ap_a, mc)[0]
                af = expand_atom_feat_v1_torch(at, na.to(torch.int32))
                mo = compiled_net.encode_molecules(mf, af, na.to(torch.int32), pt)
                ps, cs = score_bg_fn(so["q_slots"], mo["c_slots"], so["z_spec"], mo["z_mol"], K)
                g_scale = torch.clamp(net.group_logit_scale, min=0.0, max=math.log(50.0)).exp()
                l_scale = torch.clamp(net.logit_scale, min=0.0, max=math.log(100.0)).exp()
                loss = F.cross_entropy(ps.float() * g_scale, torch.zeros(Bg, dtype=torch.long, device=dev)) + args.cos_weight * F.cross_entropy(cs.float() * l_scale, torch.zeros(Bg, dtype=torch.long, device=dev))
            loss.backward(); opt.step()
        torch.cuda.synchronize()
        t_b0 = time.time()
        for step in range(args.bench_steps):
            idx_t = torch.arange((step + 3) * Bg, (step + 4) * Bg, dtype=torch.long)
            mz, it, mt, ad, pl, sv, r2, r3, ap_a, mc, at, na, pt = fetch_batch(tr_ram, idx_t)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tpk = expand_peaks_v3_torch(mz, it, mt, pl)
                so = compiled_net.encode_spectra(tpk, mt, ad, pl, sv)
                mf = expand_mol_feat_v3_torch(r2, r3, ap_a, mc)[0]
                af = expand_atom_feat_v1_torch(at, na.to(torch.int32))
                mo = compiled_net.encode_molecules(mf, af, na.to(torch.int32), pt)
                ps, cs = score_bg_fn(so["q_slots"], mo["c_slots"], so["z_spec"], mo["z_mol"], K)
                g_scale = torch.clamp(net.group_logit_scale, min=0.0, max=math.log(50.0)).exp()
                l_scale = torch.clamp(net.logit_scale, min=0.0, max=math.log(100.0)).exp()
                loss = F.cross_entropy(ps.float() * g_scale, torch.zeros(Bg, dtype=torch.long, device=dev)) + args.cos_weight * F.cross_entropy(cs.float() * l_scale, torch.zeros(Bg, dtype=torch.long, device=dev))
            loss.backward(); opt.step()
        torch.cuda.synchronize()
        dt = time.time() - t_b0
        steps_ep = len(tr_groups) // Bg
        print(f"[v7-bench] {args.bench_steps} steps in {dt:.2f}s ({args.bench_steps/dt:.2f} step/s, {args.bench_steps*Bg/dt:.1f} groups/s) | VRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB | est_{args.epochs}ep={args.epochs*steps_ep/(args.bench_steps/dt)/60:.1f}m", flush=True)
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_per_ep = len(tr_groups) // Bg
    total_steps = args.epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=1e-6)
    ema_sd = {k: v.detach().clone().float() for k, v in net.state_dict().items()}
    ema_float_keys = [k for k, v in net.state_dict().items() if v.is_floating_point()]
    ema_float_vals = [ema_sd[k] for k in ema_float_keys]
    best_score = 0.5 * base_ev["pair_mrr16"] + 0.5 * base_ev["cos_mrr16"]
    history = [{"epoch": 0, "eval": base_ev}]
    rng = np.random.default_rng(77)

    for ep in range(1, args.epochs + 1):
        compiled_net.train()
        t_ep = time.time()
        order = torch.from_numpy(rng.permutation(len(tr_groups)))
        losses, acc_p, acc_c = [], [], []
        for s_idx in range(steps_per_ep):
            idx_t = order[s_idx * Bg : (s_idx + 1) * Bg]
            mz, it, mt, ad, pl, sv, r2, r3, ap_a, mc, at, na, pt = fetch_batch(tr_ram, idx_t)
            mz, it, mt, pl = augment_peaks_timstof_np(mz, it, mt, pl, noise_prob=0.35)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tpk = expand_peaks_v3_torch(mz, it, mt, pl)
                so = compiled_net.encode_spectra(tpk, mt, ad, pl, sv)
                mf = expand_mol_feat_v3_torch(r2, r3, ap_a, mc)[0]
                af = expand_atom_feat_v1_torch(at, na.to(torch.int32))
                mo = compiled_net.encode_molecules(mf, af, na.to(torch.int32), pt)
                ps, cs = score_bg_fn(so["q_slots"], mo["c_slots"], so["z_spec"], mo["z_mol"], K)
                g_scale = torch.clamp(net.group_logit_scale, min=0.0, max=math.log(50.0)).exp()
                l_scale = torch.clamp(net.logit_scale, min=0.0, max=math.log(100.0)).exp()
                zero_lbl = torch.zeros(Bg, dtype=torch.long, device=dev)
                loss_pair = F.cross_entropy(ps.float() * g_scale, zero_lbl)
                loss_cos_g = F.cross_entropy(cs.float() * l_scale, zero_lbl)
                z_true = mo["z_mol"][0::K].float()
                z_sp = so["z_spec"].float()
                logits_g = (z_sp @ z_true.T) * l_scale
                lbl_g = torch.arange(Bg, device=dev)
                loss_glob = 0.5 * (F.cross_entropy(logits_g, lbl_g) + F.cross_entropy(logits_g.T, lbl_g))
                loss = loss_pair + args.cos_weight * loss_cos_g + args.glob_weight * loss_glob
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                cur_sd = net.state_dict()
                torch._foreach_lerp_(ema_float_vals, [cur_sd[k].detach().float() for k in ema_float_keys], 0.005)
                losses.append(float(loss.item()))
                acc_p.append(float((ps.argmax(dim=1) == 0).float().mean().item()))
                acc_c.append(float((cs.argmax(dim=1) == 0).float().mean().item()))

        orig_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
        net.load_state_dict({k: v.to(orig_sd[k].dtype) for k, v in ema_sd.items()}, strict=True)
        ev = eval_val(net)
        dt_ep = time.time() - t_ep
        comb = 0.5 * ev["pair_mrr16"] + 0.5 * ev["cos_mrr16"]
        print(f"[v7] Ep {ep}/{args.epochs} ({dt_ep:.1f}s) | loss={np.mean(losses):.4f} pair_t1={np.mean(acc_p):.4f} cos_t1={np.mean(acc_c):.4f} | val={ev}", flush=True)
        history.append({"epoch": ep, "loss": round(float(np.mean(losses)), 4), "sec": round(dt_ep, 1), "eval": ev})
        (out_dir / "progress.json").write_text(json.dumps(history, indent=2))
        if comb >= best_score:
            best_score = comb
            torch.save({"state_dict": {k: v.cpu() for k, v in net.state_dict().items()}, "epoch": ep, "eval": ev}, out_dir / args.save_name)
        net.load_state_dict(orig_sd, strict=True)
    print(f"[v7] DONE! Best comb_mrr16={best_score:.5f} saved to {out_dir / args.save_name}", flush=True)


if __name__ == "__main__":
    main()
