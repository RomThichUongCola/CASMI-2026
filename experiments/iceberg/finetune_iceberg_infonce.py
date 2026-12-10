#!/usr/bin/env python3
"""Trụ cột 2 (phần 2): ICEBERG IntenGNN Same-Formula InfoNCE Fine-Tune across ALL 6 Positive Adducts.

Freezes FragGNN (gen.pt) completely and fine-tunes IntenGNN (inten.pt) in pure FP32
with 0.5*(1 - sqrt_cos) + 0.5*InfoNCE(tau=0.05) on timsTOF train_pos.parquet.
"""
import argparse
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys
import time
import types
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

POS_ADDUCTS = ("[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+")
ADDUCT_ALIAS = {"[M-2H2O+H]+": "[M-H4O2+H]+"}


def init_iceberg_env(pkg_dir="/workspace/ice_pkg"):
    sys.path.insert(0, pkg_dir)
    import ice_runner
    ice_runner.setup_env(types.SimpleNamespace(pkg=pkg_dir, site="none", any_rdkit=True), print)
    class _LM(nn.Module):
        def save_hyperparameters(self, *a, **k):
            pass
        def freeze(self):
            for p in self.parameters():
                p.requires_grad_(False)
            self.eval()
    for m_name in ("pytorch_lightning", "pytorch_lightning.loggers", "pytorch_lightning.loggers.logger", "pytorch_lightning.utilities"):
        mod = types.ModuleType(m_name)
        mod.LightningModule = _LM
        mod.Logger = object
        mod.rank_zero_experiment = lambda fn: fn
        mod.rank_zero_only = lambda fn: fn
        sys.modules[m_name] = mod
    return ice_runner


def forward_iceberg_batch(jm, smis, ces, adducts, instruments, dev, bin_res=0.02):
    import ms_pred.common as common
    import ms_pred.nn_utils as nn_utils
    from ms_pred.iceberg.joint_model import MAX_BROKEN_BONDS

    batch_size = len(smis)
    with torch.no_grad():
        frag_preds, root_reprs = jm.gen_model_obj.predict_mol(
            root_smi=smis,
            collision_eng=ces,
            precursor_mz=[0.0] * batch_size,
            instrument=instruments if jm.embed_instrument else None,
            adduct=adducts,
            threshold=0.0,
            device=dev,
            max_nodes=100,
            canonical_root_smi=True,
        )

    num_frags = frag_preds["nfrags"]
    max_nfrags = torch.max(num_frags)
    ind_maps = torch.arange(batch_size, device=dev).repeat_interleave(num_frags)

    rep_roots, _, _ = nn_utils.slice_batched_graph(root_reprs, ind_maps)
    frag_mask = nn_utils.pack_padded_tensor(frag_preds["frags"], num_frags)
    frag_graphs = nn_utils.batched_mask_subgraph(
        rep_roots,
        nn_utils.pack_padded_tensor(frag_mask, frag_preds["natoms"].repeat_interleave(num_frags)),
        frag_mask.sum(dim=-1),
    )

    broken_bonds = frag_preds["brokens"]
    nhs = frag_preds["frag_form_vecs"][:, :, common.element_to_ind["H"]]
    max_add_hs = broken_bonds[:, :max_nfrags]
    max_remove_hs = torch.min(broken_bonds, nhs)[:, :max_nfrags]

    mass_offset = torch.tensor(
        [
            (common.ion2mass[add], -common.ELECTRON_MASS)
            if common.is_positive_adduct(add[-1])
            else (common.ion2mass[add], common.ELECTRON_MASS)
            for add in adducts
        ],
        device=dev,
    )[:, :, None] + (
        torch.arange(MAX_BROKEN_BONDS * 2 + 1, device=dev)[None, None, :] - MAX_BROKEN_BONDS
    ) * common.CHEM_MASSES[common.element_to_ind["H"]].item()
    masses = frag_preds["masses_no_adduct"][:, :max_nfrags, None, None] + mass_offset[:, None, :, :]

    to_t = lambda x: torch.tensor(x, device=dev, dtype=torch.float32) if x is not None else None
    ad_t = to_t([common.ion2onehot_pos[a] for a in adducts])
    ce_t = to_t(ces)
    pm_t = to_t([0.0] * batch_size)
    inst_t = to_t([common.instrument2onehot_pos.get(i, common.instrument2onehot_pos["QTOF"]) for i in instruments]) if jm.embed_instrument else None
    root_forms = frag_preds["root_form_vec"]
    frag_forms = frag_preds["frag_form_vecs"][:, :max_nfrags]

    inten_preds = jm.inten_model_obj.predict(
        graphs=frag_graphs,
        root_reprs=root_reprs,
        ind_maps=ind_maps,
        num_frags=num_frags,
        max_breaks=broken_bonds,
        max_add_hs=max_add_hs,
        max_remove_hs=max_remove_hs,
        masses=masses,
        root_forms=root_forms,
        frag_forms=frag_forms,
        adducts=ad_t,
        collision_engs=ce_t,
        instruments=inst_t,
        precursor_mzs=pm_t,
    )

    if not jm.inten_model_obj.include_unshifted_mz:
        masses = masses[:, :, :1, :].contiguous()

    n_bins = int(round(1500.0 / bin_res))
    vecs = []
    for inten_pred, mass, n in zip(inten_preds["spec"], masses, num_frags):
        out_mass = mass[:n].reshape(-1)
        out_inten = inten_pred.reshape(-1).float().clamp_min(0.0)
        v = torch.zeros(n_bins, device=dev, dtype=torch.float32)
        if out_mass.numel() > 0:
            bins_i = torch.round(out_mass / bin_res).long().clamp(0, n_bins - 1)
            v = v.index_add(0, bins_i, out_inten)
        vecs.append(v)
    return torch.stack(vecs, dim=0)


def batch_loss(jm, batch_queries, smi_bank, dev, tau=0.05, bin_res=0.02):
    smis, ces, adds, insts, q_slices = [], [], [], [], []
    for true_ik, decoy_iks, add_gl, inst, ce, _, _ in batch_queries:
        s0 = len(smis)
        for ik in [true_ik] + decoy_iks:
            smis.append(smi_bank[ik])
            ces.append(float(ce))
            adds.append(add_gl)
            insts.append(inst)
        q_slices.append((s0, len(smis)))

    spec = forward_iceberg_batch(jm, smis, ces, adds, insts, dev, bin_res=bin_res)
    spec_sqrt = F.normalize(spec.clamp_min(1e-8).sqrt(), dim=-1)

    losses, sims_t, hits_t = [], [], []
    for qi, (_, _, _, _, _, eb_t, es_t) in enumerate(batch_queries):
        s0, s1 = q_slices[qi]
        eb = eb_t.to(dev)
        es = es_t.to(dev)
        c_sims = (spec_sqrt[s0:s1, eb] * es.unsqueeze(0)).sum(dim=-1)
        loss_spec = 1.0 - c_sims[0]
        loss_nce = F.cross_entropy((c_sims / tau).unsqueeze(0), torch.zeros(1, device=dev, dtype=torch.long))
        losses.append(0.5 * loss_spec + 0.5 * loss_nce)
        sims_t.append(float(c_sims[0].item()))
        hits_t.append(1.0 if int(torch.argmax(c_sims).item()) == 0 else 0.0)
    return torch.stack(losses).mean(), float(np.mean(sims_t)), float(np.mean(hits_t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n-queries", type=int, default=15000)
    ap.add_argument("--n-decoys", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=3)
    ap.add_argument("--pkg-dir", type=str, default="/workspace/ice_pkg")
    ap.add_argument("--out-path", type=str, default="/workspace/fiora_train/out/iceberg_h20_f0_inten_fp32.pt")
    args = ap.parse_args()

    t0 = time.time()
    ice_runner = init_iceberg_env(args.pkg_dir)
    import ms_pred.common as common

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    jm = ice_runner.load_model(args.pkg_dir, dev, print)
    jm.gen_model_obj.eval()
    for p in jm.gen_model_obj.parameters():
        p.requires_grad_(False)
    for p in jm.inten_model_obj.parameters():
        p.requires_grad_(True)
    head_params = [p for p in jm.inten_model_obj.parameters() if p.requires_grad]
    print(f"ICEBERG IntenGNN trainable params: {sum(p.numel() for p in head_params):,}", flush=True)

    clean_keys = set(open("/workspace/fiora_train/clean_val_ik14.txt").read().split())
    df = pd.read_parquet("/workspace/fiora_train/train_pos.parquet")
    df = df[~df["inchikey14"].isin(clean_keys)].copy()
    df["add_gl"] = [ADDUCT_ALIAS.get(str(a), str(a)) for a in df["adduct"]]
    df = df[df["add_gl"].isin(POS_ADDUCTS)].copy()
    df["CE_norm"] = df["collision_energy_ev"].apply(lambda v: float(np.nanmean(np.atleast_1d(np.asarray(v, dtype=float)))))
    df = df[(df["CE_norm"] > 1.0) & (df["CE_norm"] <= 100.0)]
    df["fold"] = [zlib.crc32(str(k).encode("ascii")) % 5 for k in df["inchikey14"]]
    df = df[df["fold"] != args.fold].copy()

    uniq = df[["inchikey14", "normalized_smiles"]].drop_duplicates("inchikey14")
    ik_to_raw, ik_to_fm, fm_to_iks = {}, {}, defaultdict(list)
    for r in uniq.itertuples():
        smi = str(r.normalized_smiles)
        m = Chem.MolFromSmiles(smi)
        if not m or m.GetNumAtoms() == 0:
            continue
        fm = rdMolDescriptors.CalcMolFormula(m)
        if fm:
            ik_to_raw[r.inchikey14] = smi
            ik_to_fm[r.inchikey14] = fm
            fm_to_iks[fm].append(r.inchikey14)

    valid_iks = {ik for ik, fm in ik_to_fm.items() if len(fm_to_iks[fm]) >= 4}
    df = df[df["inchikey14"].isin(valid_iks)].copy()
    df_other = df[df["add_gl"] != "[M+H]+"]
    df_mh = df[df["add_gl"] == "[M+H]+"]
    if len(df_other) > args.n_queries // 2:
        df_other = df_other.sample(args.n_queries // 2, random_state=42)
    n_mh = max(0, args.n_queries - len(df_other))
    if len(df_mh) > n_mh:
        df_mh = df_mh.sample(n_mh, random_state=43)
    df_q = pd.concat([df_other, df_mh], ignore_index=True)
    print(f"ICEBERG train queries={len(df_q)} adduct_dist={df_q['add_gl'].value_counts().to_dict()}", flush=True)

    rng = np.random.default_rng(42)
    raw_queries, need_iks = [], set()
    for r in df_q.itertuples():
        mz = np.asarray(r.ms2_mzs, dtype=float)
        it = np.asarray(r.ms2_normalized_intensities, dtype=float)
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz > 0) & (mz < 1499.9)
        mz, it = mz[ok], it[ok]
        if len(mz) < 2 or float(it.sum()) <= 0:
            continue
        ik = str(r.inchikey14)
        pool = [x for x in fm_to_iks[ik_to_fm[ik]] if x != ik]
        if len(pool) < 3:
            continue
        decoys = rng.choice(pool, size=min(args.n_decoys, len(pool)), replace=False).tolist()
        inst = "Orbitrap" if ice_runner.instr_family(str(getattr(r, "instrument_type", "QTOF"))) == 1 else "QTOF"
        bins = np.clip(np.round(mz / 0.02).astype(np.int64), 0, 74999)
        ub, inv = np.unique(bins, return_inverse=True)
        vals = np.zeros(len(ub), dtype=np.float32)
        np.add.at(vals, inv, it.astype(np.float32))
        es = F.normalize(torch.from_numpy(vals).clamp_min(1e-8).sqrt(), dim=0)
        raw_queries.append((ik, decoys, str(r.add_gl), inst, float(r.CE_norm), torch.from_numpy(ub).long(), es))
        need_iks.add(ik)
        need_iks.update(decoys)

    ik_to_smi = {}
    for ik in need_iks:
        smi = ik_to_raw[ik]
        ok, _ = ice_runner.smiles_ok(smi)
        if ok:
            csmi = common.smiles_from_inchi(common.inchi_from_smiles(common.rm_stereo(smi)))
            if csmi and Chem.MolFromSmiles(csmi) is not None:
                ik_to_smi[ik] = csmi

    queries = []
    for ik, decoys, add_gl, inst, ce, ub_t, es_t in raw_queries:
        d_ok = [d for d in decoys if d in ik_to_smi]
        if ik in ik_to_smi and d_ok:
            queries.append((ik, d_ok, add_gl, inst, ce, ub_t, es_t))
    print(f"Valid ICEBERG queries={len(queries)} (unique iks={len(ik_to_smi)})", flush=True)

    jm.inten_model_obj.eval()
    with torch.no_grad():
        s0, h0 = [], []
        for i in range(4):
            _, sv, hv = batch_loss(jm, queries[i * args.batch_size : (i + 1) * args.batch_size], ik_to_smi, dev, tau=args.tau)
            s0.append(sv); h0.append(hv)
    print(f"0-step ICEBERG ZS: sqrt_cos={np.mean(s0):.4f} | top1_vs_{args.n_decoys}decoys={np.mean(h0):.4f}", flush=True)

    opt = torch.optim.Adam(head_params, lr=args.lr, weight_decay=1e-5)
    total_steps = args.epochs * max(1, len(queries) // (args.batch_size * args.grad_accum))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=args.lr * 0.1)
    ema_sd = {k: v.detach().clone() for k, v in jm.inten_model_obj.state_dict().items()}

    for ep in range(1, args.epochs + 1):
        jm.inten_model_obj.train()
        t_ep = time.time()
        perm = rng.permutation(len(queries))
        sims, hits = [], []
        opt.zero_grad(set_to_none=True)
        for step, i in enumerate(range(0, len(queries), args.batch_size)):
            b_idx = perm[i : i + args.batch_size]
            if len(b_idx) < 2:
                continue
            loss, sv, hv = batch_loss(jm, [queries[j] for j in b_idx], ik_to_smi, dev, tau=args.tau)
            (loss / args.grad_accum).backward()
            if ((step + 1) % args.grad_accum == 0) or (i + args.batch_size >= len(queries)):
                torch.nn.utils.clip_grad_norm_(head_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for k, v in jm.inten_model_obj.state_dict().items():
                        if v.dtype.is_floating_point:
                            ema_sd[k].mul_(0.999).add_(v, alpha=0.001)
                        else:
                            ema_sd[k].copy_(v)
            sims.append(sv); hits.append(hv)
            if (step + 1) % 500 == 0:
                print(f"Ep {ep} step {step+1}/{len(queries)//args.batch_size} ({time.time()-t_ep:.1f}s) cos={np.mean(sims[-200:]):.4f} top1={np.mean(hits[-200:]):.4f}", flush=True)
        print(f"Ep {ep}/{args.epochs} DONE ({time.time()-t_ep:.1f}s) cos={np.mean(sims):.4f} top1={np.mean(hits):.4f}", flush=True)

    head_fp32 = {k: v.float().cpu() for k, v in ema_sd.items()}
    out_p = Path(args.out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(head_fp32, out_p)
    print(f"Saved pure FP32 {out_p} ({out_p.stat().st_size/1e6:.1f} MB) total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
