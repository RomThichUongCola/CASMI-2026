#!/usr/bin/env python3
"""Trụ cột 2: GLACIER Head-Only Same-Formula InfoNCE Fine-Tune across ALL 6 Positive Adducts.

Freezes Graphormer backbone + fragment_decoder (root_module, fragment_decoder, embedders)
and trains ONLY intensity head (inten_encoder, inten_decoder, output_map) in pure FP32
with 0.5*(1 - sqrt_cos) + 0.5*InfoNCE(tau=0.05) on timsTOF train_pos.parquet.
"""
import argparse
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import pickle
import shutil
import subprocess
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


def init_glacier_env(pkg_dir="/workspace/gl_pkg"):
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
        mod.rank_zero_experiment = lambda f: f
        mod.rank_zero_only = lambda f: f
        sys.modules[m_name] = mod

    if pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)
    import gl_runner
    gl_runner.setup_env(types.SimpleNamespace(pkg=pkg_dir, site="none", wheels=None, any_rdkit=True), lambda *a, **k: None)
    return gl_runner


ADDUCT_ALIAS = {
    "[M-2H2O+H]+": "[M-H4O2+H]+",
    "[M+H-2H2O]+": "[M-H4O2+H]+",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H3N+H]+": "[M+NH4]+",
}
POS_ADDUCTS = {"[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+", "[M+Na]+", "[M+K]+"}


def build_tree_shard(shard_pkl: Path, out_pt: Path, pkg_dir: str):
    gl_runner = init_glacier_env(pkg_dir)
    from ms_pred.glacier import dataset as gl_ds
    from ms_pred.common import chem_utils as cu

    tp = gl_ds.TreeProcessor(pe_embed_k=0, root_encode="graphormer", embed_elem_group=True, multi_hop_max_dist=5)
    # Match model hyperparams (pe_embed_k, embed_elem_group, multi_hop_max_dist) passed via shard
    meta, rows = pickle.loads(shard_pkl.read_bytes())
    tp = gl_ds.TreeProcessor(
        pe_embed_k=meta["pe_embed_k"],
        root_encode="graphormer",
        embed_elem_group=meta["embed_elem_group"],
        multi_hop_max_dist=meta["multi_hop_max_dist"],
    )
    out = {}
    for key, smi_c, add_gl, instr in rows:
        try:
            tree = {"root_canonical_smiles": smi_c, "adduct": add_gl, "collision_energy": 30.0}
            feat = tp.featurize_tree(tree, include_inten_targs=False, include_frag_targs=False)
            out[key] = (feat, cu.ion2onehot_pos[add_gl], cu.instrument2onehot_pos.get(instr, cu.instrument2onehot_pos.get("Orbitrap", 0)))
        except Exception:
            continue
    torch.save(out, out_pt)


def batch_loss(model, batch_queries, feat_bank, collate_fn, dev, tau=0.05, bin_res=0.02):
    # batch_queries: list of (true_k, decoy_ks, ce, exp_bins, exp_sqrt_sparse)
    items = []
    q_slices = []
    for true_k, decoy_ks, ce, _, _ in batch_queries:
        s0 = len(items)
        for k in [true_k] + decoy_ks:
            feat, add_id, inst_id = feat_bank[k]
            it = dict(feat)
            it["collision_energy"] = float(ce)
            it["name"] = ""
            it["adduct"] = add_id
            it["precursor"] = 0.0
            it["instrument"] = inst_id
            items.append(it)
        q_slices.append((s0, len(items)))

    batch = collate_fn(items)
    for k in batch:
        v = batch[k]
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(dev, non_blocking=True)
        elif k == "graphormer_input" and v is not None:
            for gk in v:
                v[gk] = v[gk].to(dev, non_blocking=True)

    pred = model.forward(
        batch["graphormer_input"],
        batch["num_atoms"],
        batch["adducts"],
        batch["collision_engs"],
        root_form_vecs=batch["root_form_vecs"],
        masses=batch["masses"],
        adduct_mass_shifts=batch["adduct_mass_shifts"],
        atom_form_vecs=batch["atom_form_vecs"],
        adj_matrices=batch["adj_matrices"],
        atom_hs=batch["atom_hs"],
        total_hs=batch["total_hs"],
        instruments=batch["instruments"] if getattr(model, "embed_instrument", False) else None,
    )
    spec_list = model._assemble_spec_frag(pred, batch["adduct_mass_shifts"])["spec"]
    n_bins = int(round(1500.0 / bin_res))
    vecs = []
    for sp in spec_list:
        v = torch.zeros(n_bins, device=dev, dtype=torch.float32)
        if sp.numel() > 0:
            bins_i = torch.round(sp[:, 0] / bin_res).long().clamp(0, n_bins - 1)
            v = v.index_add(0, bins_i, sp[:, 1].float().clamp_min(0.0))
        vecs.append(v)
    spec = torch.stack(vecs, dim=0)
    spec_sqrt = F.normalize(spec.clamp_min(1e-8).sqrt(), dim=-1)  # [N, B_bins]

    losses, sims_t, hits_t = [], [], []
    for qi, (_, _, _, eb_t, es_t) in enumerate(batch_queries):
        s0, s1 = q_slices[qi]
        eb = eb_t.to(dev)
        es = es_t.to(dev)
        # Cosine with normalized sqrt experimental spectrum at its nonzero bins
        c_sims = (spec_sqrt[s0:s1, eb] * es.unsqueeze(0)).sum(dim=-1)  # [1+K]
        loss_spec = 1.0 - c_sims[0]
        loss_nce = F.cross_entropy((c_sims / tau).unsqueeze(0), torch.zeros(1, device=dev, dtype=torch.long))
        losses.append(0.5 * loss_spec + 0.5 * loss_nce)
        sims_t.append(float(c_sims[0].item()))
        hits_t.append(1.0 if int(torch.argmax(c_sims).item()) == 0 else 0.0)
    return torch.stack(losses).mean(), float(np.mean(sims_t)), float(np.mean(hits_t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n-queries", type=int, default=40000)
    ap.add_argument("--n-decoys", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--workers", type=int, default=44)
    ap.add_argument("--pkg-dir", type=str, default="/workspace/gl_pkg")
    ap.add_argument("--out-path", type=str, default="/workspace/fiora_train/out/glacier_h20_f0_inten_fp32.pt")
    ap.add_argument("--shard-in", type=str, default="")
    ap.add_argument("--shard-out", type=str, default="")
    args = ap.parse_args()

    if args.shard_in:
        build_tree_shard(Path(args.shard_in), Path(args.shard_out), args.pkg_dir)
        return

    t0 = time.time()
    gl_runner = init_glacier_env(args.pkg_dir)
    from ms_pred.glacier import dataset as gl_ds
    model = gl_runner.load_model(args.pkg_dir, "cpu", log=print)

    clean_keys = set(open("/workspace/fiora_train/clean_val_ik14.txt").read().split())
    df = pd.read_parquet("/workspace/fiora_train/train_pos.parquet")
    df = df[~df["inchikey14"].isin(clean_keys)].copy()
    df["add_gl"] = [ADDUCT_ALIAS.get(str(a), str(a)) for a in df["adduct"]]
    df = df[df["add_gl"].isin(POS_ADDUCTS)].copy()
    df["CE_norm"] = df["collision_energy_ev"].apply(lambda v: float(np.nanmean(np.atleast_1d(np.asarray(v, dtype=float)))))
    df = df[(df["CE_norm"] > 1.0) & (df["CE_norm"] <= 100.0)]
    df["fold"] = [zlib.crc32(str(k).encode("ascii")) % 5 for k in df["inchikey14"]]
    df = df[df["fold"] != args.fold].copy()

    # Canonicalize unique ik14 SMILES via gl_runner.canon
    uniq = df[["inchikey14", "normalized_smiles"]].drop_duplicates("inchikey14")
    ik_to_smi, ik_to_fm, fm_to_iks = {}, {}, defaultdict(list)
    for r in uniq.itertuples():
        c = gl_runner.canon(str(r.normalized_smiles))
        if not c:
            continue
        m = Chem.MolFromSmiles(c)
        if not m:
            continue
        fm = rdMolDescriptors.CalcMolFormula(m)
        if fm:
            ik_to_smi[r.inchikey14] = c
            ik_to_fm[r.inchikey14] = fm
            fm_to_iks[fm].append(r.inchikey14)

    valid_iks = {ik for ik, fm in ik_to_fm.items() if len(fm_to_iks[fm]) >= 4}
    df = df[df["inchikey14"].isin(valid_iks)].copy()
    # Balanced sampling across adducts: keep all non-[M+H]+ up to 20k + sample [M+H]+ to reach n_queries
    df_other = df[df["add_gl"] != "[M+H]+"]
    df_mh = df[df["add_gl"] == "[M+H]+"]
    if len(df_other) > args.n_queries // 2:
        df_other = df_other.sample(args.n_queries // 2, random_state=42)
    n_mh = max(0, args.n_queries - len(df_other))
    if len(df_mh) > n_mh:
        df_mh = df_mh.sample(n_mh, random_state=43)
    df_q = pd.concat([df_other, df_mh], ignore_index=True)
    print(f"GLACIER train queries={len(df_q)} adduct_dist={df_q['add_gl'].value_counts().to_dict()}", flush=True)

    rng = np.random.default_rng(42)
    queries_raw = []
    feat_reqs = {}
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
        add_gl = str(r.add_gl)
        instr = str(getattr(r, "instrument_type", "QTOF"))
        t_key = (ik, add_gl)
        d_keys = [(d, add_gl) for d in decoys]
        feat_reqs[t_key] = (t_key, ik_to_smi[ik], add_gl, instr)
        for d, dk in zip(decoys, d_keys):
            feat_reqs[dk] = (dk, ik_to_smi[d], add_gl, instr)
        # Bin onto 0.02 Da (75,000 bins)
        bins = np.round(mz / 0.02).astype(np.int64)
        bins = np.clip(bins, 0, 74999)
        ub, inv = np.unique(bins, return_inverse=True)
        vals = np.zeros(len(ub), dtype=np.float32)
        np.add.at(vals, inv, it.astype(np.float32))
        es = F.normalize(torch.from_numpy(vals).clamp_min(1e-8).sqrt(), dim=0)
        queries_raw.append((t_key, d_keys, float(r.CE_norm), torch.from_numpy(ub).long(), es))

    req_list = list(feat_reqs.values())
    print(f"Queries={len(queries_raw)} | Unique (ik14, adduct) trees to build={len(req_list)}", flush=True)

    meta = {"pe_embed_k": model.pe_embed_k, "embed_elem_group": model.embed_elem_group, "multi_hop_max_dist": model.multi_hop_max_dist}
    shard_dir = Path("/dev/shm/shards_gl_tmp")
    shutil.rmtree(shard_dir, ignore_errors=True)
    shard_dir.mkdir(parents=True, exist_ok=True)
    feat_bank = {}
    t_b = time.time()
    wave_size = 5000
    for w_start in range(0, len(req_list), wave_size):
        wave = req_list[w_start : w_start + wave_size]
        n_w = min(args.workers, len(wave))
        procs, out_pts = [], []
        for wi in range(n_w):
            sp = shard_dir / f"in_{wi}.pkl"
            op = shard_dir / f"out_{wi}.pt"
            sp.write_bytes(pickle.dumps((meta, wave[wi::n_w])))
            out_pts.append(op)
            procs.append(subprocess.Popen([sys.executable, __file__, "--shard-in", str(sp), "--shard-out", str(op), "--pkg-dir", args.pkg_dir]))
        for p in procs:
            if p.wait() != 0:
                raise RuntimeError("Tree shard worker failed")
        for wi, op in enumerate(out_pts):
            feat_bank.update(torch.load(op, weights_only=False))
            op.unlink(missing_ok=True)
            (shard_dir / f"in_{wi}.pkl").unlink(missing_ok=True)
        print(f"Wave {w_start//wave_size+1}: built {len(feat_bank)}/{len(req_list)} trees ({time.time()-t_b:.1f}s)", flush=True)
    shutil.rmtree(shard_dir, ignore_errors=True)

    queries = [(tk, [dk for dk in dks if dk in feat_bank], ce, eb, es) for tk, dks, ce, eb, es in queries_raw if tk in feat_bank and any(dk in feat_bank for dk in dks)]
    print(f"Valid GLACIER queries={len(queries)}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev)
    head_params = []
    for n, p in model.named_parameters():
        if n.startswith(("inten_encoder.", "inten_decoder.", "output_map.")):
            p.requires_grad_(True)
            head_params.append(p)
        else:
            p.requires_grad_(False)
    print(f"Trainable inten head params: {sum(p.numel() for p in head_params):,}", flush=True)

    model.eval()
    with torch.no_grad():
        s0, h0 = [], []
        for i in range(4):
            _, sv, hv = batch_loss(model, queries[i * args.batch_size : (i + 1) * args.batch_size], feat_bank, gl_ds.IntenDataset.collate_fn, dev, tau=args.tau)
            s0.append(sv); h0.append(hv)
    print(f"0-step GLACIER ZS: sqrt_cos={np.mean(s0):.4f} | top1_vs_{args.n_decoys}decoys={np.mean(h0):.4f}", flush=True)

    opt = torch.optim.Adam(head_params, lr=args.lr, weight_decay=1e-5)
    total_steps = args.epochs * max(1, len(queries) // (args.batch_size * args.grad_accum))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=args.lr * 0.1)
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith(("inten_encoder.", "inten_decoder.", "output_map."))}

    for ep in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        perm = rng.permutation(len(queries))
        sims, hits = [], []
        opt.zero_grad(set_to_none=True)
        for step, i in enumerate(range(0, len(queries), args.batch_size)):
            b_idx = perm[i : i + args.batch_size]
            if len(b_idx) < 2:
                continue
            loss, sv, hv = batch_loss(model, [queries[j] for j in b_idx], feat_bank, gl_ds.IntenDataset.collate_fn, dev, tau=args.tau)
            (loss / args.grad_accum).backward()
            if ((step + 1) % args.grad_accum == 0) or (i + args.batch_size >= len(queries)):
                torch.nn.utils.clip_grad_norm_(head_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if k in ema_sd:
                            if v.dtype.is_floating_point:
                                ema_sd[k].mul_(0.999).add_(v, alpha=0.001)
                            else:
                                ema_sd[k].copy_(v)
            sims.append(sv); hits.append(hv)
            if (step + 1) % 500 == 0:
                print(f"Ep {ep} step {step+1}/{len(queries)//args.batch_size} ({time.time()-t_ep:.1f}s) cos={np.mean(sims[-200:]):.4f} top1={np.mean(hits[-200:]):.4f}", flush=True)
        print(f"Ep {ep}/{args.epochs} DONE ({time.time()-t_ep:.1f}s) cos={np.mean(sims):.4f} top1={np.mean(hits):.4f}", flush=True)

    # Save pure FP32 intensity head!
    head_fp32 = {k: v.float().cpu() for k, v in ema_sd.items()}
    out_p = Path(args.out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(head_fp32, out_p)
    print(f"Saved pure FP32 {out_p} ({out_p.stat().st_size/1e6:.1f} MB) total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
