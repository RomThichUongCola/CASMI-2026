#!/usr/bin/env python3
"""Stage-2 Same-Formula InfoNCE Contrastive FIORA Head Fine-Tune (Fold 0).

Starts from fiora_h20_5fold_f0_head_fp16.pt, keeps GNN_module+embeddings 100% frozen,
and trains heads with:
  L = 0.5 * (1 - sim_true) + 0.5 * InfoNCE([sim_true, sim_decoy_1..K] / tau)
using differentiable 0.02 Da peak-bin sqrt-cosine similarity.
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
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from torch_geometric.data import Batch

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, "/workspace/fiora/source")
sys.path.insert(0, "/workspace/fiora_site")

from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
from fiora.GNN.FioraModel import FioraModel
from fiora.MOL.FragmentationTree import FragmentationTree
from fiora.MOL.Metabolite import Metabolite
from fiora.MOL.constants import DEFAULT_MODE_MAP

FROZEN_PREFIXES = ("GNN_module.", "node_embedding.", "edge_embedding.")


def build_mol_shard(shard_pkl: Path, out_pt: Path, sets_overwrite):
    """Pre-build (gd, fi_t, frag_bins_np) per unique (ik14, adduct) or (ik14, smi, ce_bucket, adduct)."""
    rows = pickle.loads(shard_pkl.read_bytes())
    ne = AtomFeatureEncoder(feature_list=["symbol", "num_hydrogen", "ring_type"])
    be = BondFeatureEncoder(feature_list=["bond_type", "ring_type"])
    ce = CovariateFeatureEncoder(
        feature_list=["collision_energy", "molecular_weight", "precursor_mode", "instrument", "element_composition"],
        sets_overwrite=sets_overwrite,
    )
    re = CovariateFeatureEncoder(
        feature_list=["molecular_weight", "precursor_mode", "instrument"],
        sets_overwrite=sets_overwrite,
    )
    ce.normalize_features["collision_energy"]["max"] = 100.0
    ce.normalize_features["molecular_weight"]["max"] = 1000.0
    re.normalize_features["molecular_weight"]["max"] = 1000.0
    n_modes = len(DEFAULT_MODE_MAP)
    stride = 2 * n_modes

    out = {}
    for key, smi, ce_val, adduct in rows:
        try:
            m = Metabolite(smi)
            m.create_molecular_structure_graph()
            m.compute_graph_attributes(ne, be)
            m.add_metadata(
                {"collision_energy": float(ce_val), "instrument": "HCD", "precursor_mode": adduct},
                ce,
                re,
            )
            ft = FragmentationTree(m.MOL)
            ft.build_fragmentation_tree(m.MOL, m.edges_as_tuples, depth=1)
            m.add_fragmentation_tree(ft)

            edge_map = m.fragmentation_tree.edge_map
            frag_idx, frag_bins = [], []
            prec = edge_map.get(None)
            if prec and adduct in prec.mz:
                frag_idx.append(-1)
                frag_bins.append(int(round(prec.mz[adduct] / 0.02)))
            for ei, edge in enumerate(m.edges_as_tuples):
                if edge[0] > edge[1]:
                    continue
                fr = edge_map.get(edge)
                if not fr:
                    continue
                if fr.get("left"):
                    for mode, midx in DEFAULT_MODE_MAP.items():
                        frag_idx.append(ei * stride + midx)
                        frag_bins.append(int(round(fr["left"].mz[mode] / 0.02)))
                if fr.get("right"):
                    for mode, midx in DEFAULT_MODE_MAP.items():
                        ridx = (midx + n_modes) % stride
                        frag_idx.append(ei * stride + ridx)
                        frag_bins.append(int(round(fr["right"].mz[mode] / 0.02)))
            if len(frag_idx) < 2:
                continue
            gd = m.as_geometric_data(with_labels=False)
            out[key] = (gd, torch.tensor(frag_idx, dtype=torch.long), np.asarray(frag_bins, dtype=np.int32))
        except Exception:
            continue
    torch.save(out, out_pt)


def prepare_df(df_path: Path, clean_keys: set, fold: int):
    df = pd.read_parquet(df_path)
    df = df[~df["inchikey14"].isin(clean_keys)]
    df = df[df["adduct"].isin(["[M+H]+", "[M-H]-"])].copy()
    df["CE_norm"] = df["collision_energy_ev"].apply(
        lambda v: float(np.nanmean(np.atleast_1d(np.asarray(v, dtype=float))))
    )
    df = df[(df["CE_norm"] > 1.0) & (df["CE_norm"] <= 100.0)]
    df["fold"] = [zlib.crc32(str(k).encode("ascii")) % 5 for k in df["inchikey14"]]
    df = df[df["fold"] != fold].copy()
    return df


def contrastive_batch_loss(model, batch_queries, mol_bank, dev, tau=0.05):
    """batch_queries: list of (true_key, decoy_keys, exp_bins_np, exp_it_np)."""
    all_gds, all_fi, all_fb_np = [], [], []
    q_slices = []
    for true_k, decoy_ks, _, _ in batch_queries:
        keys = [true_k] + decoy_ks
        start = len(all_gds)
        for k in keys:
            gd, fi_t, fb_np = mol_bank[k]
            all_gds.append(gd)
            all_fi.append(fi_t)
            all_fb_np.append(fb_np)
        q_slices.append((start, len(all_gds)))

    batch = Batch.from_data_list(all_gds).to(dev)
    out = model(batch, with_RT=False, with_CCS=False)
    sp = out["fragment_probs"]
    seg = out["segment_ptr"]

    losses, sims_true, top1_hits = [], [], []
    for qi, (true_k, decoy_ks, exp_bins, exp_it) in enumerate(batch_queries):
        s0, s1 = q_slices[qi]
        # Unified bin index for this query's spectrum + all its candidate fragments
        all_b = set(exp_bins.tolist())
        for gi in range(s0, s1):
            all_b.update(all_fb_np[gi].tolist())
        all_b = sorted(all_b)
        b2i = {b: i for i, b in enumerate(all_b)}
        nb = len(all_b)

        e_vec = torch.zeros(nb, device=dev, dtype=torch.float32)
        eb_t = torch.tensor([b2i[int(b)] for b in exp_bins], device=dev, dtype=torch.long)
        e_vec.index_add_(0, eb_t, torch.tensor(exp_it, device=dev, dtype=torch.float32))
        e_sqrt = F.normalize(e_vec.clamp_min(1e-8).sqrt(), dim=0)

        c_sims = []
        for gi in range(s0, s1):
            l, r = int(seg[gi].item()), int(seg[gi + 1].item())
            sp_g = sp[l:r]
            fi_t = all_fi[gi]
            fi = torch.where(fi_t >= 0, fi_t, torch.full_like(fi_t, sp_g.shape[0] - 1)).to(dev)
            fb = torch.tensor([b2i[int(b)] for b in all_fb_np[gi]], device=dev, dtype=torch.long)
            p_vec = torch.zeros(nb, device=dev, dtype=sp_g.dtype)
            p_vec.index_add_(0, fb, sp_g[fi])
            p_sqrt = F.normalize(p_vec.clamp_min(1e-8).sqrt(), dim=0)
            c_sims.append((p_sqrt * e_sqrt).sum())

        sim_t = torch.stack(c_sims)  # [1 + K]
        loss_spec = 1.0 - sim_t[0]
        loss_nce = F.cross_entropy((sim_t / tau).unsqueeze(0), torch.zeros(1, device=dev, dtype=torch.long))
        losses.append(0.5 * loss_spec + 0.5 * loss_nce)
        sims_true.append(float(sim_t[0].item()))
        top1_hits.append(1.0 if int(torch.argmax(sim_t).item()) == 0 else 0.0)

    return torch.stack(losses).mean(), float(np.mean(sims_true)), float(np.mean(top1_hits))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n-pos", type=int, default=50000)
    ap.add_argument("--n-neg", type=int, default=30000)
    ap.add_argument("--n-decoys", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr-head", type=float, default=2e-5)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--workers", type=int, default=44)
    ap.add_argument("--init-head", type=str, default="/workspace/fiora_train/out/h20_5fold/fiora_h20_5fold_f0_head_fp16.pt")
    ap.add_argument("--out-path", type=str, default="/workspace/fiora_train/out/h20_5fold/fiora_h20_f0_contrastive_fp16.pt")
    ap.add_argument("--shard-in", type=str, default="")
    ap.add_argument("--shard-out", type=str, default="")
    ap.add_argument("--sets-pkl", type=str, default="")
    args = ap.parse_args()

    if args.shard_in:
        sets = pickle.loads(Path(args.sets_pkl).read_bytes())
        build_mol_shard(Path(args.shard_in), Path(args.shard_out), sets)
        return

    t0 = time.time()
    base_pt = "/workspace/fiora/models/fiora_OS_v1.0.0.pt"
    model = FioraModel.load_from_state_dict(base_pt)
    sets = model.model_params.get("setup_features_categorical_set")
    model.load_state_dict(torch.load(args.init_head, map_location="cpu", weights_only=False), strict=False)

    clean_keys = set(open("/workspace/fiora_train/clean_val_ik14.txt").read().split())
    df_pos = prepare_df(Path("/workspace/fiora_train/h20_pos_balanced.parquet"), clean_keys, args.fold)
    df_neg = prepare_df(Path("/workspace/fiora_train/h20_neg_balanced.parquet"), clean_keys, args.fold)

    # Compute formula for all unique (ik14, smi) in fold != args.fold
    uniq_df = pd.concat([df_pos[["inchikey14", "normalized_smiles"]], df_neg[["inchikey14", "normalized_smiles"]]], ignore_index=True).drop_duplicates("inchikey14")
    ik_to_smi = dict(zip(uniq_df["inchikey14"], uniq_df["normalized_smiles"]))
    fm_to_iks = defaultdict(list)
    ik_to_fm = {}
    for ik, smi in ik_to_smi.items():
        m = Chem.MolFromSmiles(smi)
        if m is None: continue
        fm = rdMolDescriptors.CalcMolFormula(m)
        if fm:
            ik_to_fm[ik] = fm
            fm_to_iks[fm].append(ik)

    valid_iks = {ik for ik, fm in ik_to_fm.items() if len(fm_to_iks[fm]) >= 4}
    df_pos = df_pos[df_pos["inchikey14"].isin(valid_iks)]
    df_neg = df_neg[df_neg["inchikey14"].isin(valid_iks)]
    if len(df_pos) > args.n_pos: df_pos = df_pos.sample(args.n_pos, random_state=42)
    if len(df_neg) > args.n_neg: df_neg = df_neg.sample(args.n_neg, random_state=43)
    df_q = pd.concat([df_pos, df_neg], ignore_index=True)
    print(f"Prepared {len(df_pos)} POS + {len(df_neg)} NEG = {len(df_q)} contrastive queries (valid_iks={len(valid_iks)})", flush=True)

    # Sample decoys per query and collect unique molecule keys (ik14, adduct, ce_round10) to build
    rng = np.random.default_rng(42)
    queries_raw = []
    mol_requests = {}  # key -> (key, smi, ce_bucket, adduct)
    for r in df_q.itertuples():
        mz = np.asarray(r.ms2_mzs, dtype=float)
        it = np.asarray(r.ms2_normalized_intensities, dtype=float)
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        mz, it = mz[ok], it[ok]
        if len(mz) < 2 or float(it.sum()) <= 0:
            continue
        ik = str(r.inchikey14)
        fm = ik_to_fm[ik]
        pool = [x for x in fm_to_iks[fm] if x != ik]
        if len(pool) < 3:
            continue
        k_dec = min(args.n_decoys, len(pool))
        decoys = rng.choice(pool, size=k_dec, replace=False).tolist()
        ce_b = float(round(float(r.CE_norm) / 10.0) * 10.0)
        ce_b = min(max(ce_b, 10.0), 90.0)
        add = str(r.adduct)
        t_key = (ik, add, ce_b)
        d_keys = [(d, add, ce_b) for d in decoys]
        mol_requests[t_key] = (t_key, ik_to_smi[ik], ce_b, add)
        for d, dk in zip(decoys, d_keys):
            mol_requests[dk] = (dk, ik_to_smi[d], ce_b, add)
        exp_bins = np.asarray([int(round(float(x) / 0.02)) for x in mz], dtype=np.int32)
        queries_raw.append((t_key, d_keys, exp_bins, it.astype(np.float32)))

    req_list = list(mol_requests.values())
    print(f"Queries={len(queries_raw)} | Unique (ik14, adduct, ce_bucket) graphs to build={len(req_list)}", flush=True)

    shard_dir = Path("/dev/shm/shards_contr_tmp")
    shutil.rmtree(shard_dir, ignore_errors=True)
    shard_dir.mkdir(parents=True, exist_ok=True)
    sets_pkl = shard_dir / "sets.pkl"
    sets_pkl.write_bytes(pickle.dumps(sets))

    mol_bank = {}
    t_b = time.time()
    wave_size = 70000
    for w_start in range(0, len(req_list), wave_size):
        wave_reqs = req_list[w_start : w_start + wave_size]
        n_w = min(args.workers, len(wave_reqs))
        procs, out_pts = [], []
        for wi in range(n_w):
            sp = shard_dir / f"in_{wi}.pkl"
            op = shard_dir / f"out_{wi}.pt"
            sp.write_bytes(pickle.dumps(wave_reqs[wi::n_w]))
            out_pts.append(op)
            procs.append(subprocess.Popen([
                sys.executable, __file__,
                "--shard-in", str(sp), "--shard-out", str(op), "--sets-pkl", str(sets_pkl),
            ]))
        for p in procs:
            if p.wait() != 0:
                raise RuntimeError("Shard worker failed")
        for wi, op in enumerate(out_pts):
            mol_bank.update(torch.load(op, weights_only=False))
            op.unlink(missing_ok=True)
            (shard_dir / f"in_{wi}.pkl").unlink(missing_ok=True)
        print(f"Wave {w_start//wave_size+1}: built {len(mol_bank)}/{len(req_list)} graphs ({time.time()-t_b:.1f}s)", flush=True)
    shutil.rmtree(shard_dir, ignore_errors=True)

    queries = [(tk, [dk for dk in dks if dk in mol_bank], eb, it) for tk, dks, eb, it in queries_raw if tk in mol_bank and any(dk in mol_bank for dk in dks)]
    print(f"Valid contrastive queries={len(queries)}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev)

    # 0-step check
    model.eval()
    with torch.no_grad():
        s0_t, s0_h = [], []
        for i in range(4):
            _, st, ht = contrastive_batch_loss(model, queries[i * args.batch_size : (i + 1) * args.batch_size], mol_bank, dev, tau=args.tau)
            s0_t.append(st); s0_h.append(ht)
    print(f"0-step (from f0 head): sqrt_cos={np.mean(s0_t):.4f} | top1_vs_{args.n_decoys}decoys={np.mean(s0_h):.4f}", flush=True)

    head_params = []
    for n, p in model.named_parameters():
        if n.startswith(FROZEN_PREFIXES):
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)
            head_params.append(p)

    opt = torch.optim.Adam(head_params, lr=args.lr_head, weight_decay=1e-5)
    total_steps = args.epochs * max(1, (len(queries) // (args.batch_size * args.grad_accum)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=args.lr_head * 0.1)
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith(FROZEN_PREFIXES)}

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
            loss, sim_v, hit_v = contrastive_batch_loss(model, [queries[j] for j in b_idx], mol_bank, dev, tau=args.tau)
            (loss / args.grad_accum).backward()
            if ((step + 1) % args.grad_accum == 0) or (i + args.batch_size >= len(queries)):
                torch.nn.utils.clip_grad_norm_(head_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if k.startswith(FROZEN_PREFIXES):
                            continue
                        if v.dtype.is_floating_point:
                            ema_sd[k].mul_(0.999).add_(v, alpha=0.001)
                        else:
                            ema_sd[k].copy_(v)
            sims.append(sim_v); hits.append(hit_v)
            if (step + 1) % 500 == 0:
                print(f"Ep {ep} step {step+1}/{len(queries)//args.batch_size} ({time.time()-t_ep:.1f}s) cos={np.mean(sims[-200:]):.4f} top1={np.mean(hits[-200:]):.4f}", flush=True)
        print(f"Ep {ep}/{args.epochs} DONE ({time.time()-t_ep:.1f}s) cos={np.mean(sims):.4f} top1={np.mean(hits):.4f}", flush=True)

    head_fp16 = {k: (v.half().cpu() if v.dtype.is_floating_point else v.cpu()) for k, v in ema_sd.items()}
    out_p = Path(args.out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(head_fp16, out_p)
    print(f"Saved {out_p} ({out_p.stat().st_size/1e6:.1f} MB) total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
