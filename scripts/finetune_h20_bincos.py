#!/usr/bin/env python3
"""H20 FIORA-PosNeg 50k 2-stage fine-tune with differentiable 0.02 Da peak-bin sqrt-cosine loss.

Stage 1 (Ep 1): Head-only warmup (LR=5e-5, GNN_module+embeddings frozen) -> saves ep1_head_state.pt.
Stage 2 (Ep 2..epochs): Differential LR unfreeze (GNN+emb=5e-6, heads=3e-5) + EMA 0.995 -> saves epN_diff_ema_state.pt.
Builds shards in /tmp or shard_dir and loads into RAM without writing a 6GB cache file.
"""
import argparse
import copy
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import RDLogger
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


def build_shard(shard_pkl: Path, out_pt: Path, sets_overwrite):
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

    items = []
    for smi, ce_val, adduct, mz_e, it_e in rows:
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

            exp_bins = [int(round(float(x) / 0.02)) for x in mz_e]
            all_b = sorted(set(frag_bins) | set(exp_bins))
            b2i = {b: i for i, b in enumerate(all_b)}

            gd = m.as_geometric_data(with_labels=False)
            fb_t = torch.tensor([b2i[b] for b in frag_bins], dtype=torch.long)
            fi_t = torch.tensor(frag_idx, dtype=torch.long)

            e_vec = torch.zeros(len(all_b), dtype=torch.float32)
            eb_t = torch.tensor([b2i[b] for b in exp_bins], dtype=torch.long)
            e_vec.index_add_(0, eb_t, torch.tensor(it_e, dtype=torch.float32))
            e_sqrt = F.normalize(e_vec.clamp_min(1e-8).sqrt(), dim=0)

            items.append((gd, fi_t, fb_t, e_sqrt))
        except Exception:
            continue
    torch.save(items, out_pt)


def prepare_rows(df_path: Path, clean_keys: set, n_rows: int, seed: int):
    df = pd.read_parquet(df_path)
    df = df[~df["inchikey14"].isin(clean_keys)]
    df = df[df["adduct"].isin(["[M+H]+", "[M-H]-"])].copy()
    df["CE_norm"] = df["collision_energy_ev"].apply(
        lambda v: float(np.nanmean(np.atleast_1d(np.asarray(v, dtype=float))))
    )
    df = df[(df["CE_norm"] > 1.0) & (df["CE_norm"] <= 100.0)]
    if len(df) > n_rows:
        df = df.sample(n_rows, random_state=seed)
    rows = []
    for r in df.itertuples():
        mz = np.asarray(r.ms2_mzs, dtype=float)
        it = np.asarray(r.ms2_normalized_intensities, dtype=float)
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        mz, it = mz[ok], it[ok]
        if len(mz) < 2 or float(it.sum()) <= 0:
            continue
        rows.append((str(r.normalized_smiles), float(r.CE_norm), str(r.adduct), mz, it))
    return rows


def batch_loss(model, batch_items, dev):
    gds = [it[0] for it in batch_items]
    batch = Batch.from_data_list(gds).to(dev)
    out = model(batch, with_RT=False, with_CCS=False)
    sp = out["fragment_probs"]
    seg = out["segment_ptr"]

    sims = []
    for g, (_, fi_t, fb_t, e_sqrt) in enumerate(batch_items):
        l, r = int(seg[g].item()), int(seg[g + 1].item())
        sp_g = sp[l:r]
        fi = torch.where(fi_t >= 0, fi_t, torch.full_like(fi_t, sp_g.shape[0] - 1)).to(dev)
        fb = fb_t.to(dev)
        es = e_sqrt.to(dev)
        p_vec = torch.zeros(es.shape[0], device=dev, dtype=sp_g.dtype)
        p_vec.index_add_(0, fb, sp_g[fi])
        p_sqrt = F.normalize(p_vec.clamp_min(1e-8).sqrt(), dim=0)
        sims.append((p_sqrt * es).sum())
    mean_sim = torch.stack(sims).mean()
    return 1.0 - mean_sim, float(mean_sim.item())


def save_ckpt(state_dict, out_p: Path):
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, out_p)
    params_p = out_p.with_name(out_p.name.replace("_state.pt", "_params.json"))
    if not params_p.exists():
        shutil.copy("/workspace/fiora/models/fiora_OS_v1.0.0_params.json", params_p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pos", type=int, default=25000)
    ap.add_argument("--n-neg", type=int, default=25000)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr-head", type=float, default=3e-5)
    ap.add_argument("--lr-gnn", type=float, default=5e-6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--head-only", action="store_true")
    ap.add_argument("--out-prefix", type=str, default="/workspace/fiora_train/out/fiora_h20_50k")
    ap.add_argument("--shard-in", type=str, default="")
    ap.add_argument("--shard-out", type=str, default="")
    ap.add_argument("--sets-pkl", type=str, default="")
    args = ap.parse_args()

    if args.shard_in:
        sets = pickle.loads(Path(args.sets_pkl).read_bytes())
        build_shard(Path(args.shard_in), Path(args.shard_out), sets)
        return

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    model = FioraModel.load_from_state_dict("/workspace/fiora/models/fiora_OS_v1.0.0.pt")
    sets = model.model_params.get("setup_features_categorical_set")

    clean_keys = set(open("/workspace/fiora_train/clean_val_ik14.txt").read().split())
    rows_pos = prepare_rows(Path("/workspace/fiora_train/h20_pos_balanced.parquet"), clean_keys, args.n_pos, 42)
    rows_neg = prepare_rows(Path("/workspace/fiora_train/h20_neg_balanced.parquet"), clean_keys, args.n_neg, 43)
    rows = rows_pos + rows_neg
    print(f"Prepared {len(rows_pos)} POS + {len(rows_neg)} NEG = {len(rows)} rows", flush=True)

    shard_dir = Path("/dev/shm/shards_50k_tmp")
    shutil.rmtree(shard_dir, ignore_errors=True)
    shard_dir.mkdir(parents=True, exist_ok=True)
    sets_pkl = shard_dir / "sets.pkl"
    sets_pkl.write_bytes(pickle.dumps(sets))

    n_w = min(args.workers, len(rows))
    procs, out_pts = [], []
    t_b = time.time()
    for wi in range(n_w):
        sp = shard_dir / f"in_{wi}.pkl"
        op = shard_dir / f"out_{wi}.pt"
        sp.write_bytes(pickle.dumps(rows[wi::n_w]))
        out_pts.append(op)
        procs.append(subprocess.Popen([
            sys.executable, __file__,
            "--shard-in", str(sp), "--shard-out", str(op), "--sets-pkl", str(sets_pkl),
        ]))
    for p in procs:
        if p.wait() != 0:
            raise RuntimeError("Shard worker failed")
    items = []
    for op in out_pts:
        items.extend(torch.load(op, weights_only=False))
        op.unlink(missing_ok=True)
    shutil.rmtree(shard_dir, ignore_errors=True)
    print(f"Built {len(items)}/{len(rows)} bincos items across {n_w} workers in {time.time()-t_b:.1f}s", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev)

    # 0-step cosine check
    model.eval()
    with torch.no_grad():
        s0 = [batch_loss(model, items[i * args.batch_size : (i + 1) * args.batch_size], dev)[1] for i in range(4)]
    print(f"0-step sqrt_cos (first 128): {np.mean(s0):.4f}", flush=True)
    assert np.mean(s0) >= 0.30, f"0-step cos too low: {np.mean(s0)}"

    # Stage 1: Ep 1 head-only
    gnn_params, head_params = [], []
    for n, p in model.named_parameters():
        if n.startswith(("GNN_module.", "node_embedding.", "edge_embedding.")):
            p.requires_grad_(False)
            gnn_params.append(p)
        else:
            p.requires_grad_(True)
            head_params.append(p)

    if args.head_only:
        opt = torch.optim.Adam(head_params, lr=args.lr_head, weight_decay=1e-5)
        total_steps = args.epochs * (len(items) // args.batch_size)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=args.lr_head * 0.1)
        ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        rng = np.random.default_rng(42)
        for ep in range(1, args.epochs + 1):
            model.train()
            t_ep = time.time()
            perm = rng.permutation(len(items))
            sims = []
            for i in range(0, len(items), args.batch_size):
                b_idx = perm[i : i + args.batch_size]
                if len(b_idx) < 2:
                    continue
                loss, sim_v = batch_loss(model, [items[j] for j in b_idx], dev)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head_params, 1.0)
                opt.step()
                sched.step()
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.dtype.is_floating_point:
                            ema_sd[k].mul_(0.999).add_(v, alpha=0.001)
                        else:
                            ema_sd[k].copy_(v)
                sims.append(sim_v)
            print(f"Ep {ep}/{args.epochs} [HEAD-ONLY+EMA] ({time.time()-t_ep:.1f}s) sqrt_cos={np.mean(sims):.4f}", flush=True)
            save_ckpt({k: v.cpu() for k, v in ema_sd.items()}, Path(f"{args.out_prefix}_ep{ep}_head_ema_state.pt"))
        print(f"DONE total={time.time()-t0:.1f}s", flush=True)
        return

    opt = torch.optim.Adam(head_params, lr=5e-5, weight_decay=1e-5)

    rng = np.random.default_rng(42)
    model.train()
    t_ep = time.time()
    perm = rng.permutation(len(items))
    sims = []
    for i in range(0, len(items), args.batch_size):
        b_idx = perm[i : i + args.batch_size]
        if len(b_idx) < 2:
            continue
        loss, sim_v = batch_loss(model, [items[j] for j in b_idx], dev)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head_params, 1.0)
        opt.step()
        sims.append(sim_v)
    print(f"Ep 1/{args.epochs} [HEAD-ONLY] ({time.time()-t_ep:.1f}s) sqrt_cos={np.mean(sims):.4f}", flush=True)
    save_ckpt({k: v.cpu() for k, v in model.state_dict().items()}, Path(f"{args.out_prefix}_ep1_head_state.pt"))

    # Stage 2: Unfreeze all with differential LR + EMA 0.995
    for p in gnn_params:
        p.requires_grad_(True)
    opt2 = torch.optim.Adam([
        {"params": gnn_params, "lr": args.lr_gnn, "weight_decay": 1e-5},
        {"params": head_params, "lr": args.lr_head, "weight_decay": 1e-5},
    ])
    total_steps = (args.epochs - 1) * (len(items) // args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(1, total_steps))
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    for ep in range(2, args.epochs + 1):
        model.train()
        t_ep = time.time()
        perm = rng.permutation(len(items))
        sims = []
        for i in range(0, len(items), args.batch_size):
            b_idx = perm[i : i + args.batch_size]
            if len(b_idx) < 2:
                continue
            loss, sim_v = batch_loss(model, [items[j] for j in b_idx], dev)
            opt2.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt2.step()
            sched.step()
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.dtype.is_floating_point:
                        ema_sd[k].mul_(0.995).add_(v, alpha=0.005)
                    else:
                        ema_sd[k].copy_(v)
            sims.append(sim_v)
        print(f"Ep {ep}/{args.epochs} [DIFF-LR+EMA] ({time.time()-t_ep:.1f}s) sqrt_cos={np.mean(sims):.4f}", flush=True)

    save_ckpt({k: v.cpu() for k, v in ema_sd.items()}, Path(f"{args.out_prefix}_ep{args.epochs}_diff_ema_state.pt"))
    print(f"DONE total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
