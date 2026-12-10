#!/usr/bin/env python3
"""Fast 16-process cached H20 FIORA-PosNeg fine-tune pilot ([M+H]+ and [M-H]- only).

Uses independent subprocess shards (no multiprocessing.Pool fork/spawn issues) to build
geo_5k_posneg.pt in ~3 minutes, then trains head-only (edge_module + precursor_module) at LR=3e-5.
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
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, "/workspace/fiora/source")
sys.path.insert(0, "/workspace/fiora_site")

from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
from fiora.GNN.FioraModel import FioraModel
from fiora.GNN.Losses import GraphwiseKLLoss, GraphwiseKLLossMetric
from fiora.GNN.SpectralTrainer import SpectralTrainer
from fiora.MOL.FragmentationTree import FragmentationTree
from fiora.MOL.Metabolite import Metabolite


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
    geos = []
    for smi, ce_val, adduct, mz, it in rows:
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
            m.match_fragments_to_peaks(mz, list(it), tolerance=20.0)
            if getattr(m, "match_stats", {}).get("num_peak_matches", 0) >= 2:
                geos.append(m.as_geometric_data())
        except Exception:
            continue
    torch.save(geos, out_pt)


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
        n2 = np.linalg.norm(it)
        if n2 <= 0 or len(mz) < 2:
            continue
        rows.append((str(r.normalized_smiles), float(r.CE_norm), str(r.adduct), mz, it / n2))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pos", type=int, default=2500)
    ap.add_argument("--n-neg", type=int, default=2500)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cache", type=str, default="/workspace/fiora_train/geo_5k_posneg.pt")
    ap.add_argument("--out-ckpt", type=str, default="/workspace/fiora_train/out/fiora_h20_head_state.pt")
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

    cache_path = Path(args.cache)
    if cache_path.exists():
        geo_data = torch.load(cache_path, weights_only=False)
        print(f"Loaded cached geo_data: {len(geo_data)} graphs in {time.time()-t0:.1f}s", flush=True)
    else:
        clean_keys = set(open("/workspace/fiora_train/clean_val_ik14.txt").read().split())
        rows_pos = prepare_rows(Path("/workspace/fiora_train/h20_pos_balanced.parquet"), clean_keys, args.n_pos, 42)
        rows_neg = prepare_rows(Path("/workspace/fiora_train/h20_neg_balanced.parquet"), clean_keys, args.n_neg, 43)
        rows = rows_pos + rows_neg
        print(f"Prepared {len(rows_pos)} POS + {len(rows_neg)} NEG = {len(rows)} rows", flush=True)

        shard_dir = cache_path.parent / "shards_tmp"
        shutil.rmtree(shard_dir, ignore_errors=True)
        shard_dir.mkdir(parents=True, exist_ok=True)
        sets_pkl = shard_dir / "sets.pkl"
        sets_pkl.write_bytes(pickle.dumps(sets))

        n_w = min(args.workers, len(rows))
        procs = []
        out_pts = []
        t_b = time.time()
        for wi in range(n_w):
            part = rows[wi::n_w]
            sp = shard_dir / f"in_{wi}.pkl"
            op = shard_dir / f"out_{wi}.pt"
            sp.write_bytes(pickle.dumps(part))
            out_pts.append(op)
            cmd = [
                sys.executable,
                __file__,
                "--shard-in",
                str(sp),
                "--shard-out",
                str(op),
                "--sets-pkl",
                str(sets_pkl),
            ]
            procs.append(subprocess.Popen(cmd))
        for p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"Shard worker exited with {rc}")

        geo_data = []
        for op in out_pts:
            geo_data.extend(torch.load(op, weights_only=False))
        shutil.rmtree(shard_dir, ignore_errors=True)
        print(f"Built {len(geo_data)}/{len(rows)} geo graphs across {n_w} procs in {time.time()-t_b:.1f}s", flush=True)
        torch.save(geo_data, cache_path)

    frozen_params, train_params = 0, 0
    for n, p in model.named_parameters():
        if n.startswith(("GNN_module.", "node_embedding.", "edge_embedding.")):
            p.requires_grad_(False)
            frozen_params += p.numel()
        else:
            p.requires_grad_(True)
            train_params += p.numel()
    assert frozen_params > 0 and train_params > 0, (frozen_params, train_params)
    print(f"Freeze check: frozen={frozen_params:,} trainable={train_params:,}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5, mode="min")

    trainer = SpectralTrainer(
        geo_data,
        y_tag="compiled_probsALL",
        problem_type="regression",
        only_training=True,
        split_by_group=False,
        device=dev,
        seed=42,
    )
    loss_fn = GraphwiseKLLoss()
    loader = trainer.loader_base(trainer.training_data, batch_size=args.batch_size, num_workers=0, shuffle=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_losses = []
        t_ep = time.time()
        for batch in loader:
            batch = batch.to(dev)
            y_pred = model(batch, with_RT=False, with_CCS=False)
            loss = loss_fn(y_pred["fragment_probs"], batch["compiled_probsALL"], segment_ptr=y_pred.get("segment_ptr"))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            ep_losses.append(float(loss.item()))
        mean_l = float(np.mean(ep_losses))
        sched.step(mean_l)
        print(f"Ep {ep}/{args.epochs} ({time.time()-t_ep:.1f}s) KL_loss={mean_l:.4f}", flush=True)

    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_p)
    params_p = out_p.with_name(out_p.name.replace("_state.pt", "_params.json"))
    if not params_p.exists():
        shutil.copy("/workspace/fiora/models/fiora_OS_v1.0.0_params.json", params_p)
    print(f"Saved {out_p} in {time.time()-t0:.1f}s total", flush=True)


if __name__ == "__main__":
    main()
