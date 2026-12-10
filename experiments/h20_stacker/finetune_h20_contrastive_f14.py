#!/usr/bin/env python3
"""Train Stage-2 Same-Formula InfoNCE Contrastive FIORA Heads for Folds 1..4 in one pass.

Builds all unique (ik14, adduct, ce_bucket) graphs ONCE into RAM, then trains Folds 1..4
molecule-disjoint (excluding fold==f and clean_val_ik14) starting from
fiora_h20_5fold_f{f}_head_fp16.pt.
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
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/workspace/fiora/source")
sys.path.insert(0, "/workspace/fiora_site")
sys.path.insert(0, "/workspace/fiora_train")

from fiora.GNN.FioraModel import FioraModel
from finetune_h20_contrastive_head import FROZEN_PREFIXES, contrastive_batch_loss


def load_all_df(df_path: Path, clean_keys: set):
    df = pd.read_parquet(df_path)
    df = df[~df["inchikey14"].isin(clean_keys)]
    df = df[df["adduct"].isin(["[M+H]+", "[M-H]-"])].copy()
    df["CE_norm"] = df["collision_energy_ev"].apply(
        lambda v: float(np.nanmean(np.atleast_1d(np.asarray(v, dtype=float))))
    )
    df = df[(df["CE_norm"] > 1.0) & (df["CE_norm"] <= 100.0)]
    df["fold"] = [zlib.crc32(str(k).encode("ascii")) % 5 for k in df["inchikey14"]]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=str, default="1,2,3,4")
    ap.add_argument("--n-pos", type=int, default=50000)
    ap.add_argument("--n-neg", type=int, default=30000)
    ap.add_argument("--n-decoys", type=int, default=5)
    ap.add_argument("--lr-head", type=float, default=2e-5)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--workers", type=int, default=44)
    args = ap.parse_args()

    t0 = time.time()
    folds = [int(x) for x in args.folds.split(",")]
    base_pt = "/workspace/fiora/models/fiora_OS_v1.0.0.pt"
    base_model = FioraModel.load_from_state_dict(base_pt)
    sets = base_model.model_params.get("setup_features_categorical_set")
    base_sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    del base_model

    clean_keys = set(open("/workspace/fiora_train/clean_val_ik14.txt").read().split())
    df_pos_all = load_all_df(Path("/workspace/fiora_train/h20_pos_balanced.parquet"), clean_keys)
    df_neg_all = load_all_df(Path("/workspace/fiora_train/h20_neg_balanced.parquet"), clean_keys)

    uniq_df = pd.concat([df_pos_all[["inchikey14", "normalized_smiles", "fold"]], df_neg_all[["inchikey14", "normalized_smiles", "fold"]]], ignore_index=True).drop_duplicates("inchikey14")
    ik_to_smi = dict(zip(uniq_df["inchikey14"], uniq_df["normalized_smiles"]))
    ik_to_fold = dict(zip(uniq_df["inchikey14"], uniq_df["fold"]))
    ik_to_fm = {}
    fm_to_iks = defaultdict(list)
    for ik, smi in ik_to_smi.items():
        m = Chem.MolFromSmiles(smi)
        if m is None: continue
        fm = rdMolDescriptors.CalcMolFormula(m)
        if fm:
            ik_to_fm[ik] = fm
            fm_to_iks[fm].append(ik)

    # Pre-sample queries per fold and collect union of graph requests
    rng = np.random.default_rng(123)
    fold_queries_raw = {}
    mol_requests = {}
    for f in folds:
        # Fold-specific formula pool (only iks with fold != f)
        valid_iks = set()
        fm_pool_f = defaultdict(list)
        for fm, iks in fm_to_iks.items():
            sub_iks = [x for x in iks if ik_to_fold[x] != f]
            if len(sub_iks) >= 4:
                fm_pool_f[fm] = sub_iks
                valid_iks.update(sub_iks)
        dp = df_pos_all[(df_pos_all["fold"] != f) & (df_pos_all["inchikey14"].isin(valid_iks))]
        dn = df_neg_all[(df_neg_all["fold"] != f) & (df_neg_all["inchikey14"].isin(valid_iks))]
        if len(dp) > args.n_pos: dp = dp.sample(args.n_pos, random_state=42 + f)
        if len(dn) > args.n_neg: dn = dn.sample(args.n_neg, random_state=142 + f)
        dq = pd.concat([dp, dn], ignore_index=True)
        q_raw = []
        for r in dq.itertuples():
            mz = np.asarray(r.ms2_mzs, dtype=float)
            it = np.asarray(r.ms2_normalized_intensities, dtype=float)
            ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
            mz, it = mz[ok], it[ok]
            if len(mz) < 2 or float(it.sum()) <= 0:
                continue
            ik = str(r.inchikey14)
            pool = [x for x in fm_pool_f[ik_to_fm[ik]] if x != ik]
            if len(pool) < 3:
                continue
            decoys = rng.choice(pool, size=min(args.n_decoys, len(pool)), replace=False).tolist()
            ce_b = min(max(float(round(float(r.CE_norm) / 10.0) * 10.0), 10.0), 90.0)
            add = str(r.adduct)
            t_key = (ik, add, ce_b)
            d_keys = [(d, add, ce_b) for d in decoys]
            mol_requests[t_key] = (t_key, ik_to_smi[ik], ce_b, add)
            for d, dk in zip(decoys, d_keys):
                mol_requests[dk] = (dk, ik_to_smi[d], ce_b, add)
            exp_bins = np.asarray([int(round(float(x) / 0.02)) for x in mz], dtype=np.int32)
            q_raw.append((t_key, d_keys, exp_bins, it.astype(np.float32)))
        fold_queries_raw[f] = q_raw
        print(f"Fold {f}: prepared {len(q_raw)} queries", flush=True)

    req_list = list(mol_requests.values())
    print(f"Total unique (ik14, adduct, ce_bucket) graphs across folds {folds}: {len(req_list)}", flush=True)

    shard_dir = Path("/dev/shm/shards_contr_f14")
    shutil.rmtree(shard_dir, ignore_errors=True)
    shard_dir.mkdir(parents=True, exist_ok=True)
    sets_pkl = shard_dir / "sets.pkl"
    sets_pkl.write_bytes(pickle.dumps(sets))

    mol_bank = {}
    t_b = time.time()
    wave_size = 70000
    worker_script = "/workspace/fiora_train/finetune_h20_contrastive_head.py"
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
                sys.executable, worker_script,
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

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for f in folds:
        t_f = time.time()
        queries = [(tk, [dk for dk in dks if dk in mol_bank], eb, it) for tk, dks, eb, it in fold_queries_raw[f] if tk in mol_bank and any(dk in mol_bank for dk in dks)]
        model = FioraModel.load_from_state_dict(base_pt)
        model.load_state_dict(base_sd)
        init_p = f"/workspace/fiora_train/out/h20_5fold/fiora_h20_5fold_f{f}_head_fp16.pt"
        model.load_state_dict(torch.load(init_p, map_location="cpu", weights_only=False), strict=False)
        model = model.to(dev)

        head_params = []
        for n, p in model.named_parameters():
            if n.startswith(FROZEN_PREFIXES):
                p.requires_grad_(False)
            else:
                p.requires_grad_(True)
                head_params.append(p)

        opt = torch.optim.Adam(head_params, lr=args.lr_head, weight_decay=1e-5)
        total_steps = max(1, len(queries) // (args.batch_size * args.grad_accum))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr_head * 0.1)
        ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith(FROZEN_PREFIXES)}

        model.train()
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
            if (step + 1) % 2000 == 0:
                print(f"Fold {f} step {step+1}/{len(queries)//args.batch_size} ({time.time()-t_f:.1f}s) cos={np.mean(sims[-200:]):.4f} top1={np.mean(hits[-200:]):.4f}", flush=True)

        head_fp16 = {k: (v.half().cpu() if v.dtype.is_floating_point else v.cpu()) for k, v in ema_sd.items()}
        out_p = Path(f"/workspace/fiora_train/out/h20_5fold/fiora_h20_f{f}_contrastive_fp16.pt")
        torch.save(head_fp16, out_p)
        print(f"Fold {f} DONE ({time.time()-t_f:.1f}s) cos={np.mean(sims):.4f} top1={np.mean(hits):.4f} -> {out_p}", flush=True)

    print(f"ALL CONTRASTIVE FOLDS DONE total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
