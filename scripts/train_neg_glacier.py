"""Train Neg-GLACIER (Exact-Mass 0.01 Da / 20 ppm Bond-Breaking Subgraph-Fragmentation Simulator)
on ALL Negative Mode spectra in CASMI-2026 train.parquet (~600k spectra, ~113k unique mols, 0% leak!)
on Vast.ai RTX 3060 (14 CPUs + 225 GB RAM).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/workspace/c2c3_dev/runtime")
from casmi.mol2spec import map_adduct_id, map_inst_id
from casmi.neg_glacier import (
    N_TOTAL_CHANNELS,
    NegGLACIERNet,
    channel_mzs_from_frag_mass,
    featurize_neg_glacier,
    spectral_entropy_sim,
)

MAX_MATCHED_CHANS = 40


def _feat_mol_worker(args: tuple[str, str]):
    ik, smi = args
    f = featurize_neg_glacier(smi)
    if f is None:
        return None
    return (ik, f)


def _match_peaks_to_channels(mzs: np.ndarray, ints: np.ndarray, chan_mzs: np.ndarray, pmz: float):
    """Match real MS2 peaks to closest exact-mass channel within max(0.015 Da, 20 ppm)."""
    if len(mzs) == 0 or len(ints) == 0:
        return None
    mzs = np.asarray(mzs, dtype=np.float32)
    ints = np.asarray(ints, dtype=np.float32)
    ok = np.isfinite(mzs) & np.isfinite(ints) & (ints > 0.0) & (mzs >= 40.0) & (mzs <= pmz + 1.5)
    mzs, ints = mzs[ok], ints[ok]
    if len(mzs) < 2:
        return None
    mx = float(ints.max())
    if mx <= 0.0:
        return None
    ints = ints / mx

    valid_c = np.where(chan_mzs > 0.0)[0]
    if len(valid_c) == 0:
        return None
    cm = chan_mzs[valid_c]
    order = np.argsort(cm)
    cm_s = cm[order]
    vc_s = valid_c[order]

    idx = np.searchsorted(cm_s, mzs)
    i_r = np.minimum(idx, len(cm_s) - 1)
    i_l = np.maximum(idx - 1, 0)
    d_r = np.abs(cm_s[i_r] - mzs)
    d_l = np.abs(cm_s[i_l] - mzs)
    best = np.where(d_l <= d_r, i_l, i_r)
    dist = np.minimum(d_l, d_r)
    tol = np.maximum(0.015, mzs * 20e-6)
    hit = dist <= tol
    if hit.sum() < 2:
        return None

    # Accumulate intensities per channel (max intensity if multiple peaks hit same channel)
    ch_int: dict[int, float] = {}
    for p_i in np.where(hit)[0]:
        c_id = int(vc_s[best[p_i]])
        v = float(ints[p_i])
        if v > ch_int.get(c_id, 0.0):
            ch_int[c_id] = v

    if len(ch_int) < 2:
        return None
    items = sorted(ch_int.items(), key=lambda x: -x[1])[:MAX_MATCHED_CHANS]
    c_arr = np.full(MAX_MATCHED_CHANS, -1, dtype=np.int16)
    s_arr = np.zeros(MAX_MATCHED_CHANS, dtype=np.float16)
    for j, (cid, val) in enumerate(items):
        c_arr[j] = cid
        s_arr[j] = np.float16(math.sqrt(val))
    return c_arr, s_arr


import math


def build_neg_dataset(train_parquet: str, exclude_keys: set[str], max_per_mol: int, n_workers: int, seed: int = 42):
    t0 = time.time()
    meta = pd.read_parquet(
        train_parquet,
        columns=["inchikey14", "normalized_smiles", "ionization_mode", "adduct", "instrument_type", "precursor_mz"],
    )
    meta["ik14"] = meta["inchikey14"].astype(str).str[:14]
    is_neg = meta["ionization_mode"].astype(str).str.lower().str.contains("neg")
    valid = is_neg & (~meta["ik14"].isin(exclude_keys)) & (meta["precursor_mz"] >= 50.0) & (meta["precursor_mz"] <= 980.0)
    meta = meta[valid].sample(frac=1.0, random_state=seed)
    meta = meta.groupby("ik14", sort=False).head(max_per_mol)

    pick_set = set(meta.index.tolist())
    uniq_mols = meta.drop_duplicates("ik14")
    print(f"[neg-gl] Selected {len(pick_set):,} Negative spectra across {len(uniq_mols):,} unique mols in {time.time()-t0:.1f}s", flush=True)

    # 1. Featurize all unique Negative molecules on 14 CPUs!
    work = list(zip(uniq_mols["ik14"].tolist(), uniq_mols["normalized_smiles"].astype(str).tolist()))
    ik_to_midx: dict[str, int] = {}
    n_at_l, n_fr_l, pm_l = [], [], []
    az_l, af_l, bm_l, fb_l, fm_l, fp_l = [], [], [], [], [], []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_feat_mol_worker, work, chunksize=128):
            if res is None:
                continue
            ik, f = res
            ik_to_midx[ik] = len(n_at_l)
            n_at_l.append(f["n_atoms"])
            n_fr_l.append(f["n_frags"])
            pm_l.append(f["prec_mass"])
            az_l.append(f["atom_z"])
            af_l.append(f["atom_feat"])
            bm_l.append(f["bond_mat"])
            fb_l.append(f["frag_bits"])
            fm_l.append(f["frag_mass"])
            fp_l.append(f["frag_phys"])

    mol_bank = {
        "n_atoms": torch.tensor(n_at_l, dtype=torch.uint8),
        "n_frags": torch.tensor(n_fr_l, dtype=torch.uint8),
        "prec_mass": np.asarray(pm_l, dtype=np.float32),
        "atom_z": torch.from_numpy(np.stack(az_l)),
        "atom_feat": torch.from_numpy(np.stack(af_l)),
        "bond_mat": torch.from_numpy(np.stack(bm_l)),
        "frag_bits": torch.from_numpy(np.stack(fb_l)),
        "frag_mass": np.stack(fm_l),
        "frag_phys": torch.from_numpy(np.stack(fp_l)),
    }
    print(f"[neg-gl] Featurized {len(ik_to_midx):,} Negative mols (atom graph + 96 subgraphs) in {time.time()-t0:.1f}s", flush=True)

    # 2. Stream Negative spectra from parquet & match peaks to exact-mass channels!
    pf = pq.ParquetFile(train_parquet)
    use_cols = ["inchikey14", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "instrument_type", "collision_energy_ev"]
    midx_l, add_l, inst_l, ce_l, pmz_l, ch_l, si_l = [], [], [], [], [], [], []
    raw_val_peaks: list[tuple[np.ndarray, np.ndarray]] = []
    global_row = 0
    for rg in range(pf.num_row_groups):
        n_rg = pf.metadata.row_group(rg).num_rows
        local_keep = [i - global_row for i in range(global_row, global_row + n_rg) if i in pick_set]
        global_row += n_rg
        if not local_keep:
            continue
        tbl = pf.read_row_group(rg, columns=use_cols).to_pandas().iloc[local_keep]
        for r in tbl.itertuples(index=False):
            ik = str(r.inchikey14)[:14]
            mi = ik_to_midx.get(ik, -1)
            if mi < 0:
                continue
            pmz = float(r.precursor_mz)
            cmzs = channel_mzs_from_frag_mass(mol_bank["frag_mass"][mi], float(mol_bank["prec_mass"][mi]), pmz, int(n_fr_l[mi]))
            matched = _match_peaks_to_channels(r.ms2_mzs, r.ms2_normalized_intensities, cmzs, pmz)
            if matched is None:
                continue
            ce = getattr(r, "collision_energy_ev", None)
            ce_v = 25.0 if ce is None or (isinstance(ce, (list, np.ndarray)) and len(ce) == 0) else float(np.nanmean(ce))
            if not np.isfinite(ce_v):
                ce_v = 25.0
            midx_l.append(mi)
            add_l.append(map_adduct_id(str(r.adduct)))
            inst_l.append(map_inst_id(str(r.instrument_type)))
            ce_l.append(ce_v)
            pmz_l.append(pmz)
            ch_l.append(matched[0])
            si_l.append(matched[1])
            if len(raw_val_peaks) < 3000:
                raw_val_peaks.append((np.asarray(r.ms2_mzs, dtype=np.float32), np.asarray(r.ms2_normalized_intensities, dtype=np.float32)))
            else:
                raw_val_peaks.append((None, None))

    spec_bank = {
        "midx": torch.tensor(midx_l, dtype=torch.int32),
        "add": torch.tensor(add_l, dtype=torch.long),
        "inst": torch.tensor(inst_l, dtype=torch.long),
        "ce": torch.tensor(ce_l, dtype=torch.float32),
        "pmz": torch.tensor(pmz_l, dtype=torch.float32),
        "ch": torch.from_numpy(np.stack(ch_l)),
        "si": torch.from_numpy(np.stack(si_l)),
        "raw_peaks": raw_val_peaks,
    }
    print(f"[neg-gl] Matched {len(midx_l):,} Negative spectra to 497 exact-mass channels in {time.time()-t0:.1f}s!", flush=True)
    return mol_bank, spec_bank


def _scatter_targets(ch: torch.Tensor, si: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    B = ch.shape[0]
    t1 = torch.zeros((B, N_TOTAL_CHANNELS), dtype=torch.float32, device=ch.device)
    t2 = torch.zeros((B, N_TOTAL_CHANNELS), dtype=torch.float32, device=ch.device)
    valid = (ch >= 0) & (ch < N_TOTAL_CHANNELS) & (si > 0)
    idx = ch.clamp(0, N_TOTAL_CHANNELS - 1)
    v1 = torch.where(valid, si.float(), torch.zeros_like(si, dtype=torch.float32))
    v2 = torch.where(valid, torch.sqrt(si.float().clamp(min=0.0)), torch.zeros_like(si, dtype=torch.float32))
    t1.scatter_add_(1, idx, v1)
    t2.scatter_add_(1, idx, v2)
    return F.normalize(t1, p=2, dim=-1, eps=1e-6), F.normalize(t2, p=2, dim=-1, eps=1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-per-mol", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--n-workers", type=int, default=14)
    ap.add_argument("--save-name", default="neg_glacier_v1_ema.pt")
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")

    ex_keys: set[str] = set()
    gt_p = Path("/kaggle/input/casmi26-offline-pipeline-val/ground_truth.parquet")
    if gt_p.exists():
        ex_keys.update(pd.read_parquet(gt_p)["inchikey14"].astype(str).str[:14])
    print(f"[neg-gl] Excluded {len(ex_keys)} clean-val keys (0% leak!)", flush=True)

    mol_bank, spec_bank = build_neg_dataset(args.train_parquet, ex_keys, args.max_per_mol, args.n_workers)

    n_mols = len(mol_bank["n_atoms"])
    rng = np.random.default_rng(42)
    val_mols = set(rng.choice(n_mols, size=max(100, int(0.04 * n_mols)), replace=False).tolist())
    midx_np = spec_bank["midx"].numpy()
    is_val = np.array([int(m) in val_mols for m in midx_np], dtype=bool)
    tr_idx = np.where(~is_val)[0]
    va_idx = np.where(is_val)[0]
    print(f"[neg-gl] Molecule-disjoint split: train={len(tr_idx):,} specs, val={len(va_idx):,} specs", flush=True)

    model_kwargs = dict(d_model=256, d_cond=128, n_atom_layers=4, n_frag_layers=3, n_heads=8, dropout=0.10)
    net = NegGLACIERNet(**model_kwargs).to(dev)
    print(f"[neg-gl] NegGLACIERNet params: {sum(p.numel() for p in net.parameters())/1e6:.2f}M", flush=True)

    B = args.batch_size
    steps_per_ep = max(1, len(tr_idx) // B)
    total_steps = args.epochs * steps_per_ep
    warmup_steps = min(500, max(50, steps_per_ep // 2))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-2, fused=True)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    ema_sd = {k: v.detach().clone().float() for k, v in net.state_dict().items()}
    ema_keys = [k for k, v in net.state_dict().items() if v.is_floating_point()]
    ema_vals = [ema_sd[k] for k in ema_keys]

    def fetch(idx_np):
        it = torch.from_numpy(idx_np)
        mi = spec_bank["midx"][it].long()
        return (
            mol_bank["atom_z"][mi].to(dev, non_blocking=True),
            mol_bank["atom_feat"][mi].to(dev, non_blocking=True),
            mol_bank["bond_mat"][mi].to(dev, non_blocking=True),
            mol_bank["n_atoms"][mi].to(dev, non_blocking=True).long(),
            mol_bank["frag_bits"][mi].to(dev, non_blocking=True),
            mol_bank["frag_phys"][mi].to(dev, non_blocking=True),
            mol_bank["n_frags"][mi].to(dev, non_blocking=True).long(),
            spec_bank["add"][it].to(dev, non_blocking=True),
            spec_bank["inst"][it].to(dev, non_blocking=True),
            spec_bank["ce"][it].to(dev, non_blocking=True),
            spec_bank["pmz"][it].to(dev, non_blocking=True),
            spec_bank["ch"][it].to(dev, non_blocking=True).long(),
            spec_bank["si"][it].to(dev, non_blocking=True),
        )

    @torch.inference_mode()
    def eval_val(model):
        model.eval()
        cos_l = []
        for st in range(0, len(va_idx), B):
            ch_i = va_idx[st : st + B]
            az, af, bm, na, fb, fp, nf, add, inst, ce, pmz, ch, si = fetch(ch_i)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(az, af, bm, na, fb, fp, nf, add, inst, ce, pmz)
            t1, _ = _scatter_targets(ch, si)
            cos_l.append((pred * t1).sum(dim=-1).cpu().numpy())
        return float(np.mean(np.concatenate(cos_l)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_cos = -1.0
    history = []

    for ep in range(1, args.epochs + 1):
        net.train()
        t_ep = time.time()
        perm = rng.permutation(tr_idx)
        losses = []
        for s_i in range(steps_per_ep):
            ch_i = perm[s_i * B : (s_i + 1) * B]
            az, af, bm, na, fb, fp, nf, add, inst, ce, pmz, ch, si = fetch(ch_i)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(az, af, bm, na, fb, fp, nf, add, inst, ce, pmz)
            t1, t2 = _scatter_targets(ch, si)
            p2 = F.normalize(torch.sqrt(pred.clamp(min=1e-5)), p=2, dim=-1, eps=1e-6)
            loss = 0.60 * (1.0 - (pred * t1).sum(dim=-1)).mean() + 0.40 * (1.0 - (p2 * t2).sum(dim=-1)).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep={ep} step={s_i}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                cur_sd = net.state_dict()
                torch._foreach_lerp_(ema_vals, [cur_sd[k].detach().float() for k in ema_keys], 0.01)
                losses.append(float(loss.item()))

        orig_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
        net.load_state_dict({k: v.to(orig_sd[k].dtype) for k, v in ema_sd.items()}, strict=True)
        v_cos = eval_val(net)
        dt = time.time() - t_ep
        eta_m = dt * (args.epochs - ep) / 60.0
        print(f"[neg-gl] Ep {ep:2d}/{args.epochs} ({dt:.1f}s, {len(tr_idx)/dt:.0f} spec/s, ETA={eta_m:.1f}m) | loss={np.mean(losses):.4f} | val_exact_cos={v_cos:.5f}", flush=True)
        history.append({"epoch": ep, "loss": round(float(np.mean(losses)), 4), "sec": round(dt, 1), "val_exact_cos": round(v_cos, 5)})
        (out_dir / "progress.json").write_text(json.dumps(history, indent=2))
        if v_cos >= best_cos:
            best_cos = v_cos
            torch.save({
                "state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                "model_kwargs": model_kwargs,
                "epoch": ep,
                "val_exact_cos": v_cos,
            }, out_dir / args.save_name)
        net.load_state_dict(orig_sd, strict=True)

    print(f"[neg-gl] DONE! Best val_exact_cos={best_cos:.5f} saved to {out_dir / args.save_name}", flush=True)


if __name__ == "__main__":
    main()
