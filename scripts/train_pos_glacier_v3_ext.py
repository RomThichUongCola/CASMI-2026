"""Train Pos-GLACIER v3-Ext (d=384, 5+3L, ~10.8M params, seed=999, 10 epochs) on ALL OPEN POSITIVE SPECTRA:
  1) ALL 258k unique Positive molecules from CASMI-2026 train.parquet (up to 3 specs/mol, timsTOF prioritized)
  2) ALL Positive spectra from MassBankHarmonized (up to 2 specs/mol, strictly excluding all 400 clean-val ik14!)
  3) Distinct 3rd architecture (5 atom Graphormer layers + 3 frag layers, d=384, dropout=0.10) +
     2.5x non-[M+H]+ adduct boost + 1.6x timsTOF boost for maximum 3-Model Pos-GLACIER Ensemble diversity!
"""
from __future__ import annotations

import argparse
import math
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
sys.path.insert(0, "/workspace/c2c3_dev")
sys.path.insert(0, "/workspace/c2c3_dev/runtime")

from casmi.mol2spec import map_adduct_id, map_inst_id
from casmi.pos_glacier import NegGLACIERNet
from train_pos_glacier_v1_entropy import (
    _entropy_jsd_loss,
    _feat_mol_worker,
    _match_pos_chunk,
    _scatter_targets,
)


def _parse_ce(v) -> float:
    if v is None:
        return 25.0
    if isinstance(v, (list, tuple, np.ndarray)):
        arr = [float(x) for x in v if x is not None and np.isfinite(float(x))]
        return float(np.mean(arr)) if arr else 25.0
    try:
        fv = float(v)
        return fv if np.isfinite(fv) else 25.0
    except Exception:
        return 25.0


def build_combined_pos_dataset(
    train_parquet: str,
    massbank_parquet: str,
    ex_keys: set[str],
    max_per_mol: int = 3,
    n_workers: int = 12,
):
    t0 = time.time()
    VALID_POS_ADDUCTS = {"[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+", "[M+K]+", "[M]+", "[M-2H2O+H]+"}

    # 1. ALL Positive spectra from train.parquet (all 258k mols!)
    cols = ["inchikey14", "normalized_smiles", "adduct", "instrument_type", "collision_energy_ev", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    df = pq.read_table(train_parquet, columns=cols).to_pandas()
    df["ik14"] = df["inchikey14"].astype(str).str[:14]
    mask = (
        df["adduct"].astype(str).isin(VALID_POS_ADDUCTS)
        & (~df["ik14"].isin(ex_keys))
        & (df["precursor_mz"] >= 60.0)
        & (df["precursor_mz"] <= 980.0)
    )
    df = df[mask].reset_index(drop=True)
    df["prio"] = (
        df["instrument_type"].astype(str).str.lower().str.contains("tims").astype(np.int8) * 2
        + (df["adduct"].astype(str) != "[M+H]+").astype(np.int8)
    )
    df = df.sort_values("prio", ascending=False).groupby("ik14", sort=False).head(max_per_mol).reset_index(drop=True)
    df = df.rename(columns={"normalized_smiles": "smi"})
    print(f"[pos-v3] train.parquet Pos: {len(df):,} spectra, {df['ik14'].nunique():,} unique mols", flush=True)

    # 2. MassBankHarmonized Positive spectra (external diversity!)
    mb_path = Path(massbank_parquet)
    if mb_path.exists():
        mb_schema = pq.read_schema(str(mb_path)).names
        smi_col = "smiles" if "smiles" in mb_schema else "normalized_smiles"
        ik_col = "inchikey" if "inchikey" in mb_schema else "inchikey14"
        mz_col = "ms2_mzs" if "ms2_mzs" in mb_schema else "mzs"
        in_col = "ms2_normalized_intensities" if "ms2_normalized_intensities" in mb_schema else "intensities"
        ce_col = "collision_energy_ev" if "collision_energy_ev" in mb_schema else ("collision_energy" if "collision_energy" in mb_schema else None)
        inst_col = "instrument_type" if "instrument_type" in mb_schema else None
        read_cols = [ik_col, smi_col, "adduct", "precursor_mz", mz_col, in_col]
        if ce_col: read_cols.append(ce_col)
        if inst_col: read_cols.append(inst_col)
        mb = pq.read_table(str(mb_path), columns=read_cols).to_pandas()
        mb["ik14"] = mb[ik_col].astype(str).str[:14]
        mb_mask = (
            mb["adduct"].astype(str).isin(VALID_POS_ADDUCTS)
            & (~mb["ik14"].isin(ex_keys))
            & (mb["precursor_mz"] >= 60.0)
            & (mb["precursor_mz"] <= 980.0)
        )
        mb = mb[mb_mask].groupby("ik14", sort=False).head(2).reset_index(drop=True)
        mb_norm = pd.DataFrame({
            "ik14": mb["ik14"],
            "smi": mb[smi_col].astype(str),
            "adduct": mb["adduct"].astype(str),
            "instrument_type": mb[inst_col].astype(str) if inst_col else "Orbitrap",
            "collision_energy_ev": mb[ce_col] if ce_col else 25.0,
            "precursor_mz": mb["precursor_mz"].astype(np.float32),
            "ms2_mzs": mb[mz_col],
            "ms2_normalized_intensities": mb[in_col],
        })
        print(f"[pos-v3] MassBank Pos: +{len(mb_norm):,} spectra, {mb_norm['ik14'].nunique():,} unique mols", flush=True)
        df = pd.concat([df[["ik14", "smi", "adduct", "instrument_type", "collision_energy_ev", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]], mb_norm], ignore_index=True)

    uniq_df = df.drop_duplicates("ik14")[["ik14", "smi"]]
    print(f"[pos-v3] Combined Pos: {len(df):,} spectra across {len(uniq_df):,} unique mols in {time.time()-t0:.1f}s", flush=True)

    # 3. Featurize all unique molecules in parallel
    t1 = time.time()
    jobs = [(r.ik14, str(r.smi)) for r in uniq_df.itertuples(index=False)]
    ik_to_mi = {}
    feats = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for ik, f in ex.map(_feat_mol_worker, jobs, chunksize=128):
            if f is not None:
                ik_to_mi[ik] = len(feats)
                feats.append(f)
    mol_bank = {
        "atom_z": torch.from_numpy(np.stack([f["atom_z"] for f in feats])),
        "atom_feat": torch.from_numpy(np.stack([f["atom_feat"] for f in feats])),
        "bond_mat": torch.from_numpy(np.stack([f["bond_mat"] for f in feats])),
        "n_atoms": torch.tensor([f["n_atoms"] for f in feats], dtype=torch.int16),
        "frag_bits": torch.from_numpy(np.stack([f["frag_bits"] for f in feats])),
        "frag_phys": torch.from_numpy(np.stack([f["frag_phys"] for f in feats])),
        "n_frags": torch.tensor([f["n_frags"] for f in feats], dtype=torch.int16),
    }
    frag_masses = np.stack([f["frag_mass"] for f in feats])
    prec_masses = np.array([f["prec_mass"] for f in feats], dtype=np.float32)
    n_frags_arr = np.array([f["n_frags"] for f in feats], dtype=np.int16)
    del feats
    print(f"[pos-v3] Featurized {len(ik_to_mi):,} Positive molecules in {time.time()-t1:.1f}s", flush=True)

    # 4. Match peaks in parallel
    t2 = time.time()
    df = df[df["ik14"].isin(ik_to_mi)].reset_index(drop=True)
    midx_arr = np.array([ik_to_mi[ik] for ik in df["ik14"]], dtype=np.int32)
    add_arr = np.array([map_adduct_id(str(a)) for a in df["adduct"]], dtype=np.int16)
    inst_arr = np.array([map_inst_id(str(x)) for x in df["instrument_type"]], dtype=np.int16)
    ce_arr = np.array([_parse_ce(x) for x in df["collision_energy_ev"].tolist()], dtype=np.float32)
    pmz_arr = df["precursor_mz"].to_numpy(dtype=np.float32)

    raw_rows = list(zip(midx_arr, pmz_arr, df["adduct"].astype(str).tolist(), df["ms2_mzs"].tolist(), df["ms2_normalized_intensities"].tolist()))
    ch_sz = max(1, len(raw_rows) // (n_workers * 4))
    chunks = [(raw_rows[i : i + ch_sz], frag_masses, prec_masses, n_frags_arr) for i in range(0, len(raw_rows), ch_sz)]
    ch_l, in_l, cov_l = [], [], []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for oc, oi, ov in ex.map(_match_pos_chunk, chunks):
            ch_l.append(oc); in_l.append(oi); cov_l.append(ov)
    ch_all = np.concatenate(ch_l, axis=0)
    in_all = np.concatenate(in_l, axis=0)
    cov_all = np.concatenate(cov_l, axis=0)
    keep = cov_all >= 0.15
    print(f"[pos-v3] Matched peaks in {time.time()-t2:.1f}s | kept {keep.sum():,}/{len(keep):,} spectra (mean cov={cov_all[keep].mean():.3f})", flush=True)

    spec_bank = {
        "midx": torch.from_numpy(midx_arr[keep]),
        "add": torch.from_numpy(add_arr[keep]),
        "inst": torch.from_numpy(inst_arr[keep]),
        "ce": torch.from_numpy(ce_arr[keep]),
        "pmz": torch.from_numpy(pmz_arr[keep]),
        "ch": torch.from_numpy(ch_all[keep]),
        "val": torch.from_numpy(in_all[keep]),
    }
    return mol_bank, spec_bank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", default="/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/train.parquet")
    ap.add_argument("--massbank-parquet", default="/kaggle/input/casmi-2026-spectral-library-massbankharmonized/spectra.parquet")
    ap.add_argument("--out-dir", default="/workspace/c2c3_dev/ckpts/pos_glacier_v3")
    ap.add_argument("--max-per-mol", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=4.5e-4)
    ap.add_argument("--n-workers", type=int, default=12)
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ex_keys: set[str] = set()
    gt_p = Path("/kaggle/input/casmi26-offline-pipeline-val/ground_truth.parquet")
    if gt_p.exists():
        ex_keys.update(pd.read_parquet(gt_p)["inchikey14"].astype(str).str[:14])
    print(f"[pos-v3] Excluded {len(ex_keys)} clean-val keys (0% leak!)", flush=True)

    mol_bank, spec_bank = build_combined_pos_dataset(args.train_parquet, args.massbank_parquet, ex_keys, args.max_per_mol, args.n_workers)
    n_mols = len(mol_bank["n_atoms"])
    rng = np.random.default_rng(999)
    val_mols = set(rng.choice(n_mols, size=max(200, int(0.02 * n_mols)), replace=False).tolist())
    midx_np = spec_bank["midx"].numpy()
    is_val = np.array([int(m) in val_mols for m in midx_np], dtype=bool)
    tr_idx = np.where(~is_val)[0]
    va_idx = np.where(is_val)[0]
    print(f"[pos-v3] Molecule-disjoint split (seed=999): train={len(tr_idx):,} specs, val={len(va_idx):,} specs", flush=True)

    TIMSTOF_ID = map_inst_id("timsTOF")
    MH_POS_ID = map_adduct_id("[M+H]+")

    model_kwargs = dict(d_model=384, d_cond=128, n_atom_layers=5, n_frag_layers=3, n_heads=8, dropout=0.10)
    net = NegGLACIERNet(**model_kwargs).to(dev)
    print(f"[pos-v3] Pos-GLACIER v3-Ext (d=384, 5+3L) params: {sum(p.numel() for p in net.parameters())/1e6:.2f}M", flush=True)

    B = args.batch_size
    steps_per_ep = max(1, len(tr_idx) // B)
    total_steps = args.epochs * steps_per_ep
    warmup_steps = min(800, max(50, steps_per_ep // 2))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1.5e-2, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / warmup_steps if s < warmup_steps else 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps))),
    )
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
            spec_bank["add"][it].to(dev, non_blocking=True).long(),
            spec_bank["inst"][it].to(dev, non_blocking=True).long(),
            spec_bank["ce"][it].to(dev, non_blocking=True),
            spec_bank["pmz"][it].to(dev, non_blocking=True),
            spec_bank["ch"][it].to(dev, non_blocking=True),
            spec_bank["val"][it].to(dev, non_blocking=True),
        )

    best_val = -1.0
    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        net.train()
        perm = rng.permutation(tr_idx)
        tr_loss = 0.0
        n_st = 0
        for b0 in range(0, len(perm) - B + 1, B):
            az, af, bm, na, fb, fp, nf, add, inst, ce, pmz, ch, val = fetch(perm[b0 : b0 + B])
            tgt = _scatter_targets(ch, val)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                pred = net(az, af, bm, na, fb, fp, nf, add, inst, ce, pmz)
            jsd = _entropy_jsd_loss(pred, tgt)
            p_safe = pred.float().clamp(min=0.0) + 1e-6
            t_safe = tgt.float().clamp(min=0.0) + 1e-6
            c50 = 1.0 - F.cosine_similarity(p_safe.sqrt(), t_safe.sqrt(), dim=-1)
            c25 = 1.0 - F.cosine_similarity(p_safe.pow(0.25), t_safe.pow(0.25), dim=-1)
            per_ex = 0.55 * jsd + 0.25 * c50 + 0.20 * c25
            w = torch.ones_like(per_ex)
            w = torch.where(inst == TIMSTOF_ID, w * 1.6, w)
            w = torch.where(add != MH_POS_ID, w * 2.5, w)
            loss = (per_ex * w).sum() / w.sum().clamp(min=1.0)
            if not torch.isfinite(loss):
                continue

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                cur_vals = [net.state_dict()[k].detach().float() for k in ema_keys]
                torch._foreach_lerp_(ema_vals, cur_vals, 0.005)
            tr_loss += float(loss.item())
            n_st += 1

        orig_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
        net.load_state_dict({k: ema_sd[k].to(v.dtype) if k in ema_sd else v for k, v in orig_sd.items()})
        net.eval()
        va_ent, va_cos = [], []
        with torch.inference_mode():
            for b0 in range(0, len(va_idx), B):
                az, af, bm, na, fb, fp, nf, add, inst, ce, pmz, ch, val = fetch(va_idx[b0 : b0 + B])
                tgt = _scatter_targets(ch, val)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    pred = net(az, af, bm, na, fb, fp, nf, add, inst, ce, pmz)
                va_ent.append((1.0 - _entropy_jsd_loss(pred, tgt)).cpu().numpy())
                va_cos.append(F.cosine_similarity((pred.float().clamp(min=0.0) + 1e-6).sqrt(), (tgt + 1e-6).sqrt(), dim=-1).cpu().numpy())
        m_ent = float(np.concatenate(va_ent).mean())
        m_cos = float(np.concatenate(va_cos).mean())
        dt_ep = time.time() - t_ep
        eta_m = (args.epochs - ep) * dt_ep / 60.0
        print(
            f"[pos-v3] Ep {ep:2d}/{args.epochs} ({dt_ep:.1f}s, {n_st/dt_ep:.1f} st/s, ETA={eta_m:.1f}m) "
            f"| tr_loss={tr_loss/max(n_st,1):.4f} | val_ent_sim={m_ent:.4f} | val_cos50={m_cos:.4f}",
            flush=True,
        )
        if m_ent > best_val:
            best_val = m_ent
            torch.save(
                {
                    "state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                    "model_kwargs": model_kwargs,
                    "epoch": ep,
                    "val_ent_sim": m_ent,
                    "val_cos50": m_cos,
                    "pos_mode": True,
                },
                out_dir / "pos_glacier_v3_ext_ema.pt",
            )
        net.load_state_dict(orig_sd)

    print(f"[pos-v3] DONE in {(time.time()-t_start)/60.0:.1f}m! Best val_ent_sim={best_val:.4f} -> {out_dir / 'pos_glacier_v3_ext_ema.pt'}", flush=True)


if __name__ == "__main__":
    main()
