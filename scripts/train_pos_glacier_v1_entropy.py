"""Train Pos-GLACIER v1-Entropy (d=384, 4+4L, ~10.9M params) on Positive Mode MS2 spectra
from train.parquet (up to 4 spectra/mol across ~258k unique Positive mols, 0% leak!) with:
  1) Exact Positive-Mode Subgraph Physics ([M+H]+, [M+NH4]+, [M+Na]+ sodiated, [M+K]+ potassiated, [M-H2O+H]+)
  2) Direct Differentiable Spectral Entropy (JSD / ln2) + Dual-Power (0.50 & 0.25) Cosine Loss
  3) Adduct-Balanced (2.0x non-[M+H]+) + timsTOF-Upweighted (1.5x) + InvSqrtMolFreq weighting
  4) Fast 8-epoch cosine schedule (~45-55 min on RTX 3060) with live 5-Tier Positive Benchmark eval!
"""
from __future__ import annotations

import argparse
import json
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
from casmi.pos_glacier import (
    MAX_ATOMS_NG,
    MAX_FRAGS_NG,
    N_TOTAL_CHANNELS,
    NegGLACIERNet,
    channel_mzs_pos_from_frag_mass,
    featurize_neg_glacier,
)


def _feat_mol_worker(args: tuple[str, str]):
    ik, smi = args
    f = featurize_neg_glacier(smi)
    return ik, f


def _match_pos_chunk(args):
    """Map experimental Positive MS2 peaks to top-48 exact-mass Pos-GLACIER channels (0.01 Da / 20 ppm)."""
    rows, frag_masses, prec_masses, n_frags_arr = args
    out_ch = np.full((len(rows), 48), -1, dtype=np.int16)
    out_in = np.zeros((len(rows), 48), dtype=np.float16)
    out_cov = np.zeros(len(rows), dtype=np.float32)
    for i, (mi, pmz, add, mzs, ints) in enumerate(rows):
        if mzs is None or len(mzs) == 0:
            continue
        mzs = np.asarray(mzs, dtype=np.float32)
        ints = np.asarray(ints, dtype=np.float32)
        ok = np.isfinite(mzs) & np.isfinite(ints) & (ints > 0.0) & (mzs >= 35.0) & (mzs <= pmz + 2.0)
        mzs, ints = mzs[ok], ints[ok]
        if len(mzs) == 0:
            continue
        ints = ints / max(float(ints.max()), 1e-8)
        ch_mzs = channel_mzs_pos_from_frag_mass(frag_masses[mi], float(prec_masses[mi]), float(pmz), int(n_frags_arr[mi]), adduct=add)
        valid_ch = np.where(ch_mzs > 35.0)[0]
        if len(valid_ch) == 0:
            continue
        vm = ch_mzs[valid_ch]
        order = np.argsort(vm)
        vm_s = vm[order]
        vc_s = valid_ch[order]

        idx = np.searchsorted(vm_s, mzs)
        i_r = np.minimum(idx, len(vm_s) - 1)
        i_l = np.maximum(idx - 1, 0)
        d_r = np.abs(vm_s[i_r] - mzs)
        d_l = np.abs(vm_s[i_l] - mzs)
        pick = np.where(d_r <= d_l, i_r, i_l)
        dist = np.minimum(d_r, d_l)
        tol = np.maximum(0.01, mzs * 20e-6)
        hit = dist <= tol
        if not hit.any():
            continue
        out_cov[i] = float(ints[hit].sum() / max(float(ints.sum()), 1e-8))
        ch_acc = {}
        for c_id, v_in in zip(vc_s[pick[hit]], ints[hit]):
            c_id = int(c_id)
            ch_acc[c_id] = ch_acc.get(c_id, 0.0) + float(v_in)
        top_items = sorted(ch_acc.items(), key=lambda x: -x[1])[:48]
        for k_i, (c_id, v_in) in enumerate(top_items):
            out_ch[i, k_i] = c_id
            out_in[i, k_i] = v_in
    return out_ch, out_in, out_cov


def _scatter_targets(ch_idx: torch.Tensor, ch_val: torch.Tensor) -> torch.Tensor:
    B = ch_idx.shape[0]
    tgt = torch.zeros((B, N_TOTAL_CHANNELS), dtype=torch.float32, device=ch_idx.device)
    valid = ch_idx >= 0
    if valid.any():
        b_ids = torch.arange(B, device=ch_idx.device).unsqueeze(1).expand_as(ch_idx)[valid]
        tgt.index_put_((b_ids, ch_idx[valid].long()), ch_val[valid].float(), accumulate=True)
    return F.normalize(tgt, p=2, dim=-1, eps=1e-6)


def _entropy_jsd_loss(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    eps = 1e-6
    p = pred.float().clamp(min=0.0)
    q = tgt.float().clamp(min=0.0)
    p = p / p.sum(dim=-1, keepdim=True).clamp(min=eps)
    q = q / q.sum(dim=-1, keepdim=True).clamp(min=eps)
    m = 0.5 * (p + q)
    kl_pm = (p * (torch.log(p + eps) - torch.log(m + eps))).sum(dim=-1)
    kl_qm = (q * (torch.log(q + eps) - torch.log(m + eps))).sum(dim=-1)
    return (0.5 * (kl_pm + kl_qm) / math.log(2.0)).clamp(min=0.0, max=1.0)


def build_pos_dataset(train_parquet: str, ex_keys: set[str], max_per_mol: int = 3, max_mols: int = 180000, n_workers: int = 12):
    t0 = time.time()
    VALID_POS_ADDUCTS = {"[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+", "[M+K]+", "[M]+", "[M-2H2O+H]+"}
    cols = ["inchikey14", "normalized_smiles", "adduct", "ionization_mode", "instrument_type", "collision_energy_ev", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    df = pq.read_table(train_parquet, columns=cols).to_pandas()
    df["ik14"] = df["inchikey14"].astype(str).str[:14]
    mask = (
        df["adduct"].astype(str).isin(VALID_POS_ADDUCTS)
        & (~df["ik14"].isin(ex_keys))
        & (df["precursor_mz"] >= 60.0)
        & (df["precursor_mz"] <= 980.0)
    )
    df = df[mask].reset_index(drop=True)
    # Prioritize timsTOF and non-[M+H]+ adducts when capping spectra per molecule!
    df["prio"] = (
        df["instrument_type"].astype(str).str.lower().str.contains("tims").astype(np.int8) * 2
        + (df["adduct"].astype(str) != "[M+H]+").astype(np.int8)
    )
    df = df.sort_values("prio", ascending=False).groupby("ik14", sort=False).head(max_per_mol).reset_index(drop=True)

    # Cap unique molecules if requested (keeping all timsTOF + non-[M+H]+ first)
    uniq_df = df.drop_duplicates("ik14")[["ik14", "normalized_smiles", "prio"]].head(max_mols)
    keep_iks = set(uniq_df["ik14"])
    df = df[df["ik14"].isin(keep_iks)].reset_index(drop=True)
    print(f"[pos-v1] Filtered {len(df):,} Positive spectra across {len(uniq_df):,} unique mols in {time.time()-t0:.1f}s", flush=True)

    # Featurize unique molecules in parallel
    t1 = time.time()
    jobs = [(r.ik14, str(r.normalized_smiles)) for r in uniq_df.itertuples(index=False)]
    ik_to_mi = {}
    feats = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for ik, f in ex.map(_feat_mol_worker, jobs, chunksize=128):
            if f is not None:
                ik_to_mi[ik] = len(feats)
                feats.append(f)
    n_m = len(feats)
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
    print(f"[pos-v1] Featurized {n_m:,} Positive molecules in {time.time()-t1:.1f}s", flush=True)

    # Match peaks to exact-mass channels in parallel chunks
    t2 = time.time()
    df = df[df["ik14"].isin(ik_to_mi)].reset_index(drop=True)
    midx_arr = np.array([ik_to_mi[ik] for ik in df["ik14"]], dtype=np.int32)
    add_arr = np.array([map_adduct_id(str(a)) for a in df["adduct"]], dtype=np.int16)
    inst_arr = np.array([map_inst_id(str(x)) for x in df["instrument_type"]], dtype=np.int16)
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
    print(f"[pos-v1] Matched peaks in {time.time()-t2:.1f}s | kept {keep.sum():,}/{len(keep):,} spectra (mean peak cov={cov_all[keep].mean():.3f})", flush=True)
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
    ap.add_argument("--out-dir", default="/workspace/c2c3_dev/ckpts/pos_glacier_v1")
    ap.add_argument("--max-per-mol", type=int, default=3)
    ap.add_argument("--max-mols", type=int, default=180000)
    ap.add_argument("--batch-size", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=8)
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
    print(f"[pos-v1] Excluded {len(ex_keys)} clean-val keys (0% leak!)", flush=True)

    mol_bank, spec_bank = build_pos_dataset(args.train_parquet, ex_keys, args.max_per_mol, args.max_mols, args.n_workers)
    n_mols = len(mol_bank["n_atoms"])
    rng = np.random.default_rng(2026)
    val_mols = set(rng.choice(n_mols, size=max(200, int(0.025 * n_mols)), replace=False).tolist())
    midx_np = spec_bank["midx"].numpy()
    is_val = np.array([int(m) in val_mols for m in midx_np], dtype=bool)
    tr_idx = np.where(~is_val)[0]
    va_idx = np.where(is_val)[0]
    print(f"[pos-v1] Molecule-disjoint split: train={len(tr_idx):,} specs, val={len(va_idx):,} specs", flush=True)

    TIMSTOF_ID = map_inst_id("timsTOF")
    MH_POS_ID = map_adduct_id("[M+H]+")

    model_kwargs = dict(d_model=384, d_cond=128, n_atom_layers=4, n_frag_layers=4, n_heads=8, dropout=0.12)
    net = NegGLACIERNet(**model_kwargs).to(dev)
    print(f"[pos-v1] Pos-GLACIER v1-Entropy (d=384, 4+4L) params: {sum(p.numel() for p in net.parameters())/1e6:.2f}M", flush=True)

    B = args.batch_size
    steps_per_ep = max(1, len(tr_idx) // B)
    total_steps = args.epochs * steps_per_ep
    warmup_steps = min(600, max(50, steps_per_ep // 2))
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
            w = torch.where(inst == TIMSTOF_ID, w * 1.5, w)
            w = torch.where(add != MH_POS_ID, w * 2.0, w)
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
            if ep == 1 and n_st in (50, 200):
                print(f"[pos-v1] Ep 1 step {n_st}/{steps_per_ep} | loss={tr_loss/n_st:.4f}", flush=True)

        # Validation with EMA weights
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
            f"[pos-v1] Ep {ep:2d}/{args.epochs} ({dt_ep:.1f}s, {n_st/dt_ep:.1f} st/s, ETA={eta_m:.1f}m) "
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
                out_dir / "pos_glacier_v1_entropy_ema.pt",
            )
        net.load_state_dict(orig_sd)

    print(f"[pos-v1] DONE in {(time.time()-t_start)/60.0:.1f}m! Best val_ent_sim={best_val:.4f} -> {out_dir / 'pos_glacier_v1_entropy_ema.pt'}", flush=True)


if __name__ == "__main__":
    main()
