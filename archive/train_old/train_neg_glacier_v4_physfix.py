"""Train Neg-GLACIER v4-PhysFix-Contrastive (d=320, 4+4L, ~7.5M params, 10 epochs ~50m)
specifically engineered to fix all 4 weaknesses exposed by the 5-Tier Generalization Benchmark:
  1) Adduct-Aware Physical NL Channels (`adduct_aware_nl=True`): adds intact [M-H]- and
     exact neutral losses directly from `prec_mz` (prec_mz - HCl, prec_mz - CH2O2, etc.)
     to fix [M+Cl]- and [M+FA-H]-!
  2) In-Batch Contrastive Spectral-Retrieval Loss (`0.15 * symmetric InfoNCE`, tau=0.07,
     masking same-molecule pairs) -> directly optimizes isomer discrimination (MRR/Hit@1)!
  3) Condition Dropout (25% drop inst_id -> unknown + CE jitter +-10 eV) -> cross-instrument
     generalization on Tier 4 External Zero-Shot (Orbitrap / QTOF / unknown CE)!
  4) Novel-Scaffold Regularization: inverse-sqrt per-molecule frequency weighting +
     stronger dropout=0.18 & weight_decay=3e-2 + fresh split (seed=777)!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/workspace/c2c3_dev")
sys.path.insert(0, "/workspace/c2c3_dev/runtime")

from casmi.mol2spec import map_adduct_id, map_inst_id
from casmi.neg_glacier import NegGLACIERNet
from train_neg_glacier_v2_ext import _scatter_targets, build_combined_neg_dataset


def _entropy_jsd_loss(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    eps = 1e-6
    p = pred.float().clamp(min=0.0)
    q = tgt.float().clamp(min=0.0)
    p = p / p.sum(dim=-1, keepdim=True).clamp(min=eps)
    q = q / q.sum(dim=-1, keepdim=True).clamp(min=eps)
    m = 0.5 * (p + q)
    kl_pm = (p * (torch.log(p + eps) - torch.log(m + eps))).sum(dim=-1)
    kl_qm = (q * (torch.log(q + eps) - torch.log(m + eps))).sum(dim=-1)
    jsd = 0.5 * (kl_pm + kl_qm)
    return (jsd / math.log(2.0)).clamp(min=0.0, max=1.0)


def _inbatch_infonce_loss(pred: torch.Tensor, tgt: torch.Tensor, midx: torch.Tensor, tau: float = 0.07) -> torch.Tensor:
    """Symmetric in-batch InfoNCE loss masking out same-molecule false negatives."""
    p = F.normalize(pred.float(), p=2, dim=-1, eps=1e-6)
    t = F.normalize(tgt.float(), p=2, dim=-1, eps=1e-6)
    logits = (p @ t.T) / tau  # (B, B)
    B = logits.shape[0]
    eye = torch.eye(B, dtype=torch.bool, device=logits.device)
    same_mol = (midx.unsqueeze(1) == midx.unsqueeze(0)) & (~eye)
    logits_m = logits.masked_fill(same_mol, -1e4)
    labels = torch.arange(B, device=logits.device)
    loss_p2t = F.cross_entropy(logits_m, labels, reduction="none")
    loss_t2p = F.cross_entropy(logits_m.T, labels, reduction="none")
    # Scale by 1 / log(B) so magnitude is O(0.3-1.0) comparable to JSD/cosine
    return 0.5 * (loss_p2t + loss_t2p) / math.log(max(2, B))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", required=True)
    ap.add_argument("--msnlib-dir", default="/workspace/ext_neg_data/msnlib")
    ap.add_argument("--massbank-parquet", default="/kaggle/input/casmi-2026-spectral-library-massbankharmonized/spectra.parquet")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-per-mol", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=5.5e-4)
    ap.add_argument("--n-workers", type=int, default=14)
    ap.add_argument("--save-name", default="neg_glacier_v4_physfix_ema.pt")
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")

    ex_keys: set[str] = set()
    gt_p = Path("/kaggle/input/casmi26-offline-pipeline-val/ground_truth.parquet")
    if gt_p.exists():
        ex_keys.update(pd.read_parquet(gt_p)["inchikey14"].astype(str).str[:14])
    print(f"[neg-v4] Excluded {len(ex_keys)} clean-val keys (0% leak!)", flush=True)

    mol_bank, spec_bank = build_combined_neg_dataset(
        args.train_parquet, Path(args.msnlib_dir), Path(args.massbank_parquet),
        ex_keys, args.max_per_mol, args.n_workers, adduct_aware_nl=True,
    )

    n_mols = len(mol_bank["n_atoms"])
    rng = np.random.default_rng(777)
    val_mols = set(rng.choice(n_mols, size=max(100, int(0.03 * n_mols)), replace=False).tolist())
    midx_np = spec_bank["midx"].numpy()
    is_val = np.array([int(m) in val_mols for m in midx_np], dtype=bool)
    tr_idx = np.where(~is_val)[0]
    va_idx = np.where(is_val)[0]
    print(f"[neg-v4] Molecule-disjoint split (seed=777): train={len(tr_idx):,} specs, val={len(va_idx):,} specs", flush=True)

    # Inverse-sqrt per-molecule frequency weight (gives rare/novel scaffolds equal voice!)
    mol_counts = np.bincount(midx_np[tr_idx], minlength=n_mols).astype(np.float32)
    inv_sqrt_w = torch.from_numpy(np.clip(1.0 / np.sqrt(np.maximum(mol_counts, 1.0)), 0.4, 1.5))

    TIMSTOF_ID = map_inst_id("timsTOF")
    UNKNOWN_INST_ID = map_inst_id("unknown")
    MH_NEG_ID = map_adduct_id("[M-H]-")
    print(
        f"[neg-v4] Weighting: TIMSTOF_ID={TIMSTOF_ID} (1.3x), non-[M-H]- (id!={MH_NEG_ID}, 2.2x), "
        f"CondDrop=0.25 (unk={UNKNOWN_INST_ID}), InvSqrtMolFreq=ON, AdductAwareNL=True",
        flush=True,
    )

    model_kwargs = dict(d_model=320, d_cond=128, n_atom_layers=4, n_frag_layers=4, n_heads=8, dropout=0.18)
    net = NegGLACIERNet(**model_kwargs).to(dev)
    print(f"[neg-v4] NegGLACIERNet v4-PhysFix-Contrastive (d=320, 4+4L) params: {sum(p.numel() for p in net.parameters())/1e6:.2f}M", flush=True)

    B = args.batch_size
    steps_per_ep = max(1, len(tr_idx) // B)
    total_steps = args.epochs * steps_per_ep
    warmup_steps = min(500, max(50, steps_per_ep // 2))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=3.0e-2, fused=True)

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
            mi.to(dev, non_blocking=True),
            inv_sqrt_w[mi].to(dev, non_blocking=True),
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
        cos_l, ent_l = [], []
        for st in range(0, len(va_idx), B):
            ch_i = va_idx[st : st + B]
            mi, mw, az, af, bm, na, fb, fp, nf, add, inst, ce, pmz, ch, si = fetch(ch_i)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(az, af, bm, na, fb, fp, nf, add, inst, ce, pmz)
            t1, _ = _scatter_targets(ch, si)
            cos_l.append((pred.float() * t1).sum(dim=-1).cpu().numpy())
            ent_l.append((1.0 - _entropy_jsd_loss(pred, t1)).cpu().numpy())
        return float(np.mean(np.concatenate(cos_l))), float(np.mean(np.concatenate(ent_l)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ent = -1.0
    history = []

    for ep in range(1, args.epochs + 1):
        net.train()
        t_ep = time.time()
        perm = rng.permutation(tr_idx)
        losses = []
        for s_i in range(steps_per_ep):
            ch_i = perm[s_i * B : (s_i + 1) * B]
            mi, mw, az, af, bm, na, fb, fp, nf, add, inst, ce, pmz, ch, si = fetch(ch_i)

            # Condition Dropout (25% drop inst_id -> unknown + CE jitter +-10 eV)
            drop_mask = torch.rand_like(ce) < 0.25
            inst_in = torch.where(drop_mask, torch.full_like(inst, UNKNOWN_INST_ID), inst)
            ce_jitter = (torch.rand_like(ce) * 20.0 - 10.0) * drop_mask.float()
            ce_in = (ce + ce_jitter).clamp(min=5.0, max=100.0)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(az, af, bm, na, fb, fp, nf, add, inst_in, ce_in, pmz)
            t1, t2 = _scatter_targets(ch, si)
            p2 = F.normalize(torch.sqrt(pred.float().clamp(min=1e-5)), p=2, dim=-1, eps=1e-6)
            jsd_l = _entropy_jsd_loss(pred, t1)
            cos1_l = 1.0 - (pred.float() * t1).sum(dim=-1)
            cos2_l = 1.0 - (p2 * t2).sum(dim=-1)
            nce_l = _inbatch_infonce_loss(pred, t1, mi, tau=0.07)
            sample_loss = 0.45 * jsd_l + 0.25 * cos1_l + 0.15 * cos2_l + 0.15 * nce_l

            w = mw * torch.where(inst == TIMSTOF_ID, 1.3, 1.0) * torch.where(add != MH_NEG_ID, 2.2, 1.0)
            loss = (sample_loss * w).sum() / w.sum().clamp(min=1e-6)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep={ep} step={s_i}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                cur_sd = net.state_dict()
                torch._foreach_lerp_(ema_vals, [cur_sd[k].detach().float() for k in ema_keys], 0.015)
                losses.append(float(loss.item()))

        orig_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
        net.load_state_dict({k: v.to(orig_sd[k].dtype) for k, v in ema_sd.items()}, strict=True)
        v_cos, v_ent = eval_val(net)
        dt = time.time() - t_ep
        eta_m = dt * (args.epochs - ep) / 60.0
        print(
            f"[neg-v4] Ep {ep:2d}/{args.epochs} ({dt:.1f}s, {len(tr_idx)/dt:.0f} spec/s, ETA={eta_m:.1f}m) | "
            f"loss={np.mean(losses):.4f} | val_exact_cos={v_cos:.5f} | val_ent_sim={v_ent:.5f}",
            flush=True,
        )
        history.append({
            "epoch": ep,
            "loss": round(float(np.mean(losses)), 4),
            "sec": round(dt, 1),
            "val_exact_cos": round(v_cos, 5),
            "val_ent_sim": round(v_ent, 5),
        })
        (out_dir / "progress.json").write_text(json.dumps(history, indent=2))
        if v_ent >= best_ent:
            best_ent = v_ent
            torch.save({
                "state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                "model_kwargs": model_kwargs,
                "adduct_aware_nl": True,
                "epoch": ep,
                "val_exact_cos": v_cos,
                "val_ent_sim": v_ent,
            }, out_dir / args.save_name)
        net.load_state_dict(orig_sd, strict=True)

    print(f"[neg-v4] DONE! Best val_ent_sim={best_ent:.5f} saved to {out_dir / args.save_name}", flush=True)


if __name__ == "__main__":
    main()
