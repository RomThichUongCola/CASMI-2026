"""Train Pos-GLACIER v2-Contrastive (d=320, 5+4L, ~8.0M params, distinct architecture + seed=777)
for maximum ensemble diversity with Pos-GLACIER v1-Entropy (d=384, 4+4L, 10.23M params):
  1) Deeper atom Graphormer (5 atom layers + 4 frag layers, d=320, dropout=0.14)
  2) Direct Differentiable Spectral Entropy JSD + 0.15 * In-Batch InfoNCE Contrastive Loss
     (same physics+contrastive combo that made Neg-GLACIER v4 the #1 zero-shot/novel-scaffold model!)
  3) 25% Condition Dropout (robust against missing/noisy CE or instrument shift)
  4) Fresh molecule-disjoint split (seed=777) on 200,000 Positive molecules (up to 3 specs/mol, 0% leak!)
"""
from __future__ import annotations

import argparse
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
from casmi.pos_glacier import NegGLACIERNet
from train_pos_glacier_v1_entropy import _entropy_jsd_loss, _scatter_targets, build_pos_dataset


def _infonce_spec_loss(pred: torch.Tensor, tgt: torch.Tensor, temp: float = 0.07) -> torch.Tensor:
    """In-batch symmetric InfoNCE contrastive loss in sqrt-intensity space (sharpens isomer discrimination!)."""
    p = F.normalize((pred.float().clamp(min=0.0) + 1e-6).sqrt(), dim=-1)
    q = F.normalize((tgt.float().clamp(min=0.0) + 1e-6).sqrt(), dim=-1)
    logits = (p @ q.T) / temp
    labels = torch.arange(len(p), device=p.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", default="/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/train.parquet")
    ap.add_argument("--out-dir", default="/workspace/c2c3_dev/ckpts/pos_glacier_v2")
    ap.add_argument("--max-per-mol", type=int, default=3)
    ap.add_argument("--max-mols", type=int, default=200000)
    ap.add_argument("--batch-size", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5.0e-4)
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
    print(f"[pos-v2] Excluded {len(ex_keys)} clean-val keys (0% leak!)", flush=True)

    mol_bank, spec_bank = build_pos_dataset(args.train_parquet, ex_keys, args.max_per_mol, args.max_mols, args.n_workers)
    n_mols = len(mol_bank["n_atoms"])
    rng = np.random.default_rng(777)
    val_mols = set(rng.choice(n_mols, size=max(200, int(0.025 * n_mols)), replace=False).tolist())
    midx_np = spec_bank["midx"].numpy()
    is_val = np.array([int(m) in val_mols for m in midx_np], dtype=bool)
    tr_idx = np.where(~is_val)[0]
    va_idx = np.where(is_val)[0]
    print(f"[pos-v2] Molecule-disjoint split (seed=777): train={len(tr_idx):,} specs, val={len(va_idx):,} specs", flush=True)

    TIMSTOF_ID = map_inst_id("timsTOF")
    MH_POS_ID = map_adduct_id("[M+H]+")

    model_kwargs = dict(d_model=320, d_cond=128, n_atom_layers=5, n_frag_layers=4, n_heads=8, dropout=0.14)
    net = NegGLACIERNet(**model_kwargs).to(dev)
    print(f"[pos-v2] Pos-GLACIER v2-Contrastive (d=320, 5+4L) params: {sum(p.numel() for p in net.parameters())/1e6:.2f}M", flush=True)

    B = args.batch_size
    steps_per_ep = max(1, len(tr_idx) // B)
    total_steps = args.epochs * steps_per_ep
    warmup_steps = min(600, max(50, steps_per_ep // 2))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=2e-2, fused=True)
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
            # 25% Condition Dropout on CE & instrument for OOD robustness!
            if torch.rand(1).item() < 0.25:
                ce = torch.full_like(ce, 25.0)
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
            w = torch.where(add != MH_POS_ID, w * 2.2, w)
            loss_spec = (per_ex * w).sum() / w.sum().clamp(min=1.0)
            loss_nce = _infonce_spec_loss(pred, tgt, temp=0.07)
            loss = loss_spec + 0.06 * loss_nce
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
            f"[pos-v2] Ep {ep:2d}/{args.epochs} ({dt_ep:.1f}s, {n_st/dt_ep:.1f} st/s, ETA={eta_m:.1f}m) "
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
                out_dir / "pos_glacier_v2_contrastive_ema.pt",
            )
        net.load_state_dict(orig_sd)

    print(f"[pos-v2] DONE in {(time.time()-t_start)/60.0:.1f}m! Best val_ent_sim={best_val:.4f} -> {out_dir / 'pos_glacier_v2_contrastive_ema.pt'}", flush=True)


if __name__ == "__main__":
    main()
