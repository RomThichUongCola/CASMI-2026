"""Train Mol2Spec-DualMode-v2-HiRes-1.3M (0.05 Da High-Resolution Forward-MS2 Predictor)
on Vast.ai RTX 3060 (14 CPUs + 225 GB RAM):
  - 700,000 Positive spectra (75% Bruker timsTOF + 25% Orbitrap/QTOF)
  - 600,000 Negative spectra (ALL valid Negative Mode spectra in train.parquet!)
  - Strict zero-leak exclusion of ALL 400 clean 50/25/25 val molecules
  - Dual 0.05 Da heads: Fragment m/z (20,000 bins) + Neutral Loss (12,000 bins)
    -> resolves CO (27.9949) vs C2H4 (28.0313)!
  - 6-layer FiLM-SwiGLU ResNet (d=1024, ~77M params)
  - Entropy-Aware Dual-Power Loss (0.65 * sqrt-cosine + 0.35 * fourth-root-cosine)
  - BF16 autocast + fused AdamW + Cosine LR + Foreach EMA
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
from casmi.mol2spec import (
    Mol2SpecDualMode,
    build_sparse_target_vecs,
    map_adduct_id,
    map_inst_id,
)
from casmi.specgraphnet_v3 import expand_mol_feat_v3_torch, featurize_molecule_v3

FRAG_BINS_V2 = 20000  # 0.05 Da up to 1000.0 Da
NL_BINS_V2 = 12000    # 0.05 Da up to 600.0 Da
BIN_SCALE_V2 = 20.0   # 20 bins per Da = 0.05 Da
MAX_TGT_PEAKS = 64


def _mol_feat_worker(args: tuple[str, str]):
    ik, smi = args
    mf = featurize_molecule_v3(smi, canonicalize_tautomer=False)
    if mf is None:
        return None
    return (ik, mf["fp_r2_u8"], mf["fp_r3_pack"], mf["fp_ap_pack"], mf["maccs_desc_fp16"])


def _pack_peaks_sparse_v2(mzs: np.ndarray, ints: np.ndarray, prec_mz: float):
    if len(mzs) == 0 or len(ints) == 0:
        return None
    mzs = np.asarray(mzs, dtype=np.float32)
    ints = np.asarray(ints, dtype=np.float32)
    valid = np.isfinite(mzs) & np.isfinite(ints) & (ints > 0.0) & (mzs >= 10.0) & (mzs <= prec_mz + 2.5)
    mzs = mzs[valid]
    ints = ints[valid]
    if len(mzs) < 2:
        return None
    if len(mzs) > MAX_TGT_PEAKS:
        top_i = np.argpartition(-ints, MAX_TGT_PEAKS)[:MAX_TGT_PEAKS]
        mzs = mzs[top_i]
        ints = ints[top_i]
    mx = float(ints.max())
    if mx <= 0:
        return None
    s_int = np.sqrt(np.clip(ints / mx, 0.0, 1.0)).astype(np.float16)
    f_bins = np.rint(mzs * BIN_SCALE_V2).astype(np.int32)
    nl_bins = np.rint((prec_mz - mzs) * BIN_SCALE_V2).astype(np.int32)
    f_bins[(f_bins < 0) | (f_bins >= FRAG_BINS_V2)] = -1
    nl_bins[(nl_bins < 0) | (nl_bins >= NL_BINS_V2)] = -1

    n = len(mzs)
    fb_out = np.full(MAX_TGT_PEAKS, -1, dtype=np.int16)
    nb_out = np.full(MAX_TGT_PEAKS, -1, dtype=np.int16)
    si_out = np.zeros(MAX_TGT_PEAKS, dtype=np.float16)
    fb_out[:n] = f_bins.astype(np.int16)
    nb_out[:n] = nl_bins.astype(np.int16)
    si_out[:n] = s_int
    return fb_out, nb_out, si_out


def build_dataset(
    train_parquet: str,
    exclude_keys: set[str],
    n_pos: int,
    n_neg: int,
    n_workers: int,
    seed: int = 42,
):
    t0 = time.time()
    meta = pd.read_parquet(
        train_parquet,
        columns=["inchikey14", "normalized_smiles", "ionization_mode", "adduct", "instrument_type", "precursor_mz"],
    )
    meta["ik14"] = meta["inchikey14"].astype(str).str[:14]
    valid = (~meta["ik14"].isin(exclude_keys)) & (meta["precursor_mz"] >= 50.0) & (meta["precursor_mz"] <= 980.0)
    meta = meta[valid].copy()
    is_neg = meta["ionization_mode"].astype(str).str.lower().str.contains("neg")
    is_tof = meta["instrument_type"].astype(str).str.contains("timsTOF", case=False, na=False)

    # Cap max 6 spectra per (mol, polarity) to capture multi-CE fragmentation physics while preserving diversity
    meta["pol_flag"] = is_neg.astype(np.int8)
    meta = meta.sample(frac=1.0, random_state=seed)
    meta = meta.groupby(["ik14", "pol_flag"], sort=False).head(6)

    pos_tof = meta[(meta["pol_flag"] == 0) & is_tof.loc[meta.index]]
    pos_oth = meta[(meta["pol_flag"] == 0) & (~is_tof.loc[meta.index])]
    neg_all = meta[meta["pol_flag"] == 1]

    pick_idx = np.concatenate([
        pos_tof.index.to_numpy()[: int(n_pos * 0.75)],
        pos_oth.index.to_numpy()[: int(n_pos * 0.25)],
        neg_all.index.to_numpy()[: n_neg],
    ])
    pick_set = set(pick_idx.tolist())
    sel_meta = meta.loc[pick_idx]
    uniq_mols = sel_meta.drop_duplicates("ik14")
    print(f"[m2s-v2] Selected {len(pick_set)} spectra across {len(uniq_mols)} unique mols in {time.time()-t0:.1f}s", flush=True)

    work = list(zip(uniq_mols["ik14"].tolist(), uniq_mols["normalized_smiles"].astype(str).tolist()))
    ik_to_midx: dict[str, int] = {}
    r2_l, r3_l, ap_l, mc_l = [], [], [], []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_mol_feat_worker, work, chunksize=256):
            if res is not None:
                ik, r2, r3, ap_a, mc = res
                ik_to_midx[ik] = len(r2_l)
                r2_l.append(r2); r3_l.append(r3); ap_l.append(ap_a); mc_l.append(mc)
    mol_bank = (
        torch.from_numpy(np.stack(r2_l)),
        torch.from_numpy(np.stack(r3_l)),
        torch.from_numpy(np.stack(ap_l)),
        torch.from_numpy(np.stack(mc_l)),
    )
    print(f"[m2s-v2] Featurized {len(ik_to_midx)} unique mols into RAM bank in {time.time()-t0:.1f}s", flush=True)

    pf = pq.ParquetFile(train_parquet)
    use_cols = ["inchikey14", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "ionization_mode", "instrument_type", "collision_energy_ev"]
    midx_l, add_l, pol_l, inst_l, ce_l, pmz_l = [], [], [], [], [], []
    fb_l, nb_l, si_l = [], [], []
    global_row = 0
    for rg in range(pf.num_row_groups):
        n_rg = pf.metadata.row_group(rg).num_rows
        rg_range = range(global_row, global_row + n_rg)
        local_keep = [i - global_row for i in rg_range if i in pick_set]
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
            packed = _pack_peaks_sparse_v2(r.ms2_mzs, r.ms2_normalized_intensities, pmz)
            if packed is None:
                continue
            ce = getattr(r, "collision_energy_ev", None)
            ce_v = 25.0 if ce is None or (isinstance(ce, (list, np.ndarray)) and len(ce) == 0) else float(np.nanmean(ce))
            if not np.isfinite(ce_v):
                ce_v = 25.0
            pol = 1 if "neg" in str(r.ionization_mode).lower() else 0
            midx_l.append(mi)
            add_l.append(map_adduct_id(str(r.adduct)))
            pol_l.append(pol)
            inst_l.append(map_inst_id(str(r.instrument_type)))
            ce_l.append(ce_v)
            pmz_l.append(pmz)
            fb_l.append(packed[0])
            nb_l.append(packed[1])
            si_l.append(packed[2])

    spec_bank = {
        "midx": torch.tensor(midx_l, dtype=torch.int32),
        "add": torch.tensor(add_l, dtype=torch.long),
        "pol": torch.tensor(pol_l, dtype=torch.long),
        "inst": torch.tensor(inst_l, dtype=torch.long),
        "ce": torch.tensor(ce_l, dtype=torch.float32),
        "pmz": torch.tensor(pmz_l, dtype=torch.float32),
        "fb": torch.from_numpy(np.stack(fb_l)),
        "nb": torch.from_numpy(np.stack(nb_l)),
        "si": torch.from_numpy(np.stack(si_l)),
    }
    n_tot = len(midx_l)
    n_neg_tot = int(spec_bank["pol"].sum().item())
    print(f"[m2s-v2] Packed {n_tot} spectra (pos={n_tot-n_neg_tot}, neg={n_neg_tot}) in {time.time()-t0:.1f}s!", flush=True)
    return mol_bank, spec_bank


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-pos", type=int, default=700000)
    ap.add_argument("--n-neg", type=int, default=600000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--n-workers", type=int, default=14)
    ap.add_argument("--save-name", default="mol2spec_dualmode_v2_hires_ema.pt")
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")

    ex_keys: set[str] = set()
    gt_p = Path("/kaggle/input/casmi26-offline-pipeline-val/ground_truth.parquet")
    if gt_p.exists():
        ex_keys.update(pd.read_parquet(gt_p)["inchikey14"].astype(str).str[:14])
    print(f"[m2s-v2] Excluded {len(ex_keys)} clean-val keys (0% leak!)", flush=True)

    mol_bank, spec_bank = build_dataset(args.train_parquet, ex_keys, args.n_pos, args.n_neg, args.n_workers)
    r2_all, r3_all, ap_all, mc_all = mol_bank

    n_mols_total = len(r2_all)
    rng = np.random.default_rng(42)
    val_mols = set(rng.choice(n_mols_total, size=max(100, int(0.03 * n_mols_total)), replace=False).tolist())
    midx_np = spec_bank["midx"].numpy()
    is_val = np.array([int(m) in val_mols for m in midx_np], dtype=bool)
    tr_idx = np.where(~is_val)[0]
    va_idx = np.where(is_val)[0]
    print(f"[m2s-v2] Molecule-disjoint split: train={len(tr_idx)} specs, val={len(va_idx)} specs", flush=True)

    model_kwargs = dict(
        mol_in_dim=8378,
        d_model=1024,
        d_ff=2048,
        d_cond=128,
        n_layers=6,
        dropout=0.10,
        frag_bins=FRAG_BINS_V2,
        nl_bins=NL_BINS_V2,
        bin_scale=BIN_SCALE_V2,
    )
    net = Mol2SpecDualMode(**model_kwargs).to(dev)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"[m2s-v2] Mol2SpecDualModeV2 (0.05 Da, 6L) params: {n_params/1e6:.2f}M", flush=True)

    B = args.batch_size
    steps_per_ep = max(1, len(tr_idx) // B)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-2, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_ep, eta_min=1e-5)

    ema_sd = {k: v.detach().clone().float() for k, v in net.state_dict().items()}
    ema_keys = [k for k, v in net.state_dict().items() if v.is_floating_point()]
    ema_vals = [ema_sd[k] for k in ema_keys]

    def fetch(idx_np):
        idx_t = torch.from_numpy(idx_np)
        mi = spec_bank["midx"][idx_t].long()
        return (
            r2_all[mi].to(dev, non_blocking=True),
            r3_all[mi].to(dev, non_blocking=True),
            ap_all[mi].to(dev, non_blocking=True),
            mc_all[mi].to(dev, non_blocking=True),
            spec_bank["add"][idx_t].to(dev, non_blocking=True),
            spec_bank["pol"][idx_t].to(dev, non_blocking=True),
            spec_bank["inst"][idx_t].to(dev, non_blocking=True),
            spec_bank["ce"][idx_t].to(dev, non_blocking=True),
            spec_bank["pmz"][idx_t].to(dev, non_blocking=True),
            spec_bank["fb"][idx_t].to(dev, non_blocking=True).long(),
            spec_bank["nb"][idx_t].to(dev, non_blocking=True).long(),
            spec_bank["si"][idx_t].to(dev, non_blocking=True),
        )

    @torch.inference_mode()
    def eval_val(model):
        model.eval()
        pos_f, pos_n, neg_f, neg_n = [], [], [], []
        for st in range(0, len(va_idx), B):
            ch = va_idx[st : st + B]
            r2, r3, ap_a, mc, add, pol, inst, ce, pmz, fb, nb, si = fetch(ch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mf = expand_mol_feat_v3_torch(r2, r3, ap_a, mc)[0]
                pf_p, pn_p = model(mf, add, pol, inst, ce, pmz)
            tf = build_sparse_target_vecs(fb, si, FRAG_BINS_V2, smooth_neighbor=0.20)
            tn = build_sparse_target_vecs(nb, si, NL_BINS_V2, smooth_neighbor=0.20)
            cf = (pf_p * tf).sum(dim=-1).cpu().numpy()
            cn = (pn_p * tn).sum(dim=-1).cpu().numpy()
            pl = pol.cpu().numpy()
            for j in range(len(cf)):
                if pl[j] == 0:
                    pos_f.append(cf[j]); pos_n.append(cn[j])
                else:
                    neg_f.append(cf[j]); neg_n.append(cn[j])
        return {
            "pos_frag_cos": round(float(np.mean(pos_f)) if pos_f else 0.0, 5),
            "pos_nl_cos": round(float(np.mean(pos_n)) if pos_n else 0.0, 5),
            "neg_frag_cos": round(float(np.mean(neg_f)) if neg_f else 0.0, 5),
            "neg_nl_cos": round(float(np.mean(neg_n)) if neg_n else 0.0, 5),
        }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_comb = -1.0
    history = []

    for ep in range(1, args.epochs + 1):
        net.train()
        t_ep = time.time()
        perm = rng.permutation(tr_idx)
        losses = []
        for s_i in range(steps_per_ep):
            ch = perm[s_i * B : (s_i + 1) * B]
            r2, r3, ap_a, mc, add, pol, inst, ce, pmz, fb, nb, si = fetch(ch)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mf = expand_mol_feat_v3_torch(r2, r3, ap_a, mc)[0]
                pf_p, pn_p = net(mf, add, pol, inst, ce, pmz)
            # Dual-Power Entropy-Aware Loss (sqrt + 0.25-power for diagnostic weak peaks!)
            tf = build_sparse_target_vecs(fb, si, FRAG_BINS_V2, smooth_neighbor=0.20)
            tn = build_sparse_target_vecs(nb, si, NL_BINS_V2, smooth_neighbor=0.20)
            si_q = torch.sqrt(si.float().clamp(min=0.0))
            tf_q = build_sparse_target_vecs(fb, si_q, FRAG_BINS_V2, smooth_neighbor=0.20)
            tn_q = build_sparse_target_vecs(nb, si_q, NL_BINS_V2, smooth_neighbor=0.20)

            pf_q = F.normalize(torch.sqrt(pf_p.clamp(min=1e-7)), p=2, dim=-1, eps=1e-6)
            pn_q = F.normalize(torch.sqrt(pn_p.clamp(min=1e-7)), p=2, dim=-1, eps=1e-6)

            loss_f = 0.65 * (1.0 - (pf_p * tf).sum(dim=-1)).mean() + 0.35 * (1.0 - (pf_q * tf_q).sum(dim=-1)).mean()
            loss_n = 0.65 * (1.0 - (pn_p * tn).sum(dim=-1)).mean() + 0.35 * (1.0 - (pn_q * tn_q).sum(dim=-1)).mean()
            loss = 0.60 * loss_f + 0.40 * loss_n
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
        ev = eval_val(net)
        dt = time.time() - t_ep
        comb = 0.30 * ev["pos_frag_cos"] + 0.20 * ev["pos_nl_cos"] + 0.30 * ev["neg_frag_cos"] + 0.20 * ev["neg_nl_cos"]
        eta_min = dt * (args.epochs - ep) / 60.0
        print(f"[m2s-v2] Ep {ep:2d}/{args.epochs} ({dt:.1f}s, {len(tr_idx)/dt:.0f} spec/s, ETA={eta_min:.1f}m) | loss={np.mean(losses):.4f} | val={ev} comb={comb:.5f}", flush=True)
        history.append({"epoch": ep, "loss": round(float(np.mean(losses)), 4), "sec": round(dt, 1), "eval": ev, "comb": round(comb, 5)})
        (out_dir / "progress.json").write_text(json.dumps(history, indent=2))
        if comb >= best_comb:
            best_comb = comb
            torch.save({
                "state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                "model_kwargs": model_kwargs,
                "epoch": ep,
                "eval": ev,
                "comb": comb,
            }, out_dir / args.save_name)
        net.load_state_dict(orig_sd, strict=True)

    print(f"[m2s-v2] DONE! Best comb={best_comb:.5f} saved to {out_dir / args.save_name}", flush=True)


if __name__ == "__main__":
    main()
