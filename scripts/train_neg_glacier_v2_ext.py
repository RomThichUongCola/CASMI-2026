"""Train Neg-GLACIER v2 (Exact-Mass 0.01 Da Subgraph-Fragmentation GNN, d=320, 5+4 layers, ~8.4M params)
on ALL OPEN LEGAL NEGATIVE MODE SPECTRA:
  1) CASMI-2026 train.parquet Negative Mode (~431k spectra, ~112k mols, 75k timsTOF)
  2) MSnLib (Zenodo 11163380, 9 Negative MS2 .mgf libraries = 397.4 MB, NIHNP + TargetMolHTSNP + MCEDIV_50k + ...)
  3) MassBankHarmonized Negative Mode (41,564 experimental spectra)
Strict 0% leak: excludes ALL 400 Clean 50/25/25 validation InChIKey14 keys!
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
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/workspace/c2c3_dev/runtime")
from casmi.mol2spec import map_adduct_id, map_inst_id
from casmi.neg_glacier import (
    N_TOTAL_CHANNELS,
    NegGLACIERNet,
    channel_mzs_from_frag_mass,
    featurize_neg_glacier,
)
from train_neg_glacier import _feat_mol_worker, _match_peaks_to_channels, _scatter_targets


def _parse_mgf_file(args: tuple[str, set[str]]):
    mgf_path, ex_keys = args
    records = []
    meta = {}
    mzs, ints = [], []
    in_ions = False
    with open(mgf_path, "r", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s == "BEGIN IONS":
                meta = {}; mzs = []; ints = []; in_ions = True
                continue
            if s == "END IONS":
                in_ions = False
                smi = meta.get("SMILES", "").strip()
                ik = meta.get("INCHIKEY", "").strip()[:14]
                pmz_s = meta.get("PEPMASS", "").split()[0] if "PEPMASS" in meta else ""
                if smi and pmz_s and len(mzs) >= 2:
                    try:
                        pmz = float(pmz_s)
                    except Exception:
                        continue
                    if not (50.0 <= pmz <= 980.0):
                        continue
                    if not ik:
                        m = Chem.MolFromSmiles(smi)
                        if m is None:
                            continue
                        ik = Chem.MolToInchiKey(m)[:14]
                    if ik in ex_keys:
                        continue
                    add = meta.get("ADDUCT", "[M-H]-").strip()
                    if not add.endswith("-"):
                        add = "[M-H]-"
                    ce_s = meta.get("COLLISION_ENERGY", "25")
                    try:
                        ce = float(str(ce_s).replace("eV", "").replace("NCE", "").split()[0])
                    except Exception:
                        ce = 25.0
                    records.append((ik, smi, pmz, add, "Orbitrap", ce, np.asarray(mzs, dtype=np.float32), np.asarray(ints, dtype=np.float32)))
                continue
            if not in_ions:
                continue
            if "=" in s:
                k, v = s.split("=", 1)
                meta[k.upper()] = v
            else:
                parts = s.split()
                if len(parts) >= 2:
                    try:
                        mzs.append(float(parts[0])); ints.append(float(parts[1]))
                    except Exception:
                        pass
    return records


def build_combined_neg_dataset(
    train_parquet: str,
    msnlib_dir: Path,
    massbank_parquet: Path,
    exclude_keys: set[str],
    max_per_mol: int,
    n_workers: int,
    seed: int = 42,
    adduct_aware_nl: bool = False,
):
    t0 = time.time()

    # 1. Load external MSnLib Negative MS2 (.mgf) in parallel!
    ext_records = []
    if msnlib_dir.exists():
        mgf_files = sorted(str(p) for p in msnlib_dir.glob("*.mgf"))
        with ProcessPoolExecutor(max_workers=min(n_workers, max(1, len(mgf_files)))) as ex:
            for recs in ex.map(_parse_mgf_file, [(p, exclude_keys) for p in mgf_files]):
                ext_records.extend(recs)
        print(f"[neg-v2] Parsed {len(ext_records):,} MSnLib Negative MS2 spectra in {time.time()-t0:.1f}s", flush=True)

    # 2. Load MassBankHarmonized Negative Mode
    n_mb = 0
    if massbank_parquet.exists():
        mb = pd.read_parquet(massbank_parquet)
        mb = mb[mb["ion_mode"].astype(str).str.upper().str.contains("NEG")].copy()
        for r in mb.itertuples(index=False):
            ik = str(getattr(r, "inchikey", ""))[:14]
            smi = str(getattr(r, "smiles", "")).strip()
            if not smi or not ik or ik in exclude_keys:
                continue
            pmz = float(getattr(r, "precursor_mz", -1.0) or -1.0)
            if not (50.0 <= pmz <= 980.0):
                continue
            mzs = getattr(r, "mz", None)
            if mzs is None:
                mzs = getattr(r, "mzs", None)
            ints = getattr(r, "intensity", None)
            if ints is None:
                ints = getattr(r, "intensities", None)
            if mzs is None or ints is None or len(mzs) < 2:
                continue
            add = str(getattr(r, "adduct", "[M-H]-") or "[M-H]-")
            inst = str(getattr(r, "instrument_type", "QTOF") or "QTOF")
            ext_records.append((ik, smi, pmz, add, inst, 25.0, np.asarray(mzs, dtype=np.float32), np.asarray(ints, dtype=np.float32)))
            n_mb += 1
        print(f"[neg-v2] Loaded {n_mb:,} MassBankHarmonized Negative spectra in {time.time()-t0:.1f}s", flush=True)

    # Cap ext_records to max 4 per molecule
    rng = np.random.default_rng(seed)
    ext_perm = rng.permutation(len(ext_records))
    ext_cnt: dict[str, int] = {}
    ext_kept = []
    for idx in ext_perm:
        rec = ext_records[int(idx)]
        ik = rec[0]
        if ext_cnt.get(ik, 0) < 4:
            ext_cnt[ik] = ext_cnt.get(ik, 0) + 1
            ext_kept.append(rec)
    ext_records = ext_kept
    print(f"[neg-v2] Kept {len(ext_records):,} external Negative spectra across {len(ext_cnt):,} unique mols", flush=True)

    # 3. Load train.parquet Negative Mode metadata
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

    # Union of ALL unique molecules (train.parquet + MSnLib + MassBank)
    ik_to_smi: dict[str, str] = {}
    for ik, smi in zip(meta["ik14"].tolist(), meta["normalized_smiles"].astype(str).tolist()):
        if ik not in ik_to_smi:
            ik_to_smi[ik] = smi
    n_train_mols = len(ik_to_smi)
    for rec in ext_records:
        if rec[0] not in ik_to_smi:
            ik_to_smi[rec[0]] = rec[1]
    print(f"[neg-v2] Total unique Negative mols: {len(ik_to_smi):,} (train={n_train_mols:,}, NEW ext={len(ik_to_smi)-n_train_mols:,})", flush=True)

    # 4. Featurize ALL unique Negative molecules on 14 CPUs!
    work = list(ik_to_smi.items())
    ik_to_midx: dict[str, int] = {}
    n_at_l, n_fr_l, pm_l = [], [], []
    az_l, af_l, bm_l, fb_l, fm_l, fp_l = [], [], [], [], [], []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_feat_mol_worker, work, chunksize=128):
            if res is None:
                continue
            ik, f = res
            ik_to_midx[ik] = len(n_at_l)
            n_at_l.append(f["n_atoms"]); n_fr_l.append(f["n_frags"]); pm_l.append(f["prec_mass"])
            az_l.append(f["atom_z"]); af_l.append(f["atom_feat"]); bm_l.append(f["bond_mat"])
            fb_l.append(f["frag_bits"]); fm_l.append(f["frag_mass"]); fp_l.append(f["frag_phys"])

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
    print(f"[neg-v2] Featurized {len(ik_to_midx):,} Negative mols in {time.time()-t0:.1f}s", flush=True)

    # 5. Match ALL spectra (train.parquet + ext) to 497 exact-mass channels!
    midx_l, add_l, inst_l, ce_l, pmz_l, ch_l, si_l = [], [], [], [], [], [], []
    pf = pq.ParquetFile(train_parquet)
    use_cols = ["inchikey14", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "instrument_type", "collision_energy_ev"]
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
            if mi < 0: continue
            pmz = float(r.precursor_mz)
            cmzs = channel_mzs_from_frag_mass(mol_bank["frag_mass"][mi], float(mol_bank["prec_mass"][mi]), pmz, int(n_fr_l[mi]), adduct_aware_nl=adduct_aware_nl)
            matched = _match_peaks_to_channels(r.ms2_mzs, r.ms2_normalized_intensities, cmzs, pmz)
            if matched is None: continue
            ce = getattr(r, "collision_energy_ev", None)
            ce_v = 25.0 if ce is None or (isinstance(ce, (list, np.ndarray)) and len(ce) == 0) else float(np.nanmean(ce))
            if not np.isfinite(ce_v): ce_v = 25.0
            midx_l.append(mi); add_l.append(map_adduct_id(str(r.adduct))); inst_l.append(map_inst_id(str(r.instrument_type)))
            ce_l.append(ce_v); pmz_l.append(pmz); ch_l.append(matched[0]); si_l.append(matched[1])

    n_tr_matched = len(midx_l)
    for ik, smi, pmz, add, inst, ce_v, mzs, ints in ext_records:
        mi = ik_to_midx.get(ik, -1)
        if mi < 0: continue
        cmzs = channel_mzs_from_frag_mass(mol_bank["frag_mass"][mi], float(mol_bank["prec_mass"][mi]), pmz, int(n_fr_l[mi]), adduct_aware_nl=adduct_aware_nl)
        matched = _match_peaks_to_channels(mzs, ints, cmzs, pmz)
        if matched is None: continue
        midx_l.append(mi); add_l.append(map_adduct_id(add)); inst_l.append(map_inst_id(inst))
        ce_l.append(ce_v); pmz_l.append(pmz); ch_l.append(matched[0]); si_l.append(matched[1])

    spec_bank = {
        "midx": torch.tensor(midx_l, dtype=torch.int32),
        "add": torch.tensor(add_l, dtype=torch.long),
        "inst": torch.tensor(inst_l, dtype=torch.long),
        "ce": torch.tensor(ce_l, dtype=torch.float32),
        "pmz": torch.tensor(pmz_l, dtype=torch.float32),
        "ch": torch.from_numpy(np.stack(ch_l)),
        "si": torch.from_numpy(np.stack(si_l)),
    }
    print(f"[neg-v2] Matched {len(midx_l):,} total Negative spectra (train={n_tr_matched:,}, ext={len(midx_l)-n_tr_matched:,}) in {time.time()-t0:.1f}s!", flush=True)
    return mol_bank, spec_bank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", required=True)
    ap.add_argument("--msnlib-dir", default="/workspace/ext_neg_data/msnlib")
    ap.add_argument("--massbank-parquet", default="/kaggle/input/casmi-2026-spectral-library-massbankharmonized/spectra.parquet")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-per-mol", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5.0e-4)
    ap.add_argument("--n-workers", type=int, default=14)
    ap.add_argument("--save-name", default="neg_glacier_v2_ext_ema.pt")
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")

    ex_keys: set[str] = set()
    gt_p = Path("/kaggle/input/casmi26-offline-pipeline-val/ground_truth.parquet")
    if gt_p.exists():
        ex_keys.update(pd.read_parquet(gt_p)["inchikey14"].astype(str).str[:14])
    print(f"[neg-v2] Excluded {len(ex_keys)} clean-val keys (0% leak!)", flush=True)

    mol_bank, spec_bank = build_combined_neg_dataset(
        args.train_parquet, Path(args.msnlib_dir), Path(args.massbank_parquet), ex_keys, args.max_per_mol, args.n_workers
    )

    n_mols = len(mol_bank["n_atoms"])
    rng = np.random.default_rng(137)
    val_mols = set(rng.choice(n_mols, size=max(100, int(0.03 * n_mols)), replace=False).tolist())
    midx_np = spec_bank["midx"].numpy()
    is_val = np.array([int(m) in val_mols for m in midx_np], dtype=bool)
    tr_idx = np.where(~is_val)[0]
    va_idx = np.where(is_val)[0]
    print(f"[neg-v2] Molecule-disjoint split: train={len(tr_idx):,} specs, val={len(va_idx):,} specs", flush=True)

    model_kwargs = dict(d_model=320, d_cond=128, n_atom_layers=5, n_frag_layers=4, n_heads=8, dropout=0.10)
    net = NegGLACIERNet(**model_kwargs).to(dev)
    print(f"[neg-v2] NegGLACIERNet v2 (d=320, 5+4L) params: {sum(p.numel() for p in net.parameters())/1e6:.2f}M", flush=True)

    B = args.batch_size
    steps_per_ep = max(1, len(tr_idx) // B)
    total_steps = args.epochs * steps_per_ep
    warmup_steps = min(600, max(50, steps_per_ep // 2))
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
                raise RuntimeError(f"Non-finite loss at ep={ep} step={s_i}")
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
        print(f"[neg-v2] Ep {ep:2d}/{args.epochs} ({dt:.1f}s, {len(tr_idx)/dt:.0f} spec/s, ETA={eta_m:.1f}m) | loss={np.mean(losses):.4f} | val_exact_cos={v_cos:.5f}", flush=True)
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

    print(f"[neg-v2] DONE! Best val_exact_cos={best_cos:.5f} saved to {out_dir / args.save_name}", flush=True)


if __name__ == "__main__":
    main()
