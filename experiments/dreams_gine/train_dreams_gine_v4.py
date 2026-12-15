"""DreaMS-GINE v4: All-Train 275k (3x NP-Upweighted) + Unfrozen Top-3 DreaMS Layers + GINE+MorganFP + Within-Formula InfoNCE.

Key upgrades over v3:
1. Trains on ALL 275k compounds in competition train.parquet (not just synthetic Enveda-180!),
   strictly key-disjoint from clean_val_ik14.txt (0 overlap).
2. 3x upweighting for non-enveda-180 biological/NP compounds so same-formula batches match
   the biological-extract hidden test domain.
3. Saves best checkpoint by unseen isomer MRR (0.5*C2 + 0.5*C3) in compact FP16 delta format
   (~75 MB/fold: only trainable top-3 DreaMS layers + head + GINE), safe for tight disks.
4. Logs standalone C1/C2/C3 MRR, corr_fiora, and live (FIORA + DreaMS-GINE v4) ensemble MRR.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import zlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace/dreams_gine")
from train_dreams_gine_v2 import (
    DreaMSGINEv2,
    adduct_to_id,
    collate_graphs,
    eval_clean_val,
    featurize_smiles,
)


def encode_dreams_top3(d_model, spec_tensor):
    """Run frozen DreaMS layers 0..3 under no_grad, then trainable layers 4..6 + head."""
    bb = d_model.backbone
    with torch.no_grad():
        padding_mask = spec_tensor[:, :, 0] == 0
        norm = spec_tensor.new_tensor([1000.0, 1.0])
        peak_embs = bb.ff_peak(spec_tensor / norm)
        fourier_features = bb.ff_fourier(bb.fourier_enc(spec_tensor[..., [0]]))
        x = torch.cat([peak_embs, fourier_features], dim=-1)
        graphormer_dists = fourier_features.unsqueeze(2) - fourier_features.unsqueeze(1)
        te = bb.transformer_encoder
        x = F.dropout(x, p=0.1, training=te.training)
        for i in range(4):
            x = te._layer_forward(i, x, padding_mask, graphormer_dists)
    x = x.detach()
    for i in range(4, 7):
        x = te._layer_forward(i, x, padding_mask, graphormer_dists)
    x = te.scales[-1](x)
    return d_model.head(x[:, 0])


def extract_trainable_dreams_fp16(d_model) -> dict[str, torch.Tensor]:
    """Save only trainable DreaMS weights (layers 4..6 + final norm + head) in FP16 (~74 MB)."""
    out = {}
    for name, p in d_model.named_parameters():
        if p.requires_grad:
            out[name] = p.detach().cpu().half()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--steps-per-ep", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--np-weight", type=float, default=3.0)
    ap.add_argument("--lr-dreams", type=float, default=3e-5)
    ap.add_argument("--lr-gine", type=float, default=3e-4)
    ap.add_argument("--out-dir", type=str, default="/workspace/dreams_gine")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dreams_dir = Path("/kaggle/input/casmi26-attributed-v4g-reproduction-assets/hengck23-dreams-enveda-casmi26")
    sys.path.insert(0, str(dreams_dir))
    from dreams_minimal_model import load_model, preprocess_spectrum

    d_model = load_model(str(dreams_dir / "embedding_model_state_dict.pt")).to(device)
    for p in d_model.parameters():
        p.requires_grad_(False)
    te = d_model.backbone.transformer_encoder
    for i in range(4, 7):
        for p in te.atts[i].parameters():
            p.requires_grad_(True)
        for p in te.ffs[i].parameters():
            p.requires_grad_(True)
        for p in te.scales[2 * i].parameters():
            p.requires_grad_(True)
        for p in te.scales[2 * i + 1].parameters():
            p.requires_grad_(True)
    for p in te.scales[-1].parameters():
        p.requires_grad_(True)
    for p in d_model.head.parameters():
        p.requires_grad_(True)
    n_d_train = sum(p.numel() for p in d_model.parameters() if p.requires_grad)
    print(f"[v4] Fold {args.fold} | DreaMS trainable params: {n_d_train:,}", flush=True)

    # Load ALL competition train.parquet (strictly excluding clean_val_ik14.txt)
    tp_hits = sorted(glob.glob("/kaggle/input/**/train.parquet", recursive=True))
    assert tp_hits, "train.parquet not found!"
    val_iks = set(Path("/workspace/fiora_train/clean_val_ik14.txt").read_text().split())

    meta = pd.read_parquet(
        tp_hits[0],
        columns=["inchikey14", "normalized_smiles", "molecular_formula", "adduct", "ionization_mode", "ingest_lib"],
    )
    keep_mask = (~meta["inchikey14"].isin(val_iks)) & meta["normalized_smiles"].notna() & meta["molecular_formula"].notna()
    keep_idx = np.where(keep_mask.to_numpy())[0]
    meta = meta.iloc[keep_idx].reset_index(drop=True)
    print(f"[v4] All-train clean rows={len(meta):,} uniq_ik14={meta['inchikey14'].nunique():,} (val overlap=0)", flush=True)

    # Load spectra arrays into RAM (aligned with original train.parquet row index)
    tr = pd.read_parquet(tp_hits[0], columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"])
    tr_mzs = tr["ms2_mzs"].to_numpy()
    tr_ints = tr["ms2_normalized_intensities"].to_numpy()
    tr_pmz = tr["precursor_mz"].to_numpy()
    del tr

    ik_to_rows: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    ik_smiles: dict[str, str] = {}
    ik_formula: dict[str, str] = {}
    ik_is_np: dict[str, bool] = {}

    pol_arr = (meta["ionization_mode"].astype(str).str.lower().str.startswith("neg")).to_numpy(dtype=np.int64)
    add_arr = np.array([adduct_to_id(a) for a in meta["adduct"].to_numpy()], dtype=np.int64)
    iks = meta["inchikey14"].to_numpy()
    smis = meta["normalized_smiles"].to_numpy()
    forms = meta["molecular_formula"].to_numpy()
    libs = meta["ingest_lib"].to_numpy()

    for i in range(len(meta)):
        ik = str(iks[i])
        ik_to_rows[ik].append((int(keep_idx[i]), int(pol_arr[i]), int(add_arr[i])))
        if ik not in ik_smiles:
            ik_smiles[ik] = str(smis[i])
            ik_formula[ik] = str(forms[i])
            ik_is_np[ik] = False
        if libs[i] != "enveda-180":
            ik_is_np[ik] = True
    del meta

    all_iks = sorted(ik_to_rows.keys())
    train_iks = [k for k in all_iks if (zlib.crc32(k.encode()) % 5) != args.fold]

    t_f = time.time()
    with Pool(processes=min(32, os.cpu_count() or 8)) as pool:
        feats = pool.map(featurize_smiles, [ik_smiles[k] for k in train_iks], chunksize=500)
    ik_graph = {k: g for k, g in zip(train_iks, feats) if g is not None}
    train_iks = [k for k in train_iks if k in ik_graph]
    n_np = sum(1 for k in train_iks if ik_is_np[k])
    print(f"[v4] Featurized {len(train_iks):,} train mols ({n_np:,} bio/NP, {len(train_iks)-n_np:,} enveda-180) in {time.time()-t_f:.1f}s", flush=True)

    # Build NP-upweighted formula sampler & molecule sampler
    form_to_iks: dict[str, list[str]] = defaultdict(list)
    for k in train_iks:
        form_to_iks[ik_formula[k]].append(k)
    multi_forms = [f for f, ks in form_to_iks.items() if len(ks) >= 2]
    form_weights = np.array(
        [args.np_weight if any(ik_is_np[k] for k in form_to_iks[f]) else 1.0 for f in multi_forms],
        dtype=np.float64,
    )
    form_probs = form_weights / form_weights.sum()
    mol_weights = np.array([args.np_weight if ik_is_np[k] else 1.0 for k in train_iks], dtype=np.float64)
    mol_probs = mol_weights / mol_weights.sum()
    print(f"[v4] Multi-isomer formulas={len(multi_forms):,} (NP-upweight={args.np_weight}x)", flush=True)

    # Clean-val setup
    cands = json.loads(Path("/workspace/fiora_train/cands_h17.json").read_text())
    truth = json.loads(Path("/workspace/fiora_train/truth_h17.json").read_text())
    cls_map = json.loads(Path("/workspace/fiora_train/cls_h17.json").read_text())
    fs_path = Path("/workspace/fiora_train/out/eval_h20_5fold_contr.json")
    if not fs_path.exists():
        fs_path = Path("/workspace/ppr/eval/fiora_scores.json")
    fiora_scores = json.loads(fs_path.read_text()) if fs_path.exists() else None
    uniq_cands = sorted({s for lst in cands.values() for s in lst})
    cand_smi_to_idx = {s: i for i, s in enumerate(uniq_cands)}
    with Pool(processes=min(24, os.cpu_count() or 8)) as pool:
        cand_graphs = pool.map(featurize_smiles, uniq_cands, chunksize=200)

    vdf = pd.read_parquet("/workspace/fiora_train/val_test.parquet")
    val_mids = vdf["molecule_id"].tolist()
    val_pols = np.array([1 if str(m).lower().startswith("neg") else 0 for m in vdf["ionization_mode"]], np.int64)
    val_adds = np.array([adduct_to_id(a) for a in vdf["adduct"]], np.int64)
    val_prep = np.stack([
        preprocess_spectrum(
            np.asarray(r["ms2_mzs"], np.float32),
            np.asarray(r["ms2_normalized_intensities"], np.float32),
            float(r["precursor_mz"]),
        )
        for _, r in vdf.iterrows()
    ])

    model = DreaMSGINEv2(d=320, layers=4, d_out=512, drop=0.15).to(device)
    v2_ckpt = out_dir / f"dreams_gine_v2_f{args.fold}_best.pt"
    if not v2_ckpt.exists():
        v2_ckpt = out_dir / "dreams_gine_v2_f0_best.pt"
    if v2_ckpt.exists():
        model.load_state_dict(torch.load(v2_ckpt, map_location="cpu", weights_only=False)["model"])
        print(f"[v4] Warm-started GINE from {v2_ckpt}", flush=True)

    opt = torch.optim.AdamW([
        {"params": [p for p in d_model.parameters() if p.requires_grad], "lr": args.lr_dreams, "weight_decay": 1e-4},
        {"params": model.parameters(), "lr": args.lr_gine, "weight_decay": 1e-4},
    ])
    steps_per_ep = args.steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_ep)

    rng = np.random.default_rng(2026 + args.fold)
    best_c23 = -1.0
    ckpt_path = out_dir / f"dreams_gine_v4_f{args.fold}_best.pt"

    for ep in range(1, args.epochs + 1):
        model.train()
        d_model.train()
        t_ep = time.time()
        losses, w_losses = [], []
        for step in range(steps_per_ep):
            batch_iks, group_spans, seen = [], [], set()
            f_choices = rng.choice(len(multi_forms), size=48, replace=False, p=form_probs)
            for fi in f_choices:
                ks = form_to_iks[multi_forms[fi]]
                pick = ks if len(ks) <= 8 else [ks[j] for j in rng.choice(len(ks), size=8, replace=False)]
                pick = [k for k in pick if k not in seen]
                if len(pick) < 2:
                    continue
                if len(batch_iks) + len(pick) > args.batch_size:
                    break
                st = len(batch_iks)
                batch_iks.extend(pick)
                seen.update(pick)
                group_spans.append((st, len(batch_iks)))
            while len(batch_iks) < args.batch_size:
                k = train_iks[int(rng.choice(len(train_iks), p=mol_probs))]
                if k not in seen:
                    seen.add(k)
                    batch_iks.append(k)

            gs = [ik_graph[k] for k in batch_iks]
            spec_list, spec_pols, spec_adds = [], [], []
            for k in batch_iks:
                choices = ik_to_rows[k]
                t_i, p_val, a_val = choices[int(rng.integers(0, len(choices)))]
                spec_list.append(
                    preprocess_spectrum(
                        np.asarray(tr_mzs[t_i], np.float32),
                        np.asarray(tr_ints[t_i], np.float32),
                        float(tr_pmz[t_i]),
                    )
                )
                spec_pols.append(p_val)
                spec_adds.append(a_val)

            spec_t = torch.from_numpy(np.stack(spec_list)).to(device, non_blocking=True)
            p_t = torch.tensor(spec_pols, dtype=torch.long, device=device)
            a_t = torch.tensor(spec_adds, dtype=torch.long, device=device)
            a_c, e_i, e_c, a_m, fp_t, nm = collate_graphs(gs, device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                raw_s = encode_dreams_top3(d_model, spec_t)
                z_s = model.encode_spec(raw_s, a_t, p_t)
                z_m = model.encode_mol(a_c, e_i, e_c, a_m, fp_t, nm)
                scale = model.logit_scale.exp().clamp(max=100.0)
                logits = scale * (z_s @ z_m.T)
                labels = torch.arange(nm, device=device)
                l_global = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
                if group_spans:
                    wf = [
                        0.5
                        * (
                            F.cross_entropy(logits[st:en, st:en], torch.arange(en - st, device=device))
                            + F.cross_entropy(logits[st:en, st:en].T, torch.arange(en - st, device=device))
                        )
                        for st, en in group_spans
                    ]
                    l_within = torch.stack(wf).mean()
                else:
                    l_within = l_global
                loss = 0.75 * l_within + 0.25 * l_global

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + [p for p in d_model.parameters() if p.requires_grad],
                1.0,
            )
            opt.step()
            sched.step()
            losses.append(float(loss.item()))
            w_losses.append(float(l_within.item()))

        # Eval on clean-val
        d_model.eval()
        val_embs = []
        with torch.no_grad():
            for i in range(0, len(val_prep), 128):
                bt = torch.from_numpy(val_prep[i : i + 128]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    val_embs.append(encode_dreams_top3(d_model, bt).float().cpu().numpy())
        val_embs_np = np.concatenate(val_embs, axis=0)
        res = eval_clean_val(
            model, device, val_mids, val_pols, val_adds, val_embs_np,
            cands, truth, cls_map, cand_graphs, cand_smi_to_idx, fiora_scores,
        )
        c1, c2, c3 = res["C1"], res["C2"], res["C3"]
        c23 = 0.5 * c2["mrr"] + 0.5 * c3["mrr"]
        print(
            f"[v4 f{args.fold}] Ep {ep}/{args.epochs} ({time.time()-t_ep:.1f}s) "
            f"loss={np.mean(losses):.4f} wf={np.mean(w_losses):.4f} | "
            f"C1={c1['mrr']:.3f}(t1={c1['top1']:.3f}) | "
            f"C2={c2['mrr']:.3f}(t1={c2['top1']:.3f}) | "
            f"C3={c3['mrr']:.3f}(t1={c3['top1']:.3f}) | "
            f"C23={c23:.4f} | corr_fiora={res.get('corr_fiora', 0):.3f}",
            flush=True,
        )
        if c23 > best_c23:
            best_c23 = c23
            torch.save(
                {
                    "model": {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in model.state_dict().items()},
                    "d_model_delta": extract_trainable_dreams_fp16(d_model),
                    "ep": ep,
                    "fold": args.fold,
                    "res": res,
                    "c23": c23,
                },
                ckpt_path,
            )
            print(f"[v4 f{args.fold}] Saved compact FP16 best ckpt -> {ckpt_path} ({ckpt_path.stat().st_size/1e6:.1f} MB)", flush=True)

    print(f"[v4 f{args.fold}] DONE total={time.time()-t0:.1f}s best_c23={best_c23:.4f}", flush=True)


if __name__ == "__main__":
    main()
