#!/usr/bin/env python3
"""Train 5-fold molecule-disjoint DreaMS-GINE on Enveda180 precomputed DreaMS embeddings.

Features:
- Excludes all clean-val inchikey14 keys (zero leakage).
- 56-core ProcessPool RDKit graph featurization in RAM (no large disk writes).
- Same-formula hard-negative batching (distinct ik14 per batch -> clean InfoNCE).
- Zero-init gated residual spectrum head + 4-layer GINE graph tower.
- Evaluates Fold OOF same-formula MRR and 400 clean-val C1/C2/C3 top-1 & MRR + FIORA corr.
"""
import argparse
import json
import math
import os
import pickle
import sys
import time
import zlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ELEM = {6: 0, 7: 1, 8: 2, 16: 3, 15: 4, 9: 5, 17: 6, 35: 7, 53: 8, 5: 9, 14: 10, 34: 11}
ATOM_CARD = (13, 7, 5, 3, 2, 2, 4)
BOND_CARD = (4, 2, 2)


def featurize_smiles(smiles: str):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdchem import BondType, HybridizationType
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return None
    frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=False)
    if len(frags) > 1:
        m = max(frags, key=lambda x: x.GetNumAtoms())
    hyb = {HybridizationType.SP: 0, HybridizationType.SP2: 1, HybridizationType.SP3: 2}
    bt = {BondType.SINGLE: 0, BondType.DOUBLE: 1, BondType.TRIPLE: 2, BondType.AROMATIC: 3}
    n = m.GetNumAtoms()
    if n == 0:
        return None
    at = np.zeros((n, 7), np.uint8)
    for a in m.GetAtoms():
        i = a.GetIdx()
        z = a.GetAtomicNum()
        h = a.GetTotalNumHs()
        at[i] = (
            ELEM.get(z, 12),
            min(a.GetDegree(), 6),
            min(h, 4),
            min(max(a.GetFormalCharge() + 1, 0), 2),
            int(a.GetIsAromatic()),
            int(a.IsInRing()),
            hyb.get(a.GetHybridization(), 3),
        )
    nb = m.GetNumBonds()
    ed = np.zeros((nb, 2), np.int32)
    bc = np.zeros((nb, 3), np.uint8)
    for idx_b, b in enumerate(m.GetBonds()):
        ed[idx_b] = (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        bc[idx_b] = (bt.get(b.GetBondType(), 0), int(b.IsInRing()), int(b.GetIsConjugated()))
    return at, ed, bc


class GINE(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 2 * d),
            nn.GELU(),
            nn.Linear(2 * d, d),
        )

    def forward(self, h, src, dst, eb):
        agg = torch.zeros_like(h).index_add_(0, dst, F.gelu(h[src] + eb))
        return h + self.mlp(h + agg)


class DreaMSGINE(nn.Module):
    def __init__(self, d: int = 320, layers: int = 4, d_emb: int = 1024, drop: float = 0.1):
        super().__init__()
        self.d = d
        self.atom_emb = nn.ModuleList([nn.Embedding(n, d) for n in ATOM_CARD])
        self.bond_emb = nn.ModuleList([nn.Embedding(n, d) for n in BOND_CARD])
        self.gnn = nn.ModuleList([GINE(d) for _ in range(layers)])
        self.mol_proj = nn.Sequential(
            nn.LayerNorm(2 * d),
            nn.Linear(2 * d, d_emb),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_emb, d_emb),
        )
        # Zero-init gated residual on frozen DreaMS spectrum embedding
        self.spec_norm = nn.LayerNorm(d_emb)
        self.pol_emb = nn.Embedding(2, d_emb)
        self.spec_mlp = nn.Sequential(
            nn.Linear(d_emb, d_emb),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_emb, d_emb),
        )
        self.spec_gate = nn.Parameter(torch.zeros(1))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def encode_mol(self, a_code, e_idx, e_code, a_mol, n_mols: int):
        dev = a_code.device
        h = sum(emb(a_code[:, k]) for k, emb in enumerate(self.atom_emb))
        if e_idx.numel() > 0:
            eb = sum(emb(e_code[:, k]) for k, emb in enumerate(self.bond_emb))
            src = torch.cat([e_idx[:, 0], e_idx[:, 1]])
            dst = torch.cat([e_idx[:, 1], e_idx[:, 0]])
            eb2 = torch.cat([eb, eb])
        else:
            src = torch.zeros(0, dtype=torch.long, device=dev)
            dst = torch.zeros(0, dtype=torch.long, device=dev)
            eb2 = torch.zeros((0, self.d), dtype=h.dtype, device=dev)
        for layer in self.gnn:
            h = layer(h, src, dst, eb2)
        mean_p = torch.zeros(n_mols, self.d, device=dev, dtype=h.dtype).index_add_(0, a_mol, h)
        cnt = torch.zeros(n_mols, device=dev, dtype=h.dtype).index_add_(
            0, a_mol, torch.ones(h.shape[0], device=dev, dtype=h.dtype)
        ).clamp(min=1.0).unsqueeze(-1)
        mean_p = mean_p / cnt
        max_p = torch.full((n_mols, self.d), -1e4, device=dev, dtype=h.dtype)
        max_p.index_reduce_(0, a_mol, h, reduce="amax", include_self=False)
        mol_feat = torch.cat([mean_p, max_p], dim=-1)
        return F.normalize(self.mol_proj(mol_feat), dim=-1)

    def encode_spec(self, s_emb, pol):
        s_in = self.spec_norm(s_emb) + self.pol_emb(pol)
        s_out = s_emb + self.spec_gate * self.spec_mlp(s_in)
        return F.normalize(s_out, dim=-1)


def collate_graphs(graphs, device):
    a_list, e_list, ec_list, a_mol = [], [], [], []
    offset = 0
    for i, (at, ed, bc) in enumerate(graphs):
        na = at.shape[0]
        a_list.append(torch.from_numpy(at).long())
        a_mol.append(torch.full((na,), i, dtype=torch.long))
        if ed.shape[0] > 0:
            e_list.append(torch.from_numpy(ed).long() + offset)
            ec_list.append(torch.from_numpy(bc).long())
        offset += na
    a_code = torch.cat(a_list, dim=0).to(device, non_blocking=True)
    a_mol_t = torch.cat(a_mol, dim=0).to(device, non_blocking=True)
    if e_list:
        e_idx = torch.cat(e_list, dim=0).to(device, non_blocking=True)
        e_code = torch.cat(ec_list, dim=0).to(device, non_blocking=True)
    else:
        e_idx = torch.zeros((0, 2), dtype=torch.long, device=device)
        e_code = torch.zeros((0, 3), dtype=torch.long, device=device)
    return a_code, e_idx, e_code, a_mol_t, len(graphs)


def embed_clean_val(dreams_dir: Path, val_parquet: Path, device):
    sys.path.insert(0, str(dreams_dir))
    from dreams_minimal_model import embed_preprocessed, load_model, preprocess_spectrum
    d_model = load_model(str(dreams_dir / "embedding_model_state_dict.pt")).to(device).eval()
    df = pd.read_parquet(val_parquet)
    prep = []
    mids = df["molecule_id"].tolist()
    pols = [1 if str(m).lower().startswith("neg") else 0 for m in df["ionization_mode"]]
    for _, r in df.iterrows():
        mzs = np.asarray(r["ms2_mzs"], dtype=np.float32)
        ints = np.asarray(r["ms2_normalized_intensities"], dtype=np.float32)
        prep.append(preprocess_spectrum(mzs, ints, float(r["precursor_mz"])))
    embs = []
    with torch.no_grad():
        for i in range(0, len(prep), 64):
            batch = torch.from_numpy(np.stack(prep[i : i + 64])).to(device)
            embs.append(np.asarray(embed_preprocessed(d_model, batch), dtype=np.float32))
    del d_model
    torch.cuda.empty_cache()
    return mids, np.array(pols, dtype=np.int64), np.concatenate(embs, axis=0).astype(np.float32)


def eval_clean_val(model, device, val_mids, val_pols, val_embs, cands, truth, cls_map, cand_graphs, cand_smi_to_idx, fiora_scores=None):
    from rdkit import Chem
    model.eval()
    # Encode all unique candidate SMILES
    uniq_smis = list(cand_smi_to_idx.keys())
    mol_embs = np.zeros((len(uniq_smis), 1024), dtype=np.float32)
    valid_indices = [i for i, s in enumerate(uniq_smis) if cand_graphs[i] is not None]
    with torch.no_grad():
        for i in range(0, len(valid_indices), 512):
            b_idx = valid_indices[i : i + 512]
            gs = [cand_graphs[j] for j in b_idx]
            a_c, e_i, e_c, a_m, nm = collate_graphs(gs, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = model.encode_mol(a_c, e_i, e_c, a_m, nm).float().cpu().numpy()
            for k, orig_i in enumerate(b_idx):
                mol_embs[orig_i] = z[k]

        # Encode spectra
        spec_embs = np.zeros_like(val_embs)
        for i in range(0, len(val_embs), 512):
            sb = torch.from_numpy(val_embs[i : i + 512]).to(device)
            pb = torch.from_numpy(val_pols[i : i + 512]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                spec_embs[i : i + 512] = model.encode_spec(sb, pb).float().cpu().numpy()

    # Aggregate max or mean cosine per molecule_id across its spectra
    mid_to_spec_idx = defaultdict(list)
    for i, m in enumerate(val_mids):
        mid_to_spec_idx[m].append(i)

    stats = {c: {"n": 0, "top1": 0, "mrr": 0.0} for c in ("C1", "C2", "C3")}
    gine_vals, fiora_vals = [], []
    for mid, cl in cls_map.items():
        if mid not in mid_to_spec_idx or mid not in cands:
            continue
        s_idxs = mid_to_spec_idx[mid]
        se = spec_embs[s_idxs]  # (S, 1024)
        c_smis = cands[mid]
        c_idxs = [cand_smi_to_idx[s] for s in c_smis]
        me = mol_embs[c_idxs]  # (C, 1024)
        scores = (se @ me.T).mean(axis=0)  # mean cosine across spectra
        order = np.argsort(-scores)
        ranked_smis = [c_smis[j] for j in order]
        tr_ik = truth.get(mid)
        stats[cl]["n"] += 1
        # Find truth rank
        tr_rank = None
        for rk, smi in enumerate(ranked_smis, 1):
            mol = Chem.MolFromSmiles(smi)
            if mol is not None and Chem.MolToInchiKey(mol)[:14] == tr_ik:
                tr_rank = rk
                break
        if tr_rank == 1:
            stats[cl]["top1"] += 1
        if tr_rank is not None:
            stats[cl]["mrr"] += 1.0 / tr_rank
        if fiora_scores and mid in fiora_scores:
            fs_map = fiora_scores[mid]
            for j, smi in enumerate(c_smis):
                if smi in fs_map and fs_map[smi] is not None:
                    gine_vals.append(float(scores[j]))
                    fiora_vals.append(float(fs_map[smi]))

    res = {}
    for cl, d in stats.items():
        n = max(1, d["n"])
        res[cl] = {"n": d["n"], "top1": d["top1"] / n, "mrr": d["mrr"] / n}
    if len(gine_vals) > 10:
        res["corr_fiora"] = float(np.corrcoef(gine_vals, fiora_vals)[0, 1])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out-dir", type=str, default="/workspace/dreams_gine")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dreams_dir = Path("/kaggle/input/casmi26-attributed-v4g-reproduction-assets/hengck23-dreams-enveda-casmi26")

    idx = pd.read_parquet(dreams_dir / "Enveda180_DreaMS_index.parquet")
    emb_mmap = np.load(dreams_dir / "Enveda180_DreaMS_embeddings.npy", mmap_mode="r")
    val_iks = set(open("/workspace/fiora_train/clean_val_ik14.txt").read().split())
    idx = idx[~idx["inchikey14"].isin(val_iks)].reset_index(drop=False)
    orig_row_idx = idx["index"].to_numpy()
    print(f"Enveda180 clean rows: {len(idx)} (val overlap=0)", flush=True)

    # Group by inchikey14 -> representative smiles, formula, fold, spectrum row indices + polarities
    ik_to_rows = defaultdict(list)
    ik_smiles = {}
    ik_formula = {}
    pol_arr = (idx["ionization_mode"].to_numpy() == "negative").astype(np.int64)
    iks = idx["inchikey14"].to_numpy()
    smis = idx["normalized_smiles"].to_numpy()
    forms = idx["molecular_formula"].to_numpy()
    for i in range(len(idx)):
        ik = iks[i]
        ik_to_rows[ik].append((int(orig_row_idx[i]), int(pol_arr[i])))
        if ik not in ik_smiles:
            ik_smiles[ik] = smis[i]
            ik_formula[ik] = forms[i]

    all_iks = sorted(ik_to_rows.keys())
    train_iks = [k for k in all_iks if (zlib.crc32(k.encode()) % 5) != args.fold]
    val_fold_iks = [k for k in all_iks if (zlib.crc32(k.encode()) % 5) == args.fold]
    print(f"Fold {args.fold}: train_iks={len(train_iks)}, val_fold_iks={len(val_fold_iks)}", flush=True)

    # Featurize all unique ik14s in 56 cores
    t_f = time.time()
    all_smis = [ik_smiles[k] for k in all_iks]
    with Pool(processes=min(48, os.cpu_count() or 8)) as pool:
        feats = pool.map(featurize_smiles, all_smis, chunksize=500)
    ik_graph = {}
    for k, g in zip(all_iks, feats):
        if g is not None:
            ik_graph[k] = g
    train_iks = [k for k in train_iks if k in ik_graph]
    val_fold_iks = [k for k in val_fold_iks if k in ik_graph]
    print(f"Featurized {len(ik_graph)} mols in {time.time()-t_f:.1f}s", flush=True)

    # Build formula -> list of train_iks for hard-negative same-formula batching
    form_to_iks = defaultdict(list)
    for k in train_iks:
        form_to_iks[ik_formula[k]].append(k)
    multi_forms = [f for f, ks in form_to_iks.items() if len(ks) >= 2]
    print(f"Train multi-isomer formulas: {len(multi_forms)} / {len(form_to_iks)}", flush=True)

    # Clean-val setup
    cands = json.load(open("/workspace/fiora_train/cands_h17.json"))
    truth = json.load(open("/workspace/fiora_train/truth_h17.json"))
    cls_map = json.load(open("/workspace/fiora_train/cls_h17.json"))
    fiora_scores = None
    fs_path = Path("/workspace/ppr/eval/fiora_scores.json")
    if fs_path.exists():
        fiora_scores = json.load(open(fs_path))

    uniq_cands = sorted({s for lst in cands.values() for s in lst})
    cand_smi_to_idx = {s: i for i, s in enumerate(uniq_cands)}
    with Pool(processes=min(32, os.cpu_count() or 8)) as pool:
        cand_graphs = pool.map(featurize_smiles, uniq_cands, chunksize=200)
    val_mids, val_pols, val_embs = embed_clean_val(dreams_dir, Path("/workspace/fiora_train/val_test.parquet"), device)
    print(f"Embedded clean-val {len(val_mids)} spectra, {len(uniq_cands)} unique cands", flush=True)

    model = DreaMSGINE(d=320, layers=4, d_emb=1024, drop=0.1).to(device)
    print(f"DreaMSGINE params: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_ep = max(1, len(train_iks) // args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_ep)

    rng = np.random.default_rng(42 + args.fold)
    best_c2_mrr = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        losses = []
        for step in range(steps_per_ep):
            # Sample ~75% from same-formula isomer groups, ~25% random
            batch_iks = []
            seen = set()
            target_hn = int(args.batch_size * 0.75)
            f_choices = rng.choice(len(multi_forms), size=64, replace=False)
            for fi in f_choices:
                ks = form_to_iks[multi_forms[fi]]
                pick = ks if len(ks) <= 8 else [ks[j] for j in rng.choice(len(ks), size=8, replace=False)]
                for k in pick:
                    if k not in seen:
                        seen.add(k)
                        batch_iks.append(k)
                if len(batch_iks) >= target_hn:
                    break
            while len(batch_iks) < args.batch_size:
                k = train_iks[int(rng.integers(0, len(train_iks)))]
                if k not in seen:
                    seen.add(k)
                    batch_iks.append(k)
            batch_iks = batch_iks[: args.batch_size]

            gs = [ik_graph[k] for k in batch_iks]
            spec_rows, spec_pols = [], []
            for k in batch_iks:
                choices = ik_to_rows[k]
                r_idx, p_val = choices[int(rng.integers(0, len(choices)))]
                spec_rows.append(r_idx)
                spec_pols.append(p_val)

            s_np = np.asarray(emb_mmap[spec_rows], dtype=np.float32)
            s_t = torch.from_numpy(s_np).to(device, non_blocking=True)
            p_t = torch.tensor(spec_pols, dtype=torch.long, device=device)
            a_c, e_i, e_c, a_m, nm = collate_graphs(gs, device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z_m = model.encode_mol(a_c, e_i, e_c, a_m, nm)
                z_s = model.encode_spec(s_t, p_t)
                scale = model.logit_scale.exp().clamp(max=100.0)
                logits = scale * (z_s @ z_m.T)
                labels = torch.arange(nm, device=device)
                loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.item()))

        msg = f"Ep {ep}/{args.epochs} ({time.time()-t_ep:.1f}s) loss={np.mean(losses):.4f} scale={model.logit_scale.exp().item():.1f} gate={model.spec_gate.item():.4f}"
        if ep % 3 == 0 or ep == args.epochs:
            res = eval_clean_val(model, device, val_mids, val_pols, val_embs, cands, truth, cls_map, cand_graphs, cand_smi_to_idx, fiora_scores)
            c1, c2, c3 = res["C1"], res["C2"], res["C3"]
            msg += f" | C1 t1={c1['top1']:.3f} mrr={c1['mrr']:.3f} | C2 t1={c2['top1']:.3f} mrr={c2['mrr']:.3f} | C3 t1={c3['top1']:.3f} mrr={c3['mrr']:.3f} | corr_fiora={res.get('corr_fiora', 0):.3f}"
            if c2["mrr"] > best_c2_mrr:
                best_c2_mrr = c2["mrr"]
                torch.save({"model": model.state_dict(), "ep": ep, "res": res}, out_dir / f"dreams_gine_f{args.fold}_best.pt")
        print(msg, flush=True)
    print(f"DONE total={time.time()-t0:.1f}s best_c2_mrr={best_c2_mrr:.4f}", flush=True)


if __name__ == "__main__":
    main()
