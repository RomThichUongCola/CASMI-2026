#!/usr/bin/env python3
"""DreaMS-GINE v2: Within-Formula Group InfoNCE + Normalized FiLM Spec Adapter + GINE + Morgan FP.

Fixes from v1 diagnosis:
1. L2-normalize frozen 1024-d DreaMS s_emb BEFORE adapter + FiLM(adduct, polarity) -> free 512-d projection.
2. Within-Formula Group InfoNCE (0.75 * L_within_formula + 0.25 * L_global) so model cannot cheat via mass/formula.
3. Add 2048-bit Morgan r=2 FP (dropout 0.25) alongside 4-layer GINE (d=320) -> 512-d normalized embedding.
"""
import argparse
import json
import math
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
import torch.nn as nn
import torch.nn.functional as F

ELEM = {6: 0, 7: 1, 8: 2, 16: 3, 15: 4, 9: 5, 17: 6, 35: 7, 53: 8, 5: 9, 14: 10, 34: 11}
ATOM_CARD = (13, 7, 5, 3, 2, 2, 4)
BOND_CARD = (4, 2, 2)
ADDUCT_MAP = {
    "[M+H]+": 0,
    "[M-H]-": 1,
    "[M+Na]+": 2,
    "[M+NH4]+": 3,
    "[M+K]+": 4,
    "[M+CH2O2-H]-": 5,
    "[M+HCOO]-": 5,
}


def adduct_to_id(a) -> int:
    return ADDUCT_MAP.get(str(a), 6)


def featurize_smiles(smiles: str):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, DataStructs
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

    fp_bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
    fp_arr = np.zeros((2048,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp_bv, fp_arr)
    fp_packed = np.packbits(fp_arr)
    return at, ed, bc, fp_packed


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


class DreaMSGINEv2(nn.Module):
    def __init__(self, d: int = 320, layers: int = 4, d_out: int = 512, drop: float = 0.15):
        super().__init__()
        self.d = d
        self.atom_emb = nn.ModuleList([nn.Embedding(n, d) for n in ATOM_CARD])
        self.bond_emb = nn.ModuleList([nn.Embedding(n, d) for n in BOND_CARD])
        self.gnn = nn.ModuleList([GINE(d) for _ in range(layers)])
        self.fp_proj = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(2048, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.mol_proj = nn.Sequential(
            nn.LayerNorm(3 * d),
            nn.Linear(3 * d, d_out * 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_out * 2, d_out),
        )
        # Spectrum adapter on L2-normalized DreaMS embedding + FiLM(adduct, polarity)
        self.spec_ln = nn.LayerNorm(1024)
        self.cond_emb = nn.Embedding(14, 1024 * 2)  # 7 adducts x 2 polarities -> gamma, beta
        nn.init.zeros_(self.cond_emb.weight)
        self.spec_mlp = nn.Sequential(
            nn.Linear(1024, 1024),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(1024, d_out),
        )
        self.spec_skip = nn.Linear(1024, d_out)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))
        self.register_buffer("bit_shifts", torch.arange(7, -1, -1, dtype=torch.uint8))

    def unpack_fp(self, fp_packed):
        # fp_packed: (B, 256) uint8 -> (B, 2048) float
        bits = (fp_packed.unsqueeze(-1) >> self.bit_shifts) & 1
        return bits.reshape(fp_packed.shape[0], 2048).float()

    def encode_mol(self, a_code, e_idx, e_code, a_mol, fp_packed, n_mols: int):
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
        fp_f = self.fp_proj(self.unpack_fp(fp_packed).to(h.dtype))
        mol_feat = torch.cat([mean_p, max_p, fp_f], dim=-1)
        return F.normalize(self.mol_proj(mol_feat), dim=-1)

    def encode_spec(self, s_emb, adduct_id, pol):
        s0 = F.normalize(s_emb, dim=-1)
        cond_idx = adduct_id * 2 + pol
        gb = self.cond_emb(cond_idx)
        gamma, beta = gb.chunk(2, dim=-1)
        h = self.spec_ln(s0) * (1.0 + gamma) + beta
        out = self.spec_skip(s0) + self.spec_mlp(h)
        return F.normalize(out, dim=-1)


def collate_graphs(graphs, device):
    a_list, e_list, ec_list, a_mol, fp_list = [], [], [], [], []
    offset = 0
    for i, (at, ed, bc, fp_p) in enumerate(graphs):
        na = at.shape[0]
        a_list.append(torch.from_numpy(at).long())
        a_mol.append(torch.full((na,), i, dtype=torch.long))
        fp_list.append(fp_p)
        if ed.shape[0] > 0:
            e_list.append(torch.from_numpy(ed).long() + offset)
            ec_list.append(torch.from_numpy(bc).long())
        offset += na
    a_code = torch.cat(a_list, dim=0).to(device, non_blocking=True)
    a_mol_t = torch.cat(a_mol, dim=0).to(device, non_blocking=True)
    fp_t = torch.from_numpy(np.stack(fp_list)).to(device, non_blocking=True)
    if e_list:
        e_idx = torch.cat(e_list, dim=0).to(device, non_blocking=True)
        e_code = torch.cat(ec_list, dim=0).to(device, non_blocking=True)
    else:
        e_idx = torch.zeros((0, 2), dtype=torch.long, device=device)
        e_code = torch.zeros((0, 3), dtype=torch.long, device=device)
    return a_code, e_idx, e_code, a_mol_t, fp_t, len(graphs)


def embed_clean_val(dreams_dir: Path, val_parquet: Path, device):
    sys.path.insert(0, str(dreams_dir))
    from dreams_minimal_model import embed_preprocessed, load_model, preprocess_spectrum
    d_model = load_model(str(dreams_dir / "embedding_model_state_dict.pt")).to(device).eval()
    df = pd.read_parquet(val_parquet)
    prep = []
    mids = df["molecule_id"].tolist()
    pols = [1 if str(m).lower().startswith("neg") else 0 for m in df["ionization_mode"]]
    adds = [adduct_to_id(a) for a in df["adduct"]]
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
    return mids, np.array(pols, np.int64), np.array(adds, np.int64), np.concatenate(embs, axis=0).astype(np.float32)


def eval_clean_val(model, device, val_mids, val_pols, val_adds, val_embs, cands, truth, cls_map, cand_graphs, cand_smi_to_idx, fiora_scores=None):
    from rdkit import Chem
    model.eval()
    uniq_smis = list(cand_smi_to_idx.keys())
    mol_embs = np.zeros((len(uniq_smis), 512), dtype=np.float32)
    valid_indices = [i for i, s in enumerate(uniq_smis) if cand_graphs[i] is not None]
    with torch.no_grad():
        for i in range(0, len(valid_indices), 512):
            b_idx = valid_indices[i : i + 512]
            gs = [cand_graphs[j] for j in b_idx]
            a_c, e_i, e_c, a_m, fp_t, nm = collate_graphs(gs, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = model.encode_mol(a_c, e_i, e_c, a_m, fp_t, nm).float().cpu().numpy()
            for k, orig_i in enumerate(b_idx):
                mol_embs[orig_i] = z[k]

        spec_embs = np.zeros((len(val_embs), 512), dtype=np.float32)
        for i in range(0, len(val_embs), 512):
            sb = torch.from_numpy(val_embs[i : i + 512]).to(device)
            pb = torch.from_numpy(val_pols[i : i + 512]).to(device)
            ab = torch.from_numpy(val_adds[i : i + 512]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                spec_embs[i : i + 512] = model.encode_spec(sb, ab, pb).float().cpu().numpy()

    mid_to_spec_idx = defaultdict(list)
    for i, m in enumerate(val_mids):
        mid_to_spec_idx[m].append(i)

    stats = {c: {"n": 0, "top1": 0, "mrr": 0.0} for c in ("C1", "C2", "C3")}
    gine_vals, fiora_vals = [], []
    for mid, cl in cls_map.items():
        if mid not in mid_to_spec_idx or mid not in cands:
            continue
        se = spec_embs[mid_to_spec_idx[mid]]
        c_smis = cands[mid]
        me = mol_embs[[cand_smi_to_idx[s] for s in c_smis]]
        scores = (se @ me.T).mean(axis=0)
        ranked_smis = [c_smis[j] for j in np.argsort(-scores)]
        tr_ik = truth.get(mid)
        stats[cl]["n"] += 1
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

    ik_to_rows = defaultdict(list)
    ik_smiles, ik_formula = {}, {}
    pol_arr = (idx["ionization_mode"].to_numpy() == "negative").astype(np.int64)
    add_arr = np.array([adduct_to_id(a) for a in idx["adduct"].to_numpy()], dtype=np.int64)
    iks = idx["inchikey14"].to_numpy()
    smis = idx["normalized_smiles"].to_numpy()
    forms = idx["molecular_formula"].to_numpy()
    for i in range(len(idx)):
        ik = iks[i]
        ik_to_rows[ik].append((int(orig_row_idx[i]), int(pol_arr[i]), int(add_arr[i])))
        if ik not in ik_smiles:
            ik_smiles[ik] = smis[i]
            ik_formula[ik] = forms[i]

    all_iks = sorted(ik_to_rows.keys())
    train_iks = [k for k in all_iks if (zlib.crc32(k.encode()) % 5) != args.fold]

    t_f = time.time()
    with Pool(processes=min(48, os.cpu_count() or 8)) as pool:
        feats = pool.map(featurize_smiles, [ik_smiles[k] for k in all_iks], chunksize=500)
    ik_graph = {k: g for k, g in zip(all_iks, feats) if g is not None}
    train_iks = [k for k in train_iks if k in ik_graph]
    print(f"Featurized {len(ik_graph)} mols (GINE+MorganFP) in {time.time()-t_f:.1f}s", flush=True)

    form_to_iks = defaultdict(list)
    for k in train_iks:
        form_to_iks[ik_formula[k]].append(k)
    multi_forms = [f for f, ks in form_to_iks.items() if len(ks) >= 2]
    print(f"Train multi-isomer formulas (>=2): {len(multi_forms)}", flush=True)

    cands = json.load(open("/workspace/fiora_train/cands_h17.json"))
    truth = json.load(open("/workspace/fiora_train/truth_h17.json"))
    cls_map = json.load(open("/workspace/fiora_train/cls_h17.json"))
    fs_path = Path("/workspace/ppr/eval/fiora_scores.json")
    fiora_scores = json.load(open(fs_path)) if fs_path.exists() else None

    uniq_cands = sorted({s for lst in cands.values() for s in lst})
    cand_smi_to_idx = {s: i for i, s in enumerate(uniq_cands)}
    with Pool(processes=min(32, os.cpu_count() or 8)) as pool:
        cand_graphs = pool.map(featurize_smiles, uniq_cands, chunksize=200)
    val_mids, val_pols, val_adds, val_embs = embed_clean_val(dreams_dir, Path("/workspace/fiora_train/val_test.parquet"), device)

    model = DreaMSGINEv2(d=320, layers=4, d_out=512, drop=0.15).to(device)
    print(f"DreaMSGINEv2 params: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_ep = max(1, len(train_iks) // args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_ep)

    rng = np.random.default_rng(42 + args.fold)
    best_c2_mrr = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        losses, w_losses, g_losses = [], [], []
        for step in range(steps_per_ep):
            # Sample formula groups up to batch_size (distinct ik14s)
            batch_iks = []
            group_spans = []  # (start, end) within batch for each multi-isomer formula
            seen = set()
            f_choices = rng.choice(len(multi_forms), size=80, replace=False)
            for fi in f_choices:
                ks = form_to_iks[multi_forms[fi]]
                pick = ks if len(ks) <= 12 else [ks[j] for j in rng.choice(len(ks), size=12, replace=False)]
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
                k = train_iks[int(rng.integers(0, len(train_iks)))]
                if k not in seen:
                    seen.add(k)
                    batch_iks.append(k)

            gs = [ik_graph[k] for k in batch_iks]
            spec_rows, spec_pols, spec_adds = [], [], []
            for k in batch_iks:
                choices = ik_to_rows[k]
                r_idx, p_val, a_val = choices[int(rng.integers(0, len(choices)))]
                spec_rows.append(r_idx)
                spec_pols.append(p_val)
                spec_adds.append(a_val)

            s_t = torch.from_numpy(np.asarray(emb_mmap[spec_rows], dtype=np.float32)).to(device, non_blocking=True)
            p_t = torch.tensor(spec_pols, dtype=torch.long, device=device)
            a_t = torch.tensor(spec_adds, dtype=torch.long, device=device)
            a_c, e_i, e_c, a_m, fp_t, nm = collate_graphs(gs, device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z_m = model.encode_mol(a_c, e_i, e_c, a_m, fp_t, nm)
                z_s = model.encode_spec(s_t, a_t, p_t)
                scale = model.logit_scale.exp().clamp(max=100.0)
                logits = scale * (z_s @ z_m.T)
                labels = torch.arange(nm, device=device)
                l_global = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

                # Within-formula group InfoNCE (strictly among same-formula isomers!)
                if group_spans:
                    wf_losses = []
                    for st, en in group_spans:
                        sub = logits[st:en, st:en]
                        sub_lbl = torch.arange(en - st, device=device)
                        wf_losses.append(0.5 * (F.cross_entropy(sub, sub_lbl) + F.cross_entropy(sub.T, sub_lbl)))
                    l_within = torch.stack(wf_losses).mean()
                else:
                    l_within = l_global
                loss = 0.75 * l_within + 0.25 * l_global

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.item()))
            w_losses.append(float(l_within.item()))
            g_losses.append(float(l_global.item()))

        msg = f"Ep {ep}/{args.epochs} ({time.time()-t_ep:.1f}s) loss={np.mean(losses):.4f} wf={np.mean(w_losses):.4f} gl={np.mean(g_losses):.4f} scale={model.logit_scale.exp().item():.1f}"
        if ep % 3 == 0 or ep == args.epochs:
            res = eval_clean_val(model, device, val_mids, val_pols, val_adds, val_embs, cands, truth, cls_map, cand_graphs, cand_smi_to_idx, fiora_scores)
            c1, c2, c3 = res["C1"], res["C2"], res["C3"]
            msg += f" | C1 t1={c1['top1']:.3f} mrr={c1['mrr']:.3f} | C2 t1={c2['top1']:.3f} mrr={c2['mrr']:.3f} | C3 t1={c3['top1']:.3f} mrr={c3['mrr']:.3f} | corr_fiora={res.get('corr_fiora', 0):.3f}"
            if c2["mrr"] > best_c2_mrr:
                best_c2_mrr = c2["mrr"]
                torch.save({"model": model.state_dict(), "ep": ep, "res": res}, out_dir / f"dreams_gine_v2_f{args.fold}_best.pt")
        print(msg, flush=True)
    print(f"DONE total={time.time()-t0:.1f}s best_c2_mrr={best_c2_mrr:.4f}", flush=True)


if __name__ == "__main__":
    main()
