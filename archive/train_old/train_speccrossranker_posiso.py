"""Positional-Isomer Hard-Negative Fine-Tuner for SpecCrossRanker (Pure-C3 Specialist).

Directly trains SpecCrossRankerV1 to distinguish a true molecule from 15 same-scaffold
mutated positional isomers (leaf substituent move, ring heteroatom swap, carbonyl shift,
double-bond migration), with BF16 + torch.compile + AdamW(fused=True) + pre-flight profiler.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

from casmi.nvidia_kernels import augment_peaks_timstof_np, detect_nvidia_caps
from casmi.speccrossranker import SpecCrossRankerV1
from casmi.specgraphnet_v3 import (
    ADDUCT_ALIASES,
    FP_AP_DIM,
    FP_R2_DIM,
    FP_R3_DIM,
    MACCS_DESC_DIM,
    MAX_PEAKS,
    META_DIM,
    expand_mol_feat_v3_torch,
    expand_peaks_v3_torch,
    featurize_molecule_v3,
    featurize_spectrum_v3,
)
from casmi.specmolgnn import MAX_ATOMS, PAIR_TRIU_LEN, expand_atom_feat_v1_torch, featurize_graph_v1

ADDUCT_DELTAS = {
    "[M+H]+": 1.007276, "[M+NH4]+": 18.033823, "[M-H2O+H]+": -17.003288, "[M-2H2O+H]+": -35.013853,
    "[M+Na]+": 22.989221, "[M+K]+": 38.963158, "[M-H]-": -1.007276, "[M-H2O-H]-": -19.018390,
    "[M+CH2O2-H]-": 44.998201, "[M+Cl]-": 34.969401, "[M]+": -0.000549, "[M]-": 0.000549,
}

_BAD_SMARTS_STR = (
    "[O,S]-[O,S]",
    "[O,N,S]-[O,N,S]-[O,N,S]",
    "C=C=C",
    "[O;H1][O,N]",
    "[#6]=[#6]=[#7,#8]",
)
_BAD_PATTERNS = None


def _get_bad_patterns():
    global _BAD_PATTERNS
    if _BAD_PATTERNS is None:
        _BAD_PATTERNS = [Chem.MolFromSmarts(p) for p in _BAD_SMARTS_STR]
    return _BAD_PATTERNS


def _valid_clean(m: Chem.Mol, target_nm: float, tol: float) -> str | None:
    try:
        Chem.SanitizeMol(m)
        if abs(Descriptors.ExactMolWt(m) - target_nm) > tol:
            return None
        for p in _get_bad_patterns():
            if p is not None and m.HasSubstructMatch(p):
                return None
        for a in m.GetAtoms():
            if a.GetFormalCharge() != 0 or a.GetNumRadicalElectrons() != 0:
                return None
        return Chem.MolToSmiles(m, isomericSmiles=False)
    except Exception:
        return None


def _mutate_posiso(smi: str, k_neg: int = 15) -> list[str]:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return []
    nm = float(Descriptors.ExactMolWt(mol))
    tol = max(0.008, nm * 15e-6)
    base_ik = Chem.MolToInchiKey(mol)[:14]
    out: list[str] = []
    seen_ik = {base_ik}

    def add_mol(m2: Chem.Mol) -> bool:
        s2 = _valid_clean(m2, nm, tol)
        if not s2 or s2 == smi:
            return False
        mc = Chem.MolFromSmiles(s2)
        if mc is None:
            return False
        ik = Chem.MolToInchiKey(mc)[:14]
        if ik in seen_ik:
            return False
        seen_ik.add(ik)
        out.append(s2)
        return len(out) >= k_neg

    # Op 1: Move single-bonded substituent (<=6 heavy atoms) to any open C/N/O
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        rw = Chem.RWMol(mol)
        rw.RemoveBond(a1, a2)
        frags = Chem.GetMolFrags(rw, asMols=False)
        if len(frags) != 2:
            continue
        f0, f1 = frags
        if len(f0) <= 6 and len(f1) >= 4:
            core_idx, sub_att, core_att = f1, (a1 if a1 in f0 else a2), (a2 if a2 in f1 else a1)
        elif len(f1) <= 6 and len(f0) >= 4:
            core_idx, sub_att, core_att = f0, (a2 if a2 in f1 else a1), (a1 if a1 in f0 else a2)
        else:
            continue
        for target in core_idx:
            if target == core_att:
                continue
            at = mol.GetAtomWithIdx(target)
            if at.GetAtomicNum() not in (6, 7, 8) or at.GetTotalNumHs() < 1:
                continue
            rw2 = Chem.RWMol(mol)
            rw2.RemoveBond(a1, a2)
            rw2.AddBond(sub_att, target, Chem.BondType.SINGLE)
            if add_mol(rw2.GetMol()):
                return out

    # Op 2: Ring heteroatom swap
    for ring in mol.GetRingInfo().AtomRings():
        hets = [i for i in ring if mol.GetAtomWithIdx(i).GetAtomicNum() in (7, 8, 16)]
        cs = [i for i in ring if mol.GetAtomWithIdx(i).GetAtomicNum() == 6]
        for h_idx in hets:
            h_at = mol.GetAtomWithIdx(h_idx)
            for c_idx in cs:
                if mol.GetAtomWithIdx(c_idx).GetDegree() != h_at.GetDegree():
                    continue
                rw = Chem.RWMol(mol)
                rw.GetAtomWithIdx(h_idx).SetAtomicNum(6)
                rw.GetAtomWithIdx(c_idx).SetAtomicNum(h_at.GetAtomicNum())
                if add_mol(rw.GetMol()):
                    return out

    # Op 3: Move carbonyl (=O) to CH2
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE:
            continue
        a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        at1, at2 = mol.GetAtomWithIdx(a1), mol.GetAtomWithIdx(a2)
        if at1.GetAtomicNum() == 8 and at1.GetDegree() == 1 and at2.GetAtomicNum() == 6:
            o_idx, c_idx = a1, a2
        elif at2.GetAtomicNum() == 8 and at2.GetDegree() == 1 and at1.GetAtomicNum() == 6:
            o_idx, c_idx = a2, a1
        else:
            continue
        for t_idx in range(mol.GetNumAtoms()):
            if t_idx in (o_idx, c_idx):
                continue
            tat = mol.GetAtomWithIdx(t_idx)
            if tat.GetAtomicNum() == 6 and tat.GetTotalNumHs() >= 2:
                rw = Chem.RWMol(mol)
                rw.RemoveBond(o_idx, c_idx)
                rw.AddBond(o_idx, t_idx, Chem.BondType.DOUBLE)
                if add_mol(rw.GetMol()):
                    return out

    # Op 4: Ester / Amide inversion (-C(=O)-X- <-> -X-C(=O)-)
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing():
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        au, av = mol.GetAtomWithIdx(u), mol.GetAtomWithIdx(v)
        pair = None
        if au.GetAtomicNum() == 6 and av.GetAtomicNum() in (7, 8) and av.GetDegree() == 2:
            pair = (u, v)
        elif av.GetAtomicNum() == 6 and au.GetAtomicNum() in (7, 8) and au.GetDegree() == 2:
            pair = (v, u)
        if pair is None:
            continue
        c_idx, x_idx = pair
        c_nbs = [nb.GetIdx() for nb in mol.GetAtomWithIdx(c_idx).GetNeighbors() if nb.GetIdx() != x_idx]
        has_dbl_o = any(
            mol.GetAtomWithIdx(nb).GetAtomicNum() == 8
            and mol.GetBondBetweenAtoms(c_idx, nb).GetBondType() == Chem.BondType.DOUBLE
            for nb in c_nbs
        )
        if not has_dbl_o:
            continue
        r1s = [nb for nb in c_nbs if not (mol.GetAtomWithIdx(nb).GetAtomicNum() == 8 and mol.GetBondBetweenAtoms(c_idx, nb).GetBondType() == Chem.BondType.DOUBLE)]
        r2s = [nb.GetIdx() for nb in mol.GetAtomWithIdx(x_idx).GetNeighbors() if nb.GetIdx() != c_idx]
        if len(r1s) == 1 and len(r2s) == 1:
            r1, r2 = r1s[0], r2s[0]
            if mol.GetBondBetweenAtoms(r1, x_idx) is None and mol.GetBondBetweenAtoms(r2, c_idx) is None:
                try:
                    rw = Chem.RWMol(mol)
                    rw.RemoveBond(r1, c_idx)
                    rw.RemoveBond(r2, x_idx)
                    rw.AddBond(r1, x_idx, Chem.BondType.SINGLE)
                    rw.AddBond(r2, c_idx, Chem.BondType.SINGLE)
                    if add_mol(rw.GetMol()):
                        return out
                except Exception:
                    pass

    # Op 5: Double-bond migration
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE or b.GetIsAromatic():
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        for pivot, other in ((u, v), (v, u)):
            for nb_a in mol.GetAtomWithIdx(pivot).GetNeighbors():
                w = nb_a.GetIdx()
                if w == other or nb_a.GetTotalNumHs() < 1:
                    continue
                b2 = mol.GetBondBetweenAtoms(pivot, w)
                if b2 is None or b2.GetBondType() != Chem.BondType.SINGLE or b2.GetIsAromatic():
                    continue
                try:
                    rw = Chem.RWMol(mol)
                    rw.GetBondBetweenAtoms(u, v).SetBondType(Chem.BondType.SINGLE)
                    rw.GetBondBetweenAtoms(pivot, w).SetBondType(Chem.BondType.DOUBLE)
                    if add_mol(rw.GetMol()):
                        return out
                except Exception:
                    pass
    return out


def _group_worker(item: tuple[str, str, int]):
    ik14, smi, k_neg = item
    negs = _mutate_posiso(smi, k_neg=k_neg)
    if len(negs) < min(8, k_neg):
        return None
    # Mix in up to 4 harder 2-hop positional isomers if available
    if len(negs) >= 6:
        hop2 = _mutate_posiso(negs[0], k_neg=4)
        seen_n = set(negs)
        seen_n.add(smi)
        extra = [h for h in hop2 if h not in seen_n][:4]
        if extra:
            negs = negs[: max(1, k_neg - len(extra))] + extra
    while len(negs) < k_neg:
        negs.append(negs[len(negs) % len(negs)])
    group_smis = [smi] + negs[:k_neg]
    r2_l, r3_l, ap_l, mc_l, at_l, na_l, pt_l = [], [], [], [], [], [], []
    for s in group_smis:
        mf = featurize_molecule_v3(s, canonicalize_tautomer=False)
        gf = featurize_graph_v1(s, canonicalize_tautomer=False)
        if mf is None or gf is None:
            return None
        r2_l.append(mf["fp_r2_u8"])
        r3_l.append(mf["fp_r3_pack"])
        ap_l.append(mf["fp_ap_pack"])
        mc_l.append(mf["maccs_desc_fp16"])
        at_l.append(gf["atom_u8"])
        na_l.append(np.uint8(gf["n_atoms"]))
        pt_l.append(gf["pair_triu_u8"])
    return (
        ik14,
        np.stack(r2_l), np.stack(r3_l), np.stack(ap_l), np.stack(mc_l),
        np.stack(at_l), np.asarray(na_l, dtype=np.uint8), np.stack(pt_l),
    )


def build_posiso_dataset(
    train_parquet: str,
    exclude_keys: set[str],
    n_mols: int,
    k_neg: int,
    n_workers: int,
    seed: int = 42,
):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    pf = pq.ParquetFile(train_parquet)
    mol_smi: dict[str, str] = {}
    mol_specs: dict[str, list[tuple]] = {}
    cols = ["normalized_smiles", "inchikey14", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "ingest_lib"]
    avail = set(pf.schema_arrow.names)
    use_cols = [c for c in cols if c in avail]

    # Prefer non-enveda180 NP/MassBank/GNPS/MoNA spectra first!
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=use_cols).to_pandas()
        if "ingest_lib" in tbl.columns:
            is_e180 = tbl["ingest_lib"].astype(str).str.contains("enveda-180|e180", case=False, na=False)
            tbl = tbl[~is_e180]
        for r in tbl.itertuples(index=False):
            ik = str(getattr(r, "inchikey14", ""))[:14]
            if not ik or ik in exclude_keys:
                continue
            add = str(r.adduct)
            if add not in ADDUCT_DELTAS:
                continue
            if ik not in mol_smi:
                if len(mol_smi) >= int(n_mols * 1.6):
                    continue
                mol_smi[ik] = str(r.normalized_smiles)
            if len(mol_specs.get(ik, [])) >= 4:
                continue
            ce = getattr(r, "collision_energy_ev", None)
            ce_v = 20.0 if ce is None or (isinstance(ce, (list, np.ndarray)) and len(ce) == 0) else float(np.nanmean(ce))
            pol = 1 if "pos" in str(r.ionization_mode).lower() or "+" in add else -1
            pmz = float(r.precursor_mz)
            nm = pmz - ADDUCT_DELTAS[add]
            f = featurize_spectrum_v3(np.asarray(r.ms2_mzs), np.asarray(r.ms2_normalized_intensities), pmz, nm, add, ce_ev=ce_v, polarity=pol)
            if f is not None:
                mol_specs.setdefault(ik, []).append((f["peaks_mz"], f["peaks_it_u16"], f["meta"], f["adduct_id"], f["peak_len"]))
        if len(mol_smi) >= int(n_mols * 1.6) and rg >= 6:
            break

    cand_iks = [ik for ik in mol_smi if ik in mol_specs]
    rng.shuffle(cand_iks)
    cand_iks = cand_iks[: int(n_mols * 1.35)]
    print(f"[posiso-data] Selected {len(cand_iks)} NP/exp mols from train.parquet in {time.time()-t0:.1f}s; generating {k_neg} positional isomers/mol...", flush=True)

    work = [(ik, mol_smi[ik], k_neg) for ik in cand_iks]
    groups = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_group_worker, work, chunksize=64):
            if res is not None:
                groups.append(res)
                if len(groups) >= n_mols:
                    break
    print(f"[posiso-data] Built {len(groups)} clean {k_neg+1}-way positional-isomer groups in {time.time()-t0:.1f}s!", flush=True)
    return groups, mol_specs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", required=True)
    ap.add_argument("--warm-ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-mols", type=int, default=12000)
    ap.add_argument("--k-neg", type=int, default=15)
    ap.add_argument("--batch-groups", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--backbone-lr", type=float, default=1.5e-5)
    ap.add_argument("--head-lr", type=float, default=1.5e-4)
    ap.add_argument("--bench-steps", type=int, default=15)
    ap.add_argument("--n-workers", type=int, default=10)
    ap.add_argument("--cache-pt", default="")
    ap.add_argument("--glob-weight", type=float, default=0.35)
    ap.add_argument("--save-name", default="speccrossranker_v4_posiso_ema.pt")
    args = ap.parse_args()

    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.cache_size_limit = 32
    caps = detect_nvidia_caps()
    print(f"[posiso] caps={caps}", flush=True)
    dev = torch.device("cuda")

    # Build strict zero-leak exclude set
    ex_keys: set[str] = set()
    for p, col in [
        ("artifacts/np_benchmark/np_benchmark_exclude_keys.parquet", None),
        ("artifacts/true_zero_leak_c3_val/true_c3_val_mols.parquet", "inchikey"),
        ("artifacts/offline_pipeline_val/ground_truth.parquet", "smiles"),
    ]:
        if Path(p).exists():
            t = pd.read_parquet(p)
            if col == "smiles":
                for s in t["smiles"].astype(str):
                    m = Chem.MolFromSmiles(s)
                    if m is not None:
                        ex_keys.add(Chem.MolToInchiKey(m)[:14])
            elif col and col in t.columns:
                ex_keys.update(t[col].astype(str).str[:14])
            else:
                ex_keys.update(t[t.columns[0]].astype(str).str[:14])
    print(f"[posiso] Strict zero-leak exclude keys: {len(ex_keys)}", flush=True)

    if args.cache_pt and Path(args.cache_pt).exists():
        print(f"[posiso] Loading cached groups from {args.cache_pt}...", flush=True)
        cobj = torch.load(args.cache_pt, map_location="cpu", weights_only=False)
        groups, mol_specs = cobj["groups"], cobj["mol_specs"]
    else:
        groups, mol_specs = build_posiso_dataset(args.train_parquet, ex_keys, args.n_mols, args.k_neg, args.n_workers)
        if args.cache_pt:
            Path(args.cache_pt).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"groups": groups, "mol_specs": mol_specs}, args.cache_pt)
            print(f"[posiso] Saved cache to {args.cache_pt}", flush=True)
    n_val = min(800, len(groups) // 10)
    val_groups = groups[:n_val]
    tr_groups = groups[n_val:]
    print(f"[posiso] Train groups={len(tr_groups)}, Val groups={len(val_groups)}, K={args.k_neg+1}", flush=True)

    net = SpecCrossRankerV1().to(dev)
    ck = torch.load(args.warm_ckpt, map_location="cpu", weights_only=False)
    sd = {k.replace("_orig_mod.", ""): v for k, v in ck.get("state_dict", ck).items()}
    net.load_state_dict(sd, strict=True)

    # Compile encode_spectra, encode_molecules, and batched pair scorer for Ampere/Ada BF16 speedup
    net.encode_spectra = torch.compile(net.encode_spectra, mode="default")
    net.encode_molecules = torch.compile(net.encode_molecules, mode="default")

    def _score_bg_raw(q_slots, c_slots, z_spec, z_mol, k_size: int):
        bg, p_dim, _ = q_slots.shape
        m_dim = c_slots.shape[1]
        h_n = net.pair_head.nhead
        h_d = net.pair_head.head_dim
        qh_b = net.pair_head.q_proj(q_slots).view(bg, p_dim, h_n, h_d).permute(0, 2, 1, 3)
        qh_all = qh_b.repeat_interleave(k_size, dim=0)
        ch_all = net.pair_head.c_proj(c_slots).view(bg * k_size, m_dim, h_n, h_d).permute(0, 2, 1, 3)
        q_rep = q_slots.repeat_interleave(k_size, dim=0)
        cos_all = (z_spec.repeat_interleave(k_size, dim=0) * z_mol).sum(dim=-1)
        return net.pair_head._score_from_preproj(q_rep, c_slots, qh_all, ch_all, cos_all).view(bg, k_size)

    score_bg_fn = torch.compile(_score_bg_raw, mode="default")
    compiled_net = net

    head_params, bb_params = [], []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if "pair_head" in name or "group_logit_scale" in name or "slot" in name:
            head_params.append(p)
        else:
            bb_params.append(p)
    opt = torch.optim.AdamW(
        [{"params": bb_params, "lr": args.backbone_lr}, {"params": head_params, "lr": args.head_lr}],
        weight_decay=0.01,
        fused=True,
    )

    K = args.k_neg + 1
    Bg = args.batch_groups

    def pack_groups_ram(g_list):
        """Pre-pack all groups into contiguous CPU RAM tensors ONCE (eliminates per-step np.concatenate + cudaHostAlloc)."""
        n = len(g_list)
        mz = np.zeros((n, 4, MAX_PEAKS), dtype=np.float32)
        it = np.zeros((n, 4, MAX_PEAKS), dtype=np.int32)
        mt = np.zeros((n, 4, META_DIM), dtype=np.float32)
        ad = np.zeros((n, 4), dtype=np.int64)
        pl = np.zeros((n, 4), dtype=np.int64)
        sv = np.zeros((n, 4), dtype=bool)
        for i, g in enumerate(g_list):
            for s_i, rec in enumerate(mol_specs[g[0]][:4]):
                mz[i, s_i] = rec[0]
                it[i, s_i] = rec[1].astype(np.int32)
                mt[i, s_i] = rec[2]
                ad[i, s_i] = rec[3]
                pl[i, s_i] = rec[4]
                sv[i, s_i] = True
        return (
            torch.from_numpy(mz),
            torch.from_numpy(it),
            torch.from_numpy(mt),
            torch.from_numpy(ad),
            torch.from_numpy(pl),
            torch.from_numpy(sv),
            torch.from_numpy(np.stack([g[1] for g in g_list], axis=0)),
            torch.from_numpy(np.stack([g[2] for g in g_list], axis=0)),
            torch.from_numpy(np.stack([g[3] for g in g_list], axis=0)),
            torch.from_numpy(np.stack([g[4] for g in g_list], axis=0)),
            torch.from_numpy(np.stack([g[5] for g in g_list], axis=0)),
            torch.from_numpy(np.stack([g[6] for g in g_list], axis=0)),
            torch.from_numpy(np.stack([g[7] for g in g_list], axis=0)),
        )

    tr_ram = pack_groups_ram(tr_groups)
    val_ram = pack_groups_ram(val_groups)

    def fetch_batch(ram_tup, idx_t: torch.Tensor):
        b = int(idx_t.shape[0])
        mz, it, mt, ad, pl, sv, r2, r3, ap_a, mc, at, na, pt = [t[idx_t].to(dev, non_blocking=True) for t in ram_tup]
        return (
            mz, it, mt, ad, pl, sv,
            r2.reshape(b * K, *r2.shape[2:]),
            r3.reshape(b * K, *r3.shape[2:]),
            ap_a.reshape(b * K, *ap_a.shape[2:]),
            mc.reshape(b * K, *mc.shape[2:]),
            at.reshape(b * K, *at.shape[2:]),
            na.reshape(b * K),
            pt.reshape(b * K, *pt.shape[2:]),
        )

    def eval_val(model_eval):
        model_eval.eval()
        top1s, mrrs = [], []
        n_v = len(val_groups)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for st in range(0, n_v, Bg):
                idx_t = torch.arange(st, min(st + Bg, n_v), dtype=torch.long)
                mz, it, mt, ad, pl, sv, r2, r3, ap_a, mc, at, na, pt = fetch_batch(val_ram, idx_t)
                tpk = expand_peaks_v3_torch(mz, it, mt, pl)
                so = model_eval.encode_spectra(tpk, mt, ad, pl, sv)
                mf = expand_mol_feat_v3_torch(r2, r3, ap_a, mc)[0]
                af = expand_atom_feat_v1_torch(at, na.to(torch.int32))
                mo = model_eval.encode_molecules(mf, af, na.to(torch.int32), pt)
                sc_mat = _score_bg_raw(so["q_slots"], mo["c_slots"], so["z_spec"], mo["z_mol"], K).float().cpu().numpy()
                for i in range(sc_mat.shape[0]):
                    ord_i = np.argsort(-sc_mat[i], kind="stable")
                    rk = int(np.where(ord_i == 0)[0][0]) + 1
                    top1s.append(float(rk == 1))
                    mrrs.append(1.0 / rk)
        return {"posiso_top1": round(float(np.mean(top1s)), 5), "posiso_mrr16": round(float(np.mean(mrrs)), 5)}

    base_ev = eval_val(net)
    print(f"[posiso] Ep 00 baseline (held-out {len(val_groups)} x 16-way pos-iso): {base_ev}", flush=True)

    # Pre-flight benchmark + torch.profiler!
    if args.bench_steps > 0:
        compiled_net.train()
        t_warm = time.time()
        for step in range(3):
            idx_t = torch.arange(step * Bg, (step + 1) * Bg, dtype=torch.long)
            mz, it, mt, ad, pl, sv, r2, r3, ap_a, mc, at, na, pt = fetch_batch(tr_ram, idx_t)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tpk = expand_peaks_v3_torch(mz, it, mt, pl)
                so = compiled_net.encode_spectra(tpk, mt, ad, pl, sv)
                mf = expand_mol_feat_v3_torch(r2, r3, ap_a, mc)[0]
                af = expand_atom_feat_v1_torch(at, na.to(torch.int32))
                mo = compiled_net.encode_molecules(mf, af, na.to(torch.int32), pt)
                scores = score_bg_fn(so["q_slots"], mo["c_slots"], so["z_spec"], mo["z_mol"], K)
                g_scale = torch.clamp(net.group_logit_scale, min=0.0, max=math.log(50.0)).exp()
                loss = F.cross_entropy(scores.float() * g_scale, torch.zeros(Bg, dtype=torch.long, device=dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()
        print(f"[posiso-bench] Compile warmup (3 steps): {time.time()-t_warm:.1f}s", flush=True)

        t_b0 = time.time()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as prof:
            for step in range(args.bench_steps):
                idx_t = torch.arange((step + 3) * Bg, (step + 4) * Bg, dtype=torch.long)
                mz, it, mt, ad, pl, sv, r2, r3, ap_a, mc, at, na, pt = fetch_batch(tr_ram, idx_t)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    tpk = expand_peaks_v3_torch(mz, it, mt, pl)
                    so = compiled_net.encode_spectra(tpk, mt, ad, pl, sv)
                    mf = expand_mol_feat_v3_torch(r2, r3, ap_a, mc)[0]
                    af = expand_atom_feat_v1_torch(at, na.to(torch.int32))
                    mo = compiled_net.encode_molecules(mf, af, na.to(torch.int32), pt)
                    scores = score_bg_fn(so["q_slots"], mo["c_slots"], so["z_spec"], mo["z_mol"], K)
                    g_scale = torch.clamp(net.group_logit_scale, min=0.0, max=math.log(50.0)).exp()
                    loss = F.cross_entropy(scores.float() * g_scale, torch.zeros(Bg, dtype=torch.long, device=dev))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            torch.cuda.synchronize()
        dt = time.time() - t_b0
        steps_per_ep = len(tr_groups) // Bg
        vram_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"[posiso-bench] {args.bench_steps} steps in {dt:.2f}s ({args.bench_steps/dt:.2f} step/s, {args.bench_steps*Bg/dt:.1f} groups/s) | VRAM={vram_gb:.2f}GB | est_ep={steps_per_ep/(args.bench_steps/dt):.1f}s | est_{args.epochs}ep={args.epochs*steps_per_ep/(args.bench_steps/dt)/60:.1f}m", flush=True)
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=8), flush=True)
        return

    # Full training with Cosine LR + Foreach EMA
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_per_ep = len(tr_groups) // Bg
    total_steps = args.epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=1e-6)
    ema_sd = {k: v.detach().clone().float() for k, v in net.state_dict().items()}
    ema_float_keys = [k for k, v in net.state_dict().items() if v.is_floating_point()]
    ema_float_vals = [ema_sd[k] for k in ema_float_keys]
    best_mrr = base_ev["posiso_mrr16"]
    history = [{"epoch": 0, "eval": base_ev}]
    rng = np.random.default_rng(42)

    for ep in range(1, args.epochs + 1):
        compiled_net.train()
        t_ep = time.time()
        order = torch.from_numpy(rng.permutation(len(tr_groups)))
        losses, accs = [], []
        for s_idx in range(steps_per_ep):
            idx_t = order[s_idx * Bg : (s_idx + 1) * Bg]
            mz, it, mt, ad, pl, sv, r2, r3, ap_a, mc, at, na, pt = fetch_batch(tr_ram, idx_t)
            mz, it, mt, pl = augment_peaks_timstof_np(mz, it, mt, pl, noise_prob=0.35)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tpk = expand_peaks_v3_torch(mz, it, mt, pl)
                so = compiled_net.encode_spectra(tpk, mt, ad, pl, sv)
                mf = expand_mol_feat_v3_torch(r2, r3, ap_a, mc)[0]
                af = expand_atom_feat_v1_torch(at, na.to(torch.int32))
                mo = compiled_net.encode_molecules(mf, af, na.to(torch.int32), pt)
                scores = score_bg_fn(so["q_slots"], mo["c_slots"], so["z_spec"], mo["z_mol"], K)
                g_scale = torch.clamp(net.group_logit_scale, min=0.0, max=math.log(50.0)).exp()
                loss_pos = F.cross_entropy(scores.float() * g_scale, torch.zeros(Bg, dtype=torch.long, device=dev))
                # Preserve global retrieval alignment on the Bg true molecules!
                z_true = mo["z_mol"][0::K].float()
                z_sp = so["z_spec"].float()
                l_scale = torch.clamp(net.logit_scale, min=0.0, max=math.log(100.0)).exp()
                logits_g = (z_sp @ z_true.T) * l_scale
                lbl_g = torch.arange(Bg, device=dev)
                loss_glob = 0.5 * (F.cross_entropy(logits_g, lbl_g) + F.cross_entropy(logits_g.T, lbl_g))
                loss = loss_pos + args.glob_weight * loss_glob
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                cur_sd = net.state_dict()
                torch._foreach_lerp_(ema_float_vals, [cur_sd[k].detach().float() for k in ema_float_keys], 0.005)
                losses.append(float(loss.item()))
                accs.append(float((scores.argmax(dim=1) == 0).float().mean().item()))

        # Eval EMA weights
        orig_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
        net.load_state_dict({k: v.to(orig_sd[k].dtype) for k, v in ema_sd.items()}, strict=True)
        ev = eval_val(net)
        dt_ep = time.time() - t_ep
        print(f"[posiso] Ep {ep}/{args.epochs} ({dt_ep:.1f}s) | loss={np.mean(losses):.4f} top1_tr={np.mean(accs):.4f} | val={ev}", flush=True)
        history.append({"epoch": ep, "loss": round(float(np.mean(losses)), 4), "sec": round(dt_ep, 1), "eval": ev})
        (out_dir / "progress.json").write_text(json.dumps(history, indent=2))
        if ev["posiso_mrr16"] >= best_mrr:
            best_mrr = ev["posiso_mrr16"]
            torch.save({"state_dict": {k: v.cpu() for k, v in net.state_dict().items()}, "epoch": ep, "eval": ev}, out_dir / args.save_name)
        net.load_state_dict(orig_sd, strict=True)
    print(f"[posiso] DONE! Best posiso_mrr16={best_mrr:.5f} saved to {out_dir / args.save_name}", flush=True)


if __name__ == "__main__":
    main()
