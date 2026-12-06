"""Pure-C3 De Novo Search v4: 8-Operator Exact-Formula Evolutionary Graph Search
(including 2-opt bond rewiring, ester/amide flip, ring-open/close, Union>25 seeding)
guided by SpecCrossRanker-v4-PosIso + SpecCrossRanker-v3-Hard.

Fast multiprocessing featurization + GPU batch scoring on 92 Pure-C3 molecules
(0.512 baseline = 0/92 = 0.00000).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

from casmi.speccrossranker import SpecCrossRankerV1
from casmi.specgraphnet_v3 import (
    MAX_PEAKS,
    META_DIM,
    expand_mol_feat_v3_torch,
    expand_peaks_v3_torch,
    featurize_molecule_v3,
    featurize_spectrum_v3,
)
from casmi.specmolgnn import expand_atom_feat_v1_torch, featurize_graph_v1

ADDUCT_DELTAS = {
    "[M+H]+": 1.007276,
    "[M+NH4]+": 18.034374,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M-H2O+H]+": -17.003288,
    "[M-2H2O+H]+": -35.013853,
    "[M-H]-": -1.007276,
    "[M-H2O-H]-": -19.017841,
    "[M+CH2O2-H]-": 44.998201,
    "[M+FA-H]-": 44.998201,
    "[M+Cl]-": 34.969402,
}


def _can(s: str) -> str | None:
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    try:
        Chem.SanitizeMol(m)
        return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
    except Exception:
        return None


def _ik14(s: str) -> str | None:
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


def _mutate_8op_worker(args_t: tuple[str, int]) -> list[str]:
    """8-operator exact-formula isomer generator."""
    smi, max_out = args_t
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() < 6 or mol.GetNumAtoms() > 64:
        return []
    orig_f = rdMolDescriptors.CalcMolFormula(mol)
    orig_c = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    out: set[str] = set()

    def _try_add(rw: Chem.RWMol) -> bool:
        try:
            m2 = rw.GetMol()
            if len(Chem.GetMolFrags(m2)) != 1:
                return False
            Chem.SanitizeMol(m2)
            if rdMolDescriptors.CalcMolFormula(m2) != orig_f:
                return False
            c = Chem.MolToSmiles(m2, isomericSmiles=False, canonical=True)
            if c != orig_c:
                out.add(c)
                return True
        except Exception:
            pass
        return False

    h_hosts = [a.GetIdx() for a in mol.GetAtoms() if a.GetTotalNumHs() >= 1 and a.GetAtomicNum() in (6, 7, 8)]

    # Op 1: Leaf move
    leaves = [
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetDegree() == 1 and not a.IsInRing() and a.GetBonds()[0].GetBondType() == Chem.BondType.SINGLE
    ]
    for li in leaves[:12]:
        nb = mol.GetAtomWithIdx(li).GetNeighbors()[0].GetIdx()
        for hi in h_hosts:
            if hi == nb or hi == li:
                continue
            try:
                rw = Chem.RWMol(mol)
                rw.RemoveBond(li, nb)
                rw.AddBond(li, hi, Chem.BondType.SINGLE)
                _try_add(rw)
            except Exception:
                continue
            if len(out) >= max_out:
                return list(out)[:max_out]

    # Op 2: Carbonyl =O move
    dbl_o = [
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetAtomicNum() == 8 and a.GetDegree() == 1 and a.GetBonds()[0].GetBondType() == Chem.BondType.DOUBLE
    ]
    h2_hosts = [a.GetIdx() for a in mol.GetAtoms() if a.GetTotalNumHs() >= 2 and a.GetAtomicNum() == 6]
    for oi in dbl_o[:6]:
        nb = mol.GetAtomWithIdx(oi).GetNeighbors()[0].GetIdx()
        for hi in h2_hosts:
            if hi == nb:
                continue
            try:
                rw = Chem.RWMol(mol)
                rw.RemoveBond(oi, nb)
                rw.AddBond(oi, hi, Chem.BondType.DOUBLE)
                _try_add(rw)
            except Exception:
                continue
            if len(out) >= max_out:
                return list(out)[:max_out]

    # Op 3: Heteroatom swap (C <-> N/O with matching degree & aromaticity)
    het_atoms = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() in (7, 8)]
    c_atoms = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6]
    for hi in het_atoms[:8]:
        ha = mol.GetAtomWithIdx(hi)
        h_num, h_deg = ha.GetAtomicNum(), ha.GetDegree()
        for ci in c_atoms:
            ca = mol.GetAtomWithIdx(ci)
            if ca.GetDegree() != h_deg or ca.GetIsAromatic() != ha.GetIsAromatic():
                continue
            try:
                rw = Chem.RWMol(mol)
                rw.GetAtomWithIdx(hi).SetAtomicNum(6)
                rw.GetAtomWithIdx(ci).SetAtomicNum(h_num)
                _try_add(rw)
            except Exception:
                continue
            if len(out) >= max_out:
                return list(out)[:max_out]

    # Op 4: Double-bond migration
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
                    _try_add(rw)
                except Exception:
                    continue
                if len(out) >= max_out:
                    return list(out)[:max_out]

    # Op 5: Ring-attached branch move
    for b in mol.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if mol.GetAtomWithIdx(u).IsInRing() == mol.GetAtomWithIdx(v).IsInRing():
            continue
        ring_a, branch_a = (u, v) if mol.GetAtomWithIdx(u).IsInRing() else (v, u)
        for hi in h_hosts[:12]:
            if hi == ring_a or hi == branch_a or not mol.GetAtomWithIdx(hi).IsInRing():
                continue
            if mol.GetBondBetweenAtoms(branch_a, hi) is not None:
                continue
            try:
                rw = Chem.RWMol(mol)
                rw.RemoveBond(ring_a, branch_a)
                rw.AddBond(branch_a, hi, Chem.BondType.SINGLE)
                _try_add(rw)
            except Exception:
                continue
            if len(out) >= max_out:
                return list(out)[:max_out]

    # Op 6: Ester / Amide inversion (-C(=O)-X- <-> -X-C(=O)-)
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing():
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        au, av = mol.GetAtomWithIdx(u), mol.GetAtomWithIdx(v)
        # Check if one is carbonyl C and other is O/N with degree 2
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
        r1_list = [nb for nb in c_nbs if not (mol.GetAtomWithIdx(nb).GetAtomicNum() == 8 and mol.GetBondBetweenAtoms(c_idx, nb).GetBondType() == Chem.BondType.DOUBLE)]
        r2_list = [nb.GetIdx() for nb in mol.GetAtomWithIdx(x_idx).GetNeighbors() if nb.GetIdx() != c_idx]
        if len(r1_list) == 1 and len(r2_list) == 1:
            r1, r2 = r1_list[0], r2_list[0]
            if mol.GetBondBetweenAtoms(r1, x_idx) is None and mol.GetBondBetweenAtoms(r2, c_idx) is None:
                try:
                    rw = Chem.RWMol(mol)
                    rw.RemoveBond(r1, c_idx)
                    rw.RemoveBond(r2, x_idx)
                    rw.AddBond(r1, x_idx, Chem.BondType.SINGLE)
                    rw.AddBond(r2, c_idx, Chem.BondType.SINGLE)
                    _try_add(rw)
                except Exception:
                    pass

    # Op 7: 2-opt single-bond rewiring (changes ring size / swaps linkers & substituents)
    single_bonds = [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        for b in mol.GetBonds()
        if b.GetBondType() == Chem.BondType.SINGLE and not b.GetIsAromatic()
    ]
    n_sb = min(len(single_bonds), 14)
    for i in range(n_sb):
        u, v = single_bonds[i]
        for j in range(i + 1, n_sb):
            x, y = single_bonds[j]
            if len({u, v, x, y}) < 4:
                continue
            for (a1, b1, a2, b2) in ((u, x, v, y), (u, y, v, x)):
                if mol.GetBondBetweenAtoms(a1, b1) is not None or mol.GetBondBetweenAtoms(a2, b2) is not None:
                    continue
                try:
                    rw = Chem.RWMol(mol)
                    rw.RemoveBond(u, v)
                    rw.RemoveBond(x, y)
                    rw.AddBond(a1, b1, Chem.BondType.SINGLE)
                    rw.AddBond(a2, b2, Chem.BondType.SINGLE)
                    _try_add(rw)
                except Exception:
                    continue
                if len(out) >= max_out:
                    return list(out)[:max_out]

    # Op 8: Ring-size contraction/expansion via ring-bond break + adjacent double-bond
    for b in mol.GetBonds():
        if b.GetBondType() == Chem.BondType.SINGLE and b.IsInRing() and not b.GetIsAromatic():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            au, av = mol.GetAtomWithIdx(u), mol.GetAtomWithIdx(v)
            if au.GetTotalNumHs() >= 1:
                for nb in au.GetNeighbors():
                    w = nb.GetIdx()
                    if w == v or nb.GetTotalNumHs() < 1:
                        continue
                    b2 = mol.GetBondBetweenAtoms(u, w)
                    if b2 is not None and b2.GetBondType() == Chem.BondType.SINGLE and not b2.GetIsAromatic():
                        try:
                            rw = Chem.RWMol(mol)
                            rw.RemoveBond(u, v)
                            rw.GetBondBetweenAtoms(u, w).SetBondType(Chem.BondType.DOUBLE)
                            _try_add(rw)
                        except Exception:
                            continue
                        if len(out) >= max_out:
                            return list(out)[:max_out]

    return list(out)[:max_out]


def _feat_worker(s: str):
    mf = featurize_molecule_v3(s, canonicalize_tautomer=False)
    gf = featurize_graph_v1(s, canonicalize_tautomer=False)
    if mf is None or gf is None:
        return s, None
    return s, (
        mf["fp_r2_u8"], mf["fp_r3_pack"], mf["fp_ap_pack"], mf["maccs_desc_fp16"],
        gf["atom_u8"], np.uint8(gf["n_atoms"]), gf["pair_triu_u8"],
    )


def load_model(ckpt_path: str, dev: torch.device) -> SpecCrossRankerV1:
    net = SpecCrossRankerV1().to(dev)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k.replace("_orig_mod.", ""): v for k, v in ck.get("state_dict", ck).items()}
    net.load_state_dict(sd, strict=True)
    net.eval()
    return net


@torch.inference_mode()
def encode_query_spectra(net: SpecCrossRankerV1, rows: list, dev: torch.device):
    mz = np.zeros((1, 4, MAX_PEAKS), dtype=np.float32)
    it = np.zeros((1, 4, MAX_PEAKS), dtype=np.int32)
    mt = np.zeros((1, 4, META_DIM), dtype=np.float32)
    ad = np.zeros((1, 4), dtype=np.int64)
    pl = np.zeros((1, 4), dtype=np.int64)
    sv = np.zeros((1, 4), dtype=bool)
    k = 0
    for r in rows[:4]:
        add = str(r.adduct)
        if add not in ADDUCT_DELTAS:
            continue
        pmz = float(r.precursor_mz)
        nm = pmz - ADDUCT_DELTAS[add]
        pol = 1 if "+" in add else -1
        f = featurize_spectrum_v3(
            np.asarray(r.ms2_mzs), np.asarray(r.ms2_normalized_intensities),
            pmz, nm, add, ce_ev=20.0, polarity=pol,
        )
        if f is None:
            continue
        mz[0, k], it[0, k], mt[0, k], ad[0, k], pl[0, k], sv[0, k] = (
            f["peaks_mz"], f["peaks_it_u16"].astype(np.int32), f["meta"], f["adduct_id"], f["peak_len"], True,
        )
        k += 1
    if k == 0:
        return None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tpk = expand_peaks_v3_torch(
            torch.from_numpy(mz).to(dev), torch.from_numpy(it).to(dev),
            torch.from_numpy(mt).to(dev), torch.from_numpy(pl).to(dev),
        )
        return net.encode_spectra(
            tpk, torch.from_numpy(mt).to(dev), torch.from_numpy(ad).to(dev),
            torch.from_numpy(pl).to(dev), torch.from_numpy(sv).to(dev),
        )


@torch.inference_mode()
def score_smiles_both(m3, m4, so3, so4, smis: list[str], feat_cache: dict, ex: ProcessPoolExecutor, dev: torch.device, bs: int = 256):
    missing = [s for s in smis if s not in feat_cache]
    if missing:
        for s, val in ex.map(_feat_worker, missing, chunksize=32):
            feat_cache[s] = val
    valid_idx, feats = [], []
    for i, s in enumerate(smis):
        if feat_cache.get(s) is not None:
            valid_idx.append(i)
            feats.append(feat_cache[s])
    s3 = np.full(len(smis), -1e9, dtype=np.float32)
    s4 = np.full(len(smis), -1e9, dtype=np.float32)
    if not valid_idx:
        return s3, s4
    q3s, q3z = so3["q_slots"][0], so3["z_spec"][0]
    q4s, q4z = so4["q_slots"][0], so4["z_spec"][0]
    for st in range(0, len(valid_idx), bs):
        ch = feats[st : st + bs]
        r2 = torch.from_numpy(np.stack([x[0] for x in ch])).to(dev)
        r3 = torch.from_numpy(np.stack([x[1] for x in ch])).to(dev)
        ap_a = torch.from_numpy(np.stack([x[2] for x in ch])).to(dev)
        mc = torch.from_numpy(np.stack([x[3] for x in ch])).to(dev)
        at = torch.from_numpy(np.stack([x[4] for x in ch])).to(dev)
        na = torch.from_numpy(np.asarray([x[5] for x in ch], dtype=np.uint8)).to(dev)
        pt = torch.from_numpy(np.stack([x[6] for x in ch])).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mf = expand_mol_feat_v3_torch(r2, r3, ap_a, mc)[0]
            af = expand_atom_feat_v1_torch(at, na.to(torch.int32))
            mo3 = m3.encode_molecules(mf, af, na.to(torch.int32), pt)
            mo4 = m4.encode_molecules(mf, af, na.to(torch.int32), pt)
            p3 = m3.pair_head.score_query_candidates(q3s, mo3["c_slots"], q3z, mo3["z_mol"], chunk_size=256).float().cpu().numpy()
            p4 = m4.pair_head.score_query_candidates(q4s, mo4["c_slots"], q4z, mo4["z_mol"], chunk_size=256).float().cpu().numpy()
        for j, vi in enumerate(valid_idx[st : st + bs]):
            s3[vi] = p3[j]
            s4[vi] = p4[j]
    return s3, s4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-dir", default="artifacts/offline_pipeline_val")
    ap.add_argument("--union-keys", required=True)
    ap.add_argument("--v3-ckpt", required=True)
    ap.add_argument("--v4-ckpt", required=True)
    ap.add_argument("--n-gens", type=int, default=4)
    ap.add_argument("--beam", type=int, default=24)
    ap.add_argument("--max-mut", type=int, default=40)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda")
    val_dir = Path(args.val_dir)
    gt = pd.read_parquet(val_dir / "ground_truth.parquet")
    test_df = pd.read_parquet(val_dir / "test.parquet")
    sub = pd.read_csv(val_dir / "stage_cache_0512/submission.csv")
    uk = pd.read_parquet(args.union_keys)

    sub_map = {str(r.molecule_id): [s.strip() for s in str(r.smiles).split(";") if s.strip()] for r in sub.itertuples(index=False)}
    union_map = {str(mid): grp["smiles"].tolist() for mid, grp in uk.groupby("molecule_id", sort=False)}
    spec_by_mid = {}
    for r in test_df.itertuples(index=False):
        spec_by_mid.setdefault(str(r.molecule_id), []).append(r)

    pure_c3 = []
    for r in gt.itertuples(index=False):
        mid = str(r.molecule_id)
        if str(r.class_label) != "C3":
            continue
        gt_ik = str(r.inchikey14)[:14]
        cands = sub_map.get(mid, [])
        if any(_ik14(c) == gt_ik for c in cands):
            continue
        # Seed from Union >25 (up to 48 seeds)
        seeds = union_map.get(mid, cands)[:48]
        pure_c3.append((mid, str(r.smiles), gt_ik, seeds))
    print(f"[evol-v4] Loaded {len(pure_c3)} Pure-C3 mols | gens={args.n_gens}, beam={args.beam}, 8-op", flush=True)

    m3 = load_model(args.v3_ckpt, dev)
    m4 = load_model(args.v4_ckpt, dev)
    feat_cache: dict = {}

    stats = {k: {"pool": 0, "top25": 0, "top1": 0, "mrr25": 0.0} for k in ("v3_hard", "v4_posiso", "blend_50_50", "blend_30_70", "blend_qed")}

    with ProcessPoolExecutor(max_workers=10) as ex:
        for qi, (mid, gt_smi, gt_ik, seeds) in enumerate(pure_c3, 1):
            rows = spec_by_mid.get(mid, [])
            so3 = encode_query_spectra(m3, rows, dev)
            so4 = encode_query_spectra(m4, rows, dev)
            if so3 is None or so4 is None:
                continue

            pool: dict[str, str] = {}
            for s in seeds:
                cs = _can(s)
                if cs:
                    pool[cs] = cs
            all_p = list(pool.keys())
            s3, s4 = score_smiles_both(m3, m4, so3, so4, all_p, feat_cache, ex, dev)
            sb = 0.4 * ((s3 - s3.mean()) / (s3.std() + 1e-6)) + 0.6 * ((s4 - s4.mean()) / (s4.std() + 1e-6))
            frontier = [all_p[i] for i in np.argsort(-sb)[: args.beam]]

            for gen in range(args.n_gens):
                mut_lists = list(ex.map(_mutate_8op_worker, [(p, args.max_mut) for p in frontier]))
                for ml in mut_lists:
                    for mut in ml:
                        if mut not in pool:
                            pool[mut] = mut
                all_p = list(pool.keys())
                s3, s4 = score_smiles_both(m3, m4, so3, so4, all_p, feat_cache, ex, dev)
                sb = 0.4 * ((s3 - s3.mean()) / (s3.std() + 1e-6)) + 0.6 * ((s4 - s4.mean()) / (s4.std() + 1e-6))
                frontier = [all_p[i] for i in np.argsort(-sb)[: args.beam]]

            # Final ranking comparison on identical evolved pool
            all_p = list(pool.keys())
            s3, s4 = score_smiles_both(m3, m4, so3, so4, all_p, feat_cache, ex, dev)
            s3z = (s3 - s3.mean()) / (s3.std() + 1e-6)
            s4z = (s4 - s4.mean()) / (s4.std() + 1e-6)
            qeds = np.array([QED.qed(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) else 0.0 for s in all_p], dtype=np.float32)
            qeds_z = (qeds - qeds.mean()) / (qeds.std() + 1e-6)

            iks = [_ik14(s) for s in all_p]
            in_pool = gt_ik in iks
            rank_modes = {
                "v3_hard": s3,
                "v4_posiso": s4,
                "blend_50_50": 0.5 * s3z + 0.5 * s4z,
                "blend_30_70": 0.3 * s3z + 0.7 * s4z,
                "blend_qed": 0.35 * s3z + 0.65 * s4z + 0.10 * qeds_z,
            }
            for k_m, sc_v in rank_modes.items():
                if in_pool:
                    stats[k_m]["pool"] += 1
                    ord_i = np.argsort(-sc_v)
                    r_iks = [iks[i] for i in ord_i]
                    rk = r_iks.index(gt_ik) + 1
                    if rk <= 25:
                        stats[k_m]["top25"] += 1
                        stats[k_m]["mrr25"] += 1.0 / rk
                    if rk == 1:
                        stats[k_m]["top1"] += 1
            if qi % 20 == 0 or qi == len(pure_c3):
                print(f"[evol-v4] {qi}/{len(pure_c3)} ({time.time()-t0:.1f}s) | pool_hits={stats['v4_posiso']['pool']} | v4_top25={stats['v4_posiso']['top25']} | b30_70_top25={stats['blend_30_70']['top25']}", flush=True)

    n_q = len(pure_c3)
    out_res = {}
    print("\n=== PURE-C3 8-OP EVOLUTIONARY GRAPH SEARCH v4 RESULTS ===")
    for k_m, st in stats.items():
        r_d = {
            "pool_hit": st["pool"],
            "pool_pct": round(100.0 * st["pool"] / n_q, 2),
            "top25_hit": st["top25"],
            "top25_pct": round(100.0 * st["top25"] / n_q, 2),
            "top1_hit": st["top1"],
            "mrr25": round(st["mrr25"] / n_q, 5),
        }
        out_res[k_m] = r_d
        print(f"  {k_m:12s} | pool={r_d['pool_hit']:2d}/{n_q} ({r_d['pool_pct']:5.2f}%) | top25={r_d['top25_hit']:2d}/{n_q} ({r_d['top25_pct']:5.2f}%) | top1={r_d['top1_hit']:2d}/{n_q} | MRR@25={r_d['mrr25']:.5f}", flush=True)

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(out_res, indent=2))


if __name__ == "__main__":
    main()
