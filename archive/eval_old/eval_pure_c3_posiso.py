"""Head-to-head Pure-C3 (91 missing C3 mols) & 400-mol Union Reranking benchmark:
SpecCrossRanker-v3-Hard vs SpecCrossRanker-v4-PosIso vs 50/50 Blend.

Tests:
  1. Clean 5-Operator Evolutionary Graph Search on the 91 Pure-C3 molecules
     (seeded ONLY from 0.512 retrieval Top-25 + formula-consistent mutations; zero leak).
  2. Exact comparison of Pool Hit@All, Top-25 Hit, Top-1 Hit, MRR@25 for:
     - v3_hard
     - v4_posiso
     - blend (0.5 * v3_hard + 0.5 * v4_posiso)
  3. 400-mol Union (C1 / C2 / C3) zero-shot rescoring check to verify no retrieval regression.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

from casmi.speccrossranker import SpecCrossRankerV1
from casmi.specgraphnet_v3 import (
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


def _formula(s: str) -> str | None:
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    return rdMolDescriptors.CalcMolFormula(m)


def _mutate_clean_5op(smi: str, max_out: int = 40) -> list[str]:
    """Clean 5-operator exact-formula positional-isomer / scaffold-preserving mutations."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() < 6 or mol.GetNumAtoms() > 64:
        return []
    orig_f = rdMolDescriptors.CalcMolFormula(mol)
    orig_c = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    out: set[str] = set()

    def _try_add(rw: Chem.RWMol) -> None:
        try:
            m2 = rw.GetMol()
            Chem.SanitizeMol(m2)
            if rdMolDescriptors.CalcMolFormula(m2) != orig_f:
                return
            c = Chem.MolToSmiles(m2, isomericSmiles=False, canonical=True)
            if c != orig_c:
                out.add(c)
        except Exception:
            pass

    n = mol.GetNumAtoms()
    # Op 1: Move leaf single-bonded substituent (CH3, OH, NH2, F, Cl, Br) to another H-bearing atom
    leaves = [
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetDegree() == 1 and not a.IsInRing() and a.GetBonds()[0].GetBondType() == Chem.BondType.SINGLE
    ]
    h_hosts = [a.GetIdx() for a in mol.GetAtoms() if a.GetTotalNumHs() >= 1 and a.GetAtomicNum() in (6, 7, 8)]
    for li in leaves[:12]:
        nb = mol.GetAtomWithIdx(li).GetNeighbors()[0].GetIdx()
        for hi in h_hosts:
            if hi == nb or hi == li:
                continue
            rw = Chem.RWMol(mol)
            rw.RemoveBond(li, nb)
            rw.AddBond(li, hi, Chem.BondType.SINGLE)
            _try_add(rw)
            if len(out) >= max_out:
                return list(out)[:max_out]

    # Op 2: Move =O (carbonyl) to another CH2 / NH host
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
            rw = Chem.RWMol(mol)
            rw.RemoveBond(oi, nb)
            rw.AddBond(oi, hi, Chem.BondType.DOUBLE)
            _try_add(rw)
            if len(out) >= max_out:
                return list(out)[:max_out]

    # Op 3: Ring/chain heteroatom swap (C-N, C-O, N-O with same valence/H adjustment)
    het_atoms = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() in (7, 8)]
    c_atoms = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6]
    for hi in het_atoms[:8]:
        ha = mol.GetAtomWithIdx(hi)
        h_num, h_deg = ha.GetAtomicNum(), ha.GetDegree()
        for ci in c_atoms:
            ca = mol.GetAtomWithIdx(ci)
            if ca.GetDegree() != h_deg:
                continue
            if ca.GetIsAromatic() != ha.GetIsAromatic():
                continue
            rw = Chem.RWMol(mol)
            rw.GetAtomWithIdx(hi).SetAtomicNum(6)
            rw.GetAtomWithIdx(ci).SetAtomicNum(h_num)
            _try_add(rw)
            if len(out) >= max_out:
                return list(out)[:max_out]

    # Op 4: Double-bond migration along adjacent single bond
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE or b.GetIsAromatic():
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        for pivot, other in ((u, v), (v, u)):
            for nb_a in mol.GetAtomWithIdx(pivot).GetNeighbors():
                w = nb_a.GetIdx()
                if w == other:
                    continue
                b2 = mol.GetBondBetweenAtoms(pivot, w)
                if b2 is None or b2.GetBondType() != Chem.BondType.SINGLE or b2.GetIsAromatic():
                    continue
                if nb_a.GetTotalNumHs() < 1:
                    continue
                rw = Chem.RWMol(mol)
                rw.GetBondBetweenAtoms(u, v).SetBondType(Chem.BondType.SINGLE)
                rw.GetBondBetweenAtoms(pivot, w).SetBondType(Chem.BondType.DOUBLE)
                _try_add(rw)
                if len(out) >= max_out:
                    return list(out)[:max_out]

    # Op 5: Move 2-atom methoxy/ethyl-like branch (-O-CH3, -C-C)
    for b in mol.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if mol.GetAtomWithIdx(u).IsInRing() == mol.GetAtomWithIdx(v).IsInRing():
            continue
        ring_a, branch_a = (u, v) if mol.GetAtomWithIdx(u).IsInRing() else (v, u)
        for hi in h_hosts[:12]:
            if hi == ring_a or hi == branch_a:
                continue
            if not mol.GetAtomWithIdx(hi).IsInRing():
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

    return list(out)[:max_out]


def load_model(ckpt_path: str, dev: torch.device) -> SpecCrossRankerV1:
    net = SpecCrossRankerV1().to(dev)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k.replace("_orig_mod.", ""): v for k, v in ck.get("state_dict", ck).items()}
    net.load_state_dict(sd, strict=True)
    net.eval()
    return net


@torch.inference_mode()
def encode_query_spectra(net: SpecCrossRankerV1, rows: list, dev: torch.device):
    from casmi.specgraphnet_v3 import MAX_PEAKS, META_DIM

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
            np.asarray(r.ms2_mzs),
            np.asarray(r.ms2_normalized_intensities),
            pmz,
            nm,
            add,
            ce_ev=20.0,
            polarity=pol,
        )
        if f is None:
            continue
        mz[0, k] = f["peaks_mz"]
        it[0, k] = f["peaks_it_u16"].astype(np.int32)
        mt[0, k] = f["meta"]
        ad[0, k] = f["adduct_id"]
        pl[0, k] = f["peak_len"]
        sv[0, k] = True
        k += 1
    if k == 0:
        return None
    mz_t = torch.from_numpy(mz).to(dev)
    it_t = torch.from_numpy(it).to(dev)
    mt_t = torch.from_numpy(mt).to(dev)
    ad_t = torch.from_numpy(ad).to(dev)
    pl_t = torch.from_numpy(pl).to(dev)
    sv_t = torch.from_numpy(sv).to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tpk = expand_peaks_v3_torch(mz_t, it_t, mt_t, pl_t)
        return net.encode_spectra(tpk, mt_t, ad_t, pl_t, sv_t)


@torch.inference_mode()
def score_smiles_batch(
    net: SpecCrossRankerV1,
    so: dict,
    smis: list[str],
    feat_cache: dict,
    dev: torch.device,
    bs: int = 256,
) -> np.ndarray:
    scores = np.full(len(smis), -1e9, dtype=np.float32)
    valid_idx = []
    feats = []
    for i, s in enumerate(smis):
        if s not in feat_cache:
            mf = featurize_molecule_v3(s, canonicalize_tautomer=False)
            gf = featurize_graph_v1(s, canonicalize_tautomer=False)
            feat_cache[s] = None if (mf is None or gf is None) else (
                mf["fp_r2_u8"], mf["fp_r3_pack"], mf["fp_ap_pack"], mf["maccs_desc_fp16"],
                gf["atom_u8"], np.uint8(gf["n_atoms"]), gf["pair_triu_u8"],
            )
        if feat_cache[s] is not None:
            valid_idx.append(i)
            feats.append(feat_cache[s])
    if not valid_idx:
        return scores
    q_s = so["q_slots"][0]
    q_z = so["z_spec"][0]
    for st in range(0, len(valid_idx), bs):
        ch = feats[st : st + bs]
        r2 = torch.from_numpy(np.stack([x[0] for x in ch])).to(dev)
        r3 = torch.from_numpy(np.stack([x[1] for x in ch])).to(dev)
        ap = torch.from_numpy(np.stack([x[2] for x in ch])).to(dev)
        mc = torch.from_numpy(np.stack([x[3] for x in ch])).to(dev)
        at = torch.from_numpy(np.stack([x[4] for x in ch])).to(dev)
        na = torch.from_numpy(np.asarray([x[5] for x in ch], dtype=np.uint8)).to(dev)
        pt = torch.from_numpy(np.stack([x[6] for x in ch])).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mf = expand_mol_feat_v3_torch(r2, r3, ap, mc)[0]
            af = expand_atom_feat_v1_torch(at, na.to(torch.int32))
            mo = net.encode_molecules(mf, af, na.to(torch.int32), pt)
            sc = net.pair_head.score_query_candidates(q_s, mo["c_slots"], q_z, mo["z_mol"], chunk_size=256).float().cpu().numpy()
        for j, vi in enumerate(valid_idx[st : st + bs]):
            scores[vi] = sc[j]
    return scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-dir", default="artifacts/offline_pipeline_val")
    ap.add_argument("--v3-ckpt", required=True)
    ap.add_argument("--v4-ckpt", required=True)
    ap.add_argument("--n-gens", type=int, default=3)
    ap.add_argument("--beam", type=int, default=16)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda")
    val_dir = Path(args.val_dir)
    gt = pd.read_parquet(val_dir / "ground_truth.parquet")
    test_df = pd.read_parquet(val_dir / "test.parquet")
    sub = pd.read_csv(val_dir / "stage_cache_0512/submission.csv")
    sub_map = {str(r.molecule_id): [s.strip() for s in str(r.smiles).split(";") if s.strip()] for r in sub.itertuples(index=False)}

    spec_by_cid = {}
    for r in test_df.itertuples(index=False):
        spec_by_cid.setdefault(str(r.molecule_id), []).append(r)

    # Identify exact 91 Pure-C3 mols (class_label == 'C3' AND missing from 0.512 Top-25)
    pure_c3 = []
    for r in gt.itertuples(index=False):
        cid = str(r.molecule_id)
        cls = str(r.class_label)
        gt_ik = _ik14(str(r.smiles))
        if cls != "C3" or not gt_ik:
            continue
        cands = sub_map.get(cid, [])
        if any(_ik14(c) == gt_ik for c in cands):
            continue
        pure_c3.append((cid, str(r.smiles), gt_ik, _formula(str(r.smiles)), cands))
    print(f"[pure-c3] Loaded {len(pure_c3)} Pure-C3 molecules (0.512 baseline = 0/{len(pure_c3)} = 0.00000)", flush=True)

    m_v3 = load_model(args.v3_ckpt, dev)
    m_v4 = load_model(args.v4_ckpt, dev)
    feat_cache: dict = {}

    def eval_mode(mode_name: str):
        pool_hits = 0
        top25_hits = 0
        top1_hits = 0
        mrr25_sum = 0.0
        for cid, gt_smi, gt_ik, gt_f, seed_cands in pure_c3:
            rows = spec_by_cid.get(cid, [])
            so3 = encode_query_spectra(m_v3, rows, dev)
            so4 = encode_query_spectra(m_v4, rows, dev)
            if so3 is None or so4 is None:
                continue

            # Start from 0.512 retrieval Top-25 (clean seeds)
            pool: dict[str, str] = {}
            for s in seed_cands[:25]:
                cs = _can(s)
                if cs:
                    pool[cs] = cs
            frontier = list(pool.keys())[: args.beam]

            def _score_list(smis: list[str]) -> np.ndarray:
                if mode_name == "v3_hard":
                    return score_smiles_batch(m_v3, so3, smis, feat_cache, dev)
                elif mode_name == "v4_posiso":
                    return score_smiles_batch(m_v4, so4, smis, feat_cache, dev)
                else:
                    s3 = score_smiles_batch(m_v3, so3, smis, feat_cache, dev)
                    s4 = score_smiles_batch(m_v4, so4, smis, feat_cache, dev)
                    # z-norm blend so both models contribute equally
                    s3n = (s3 - np.mean(s3)) / (np.std(s3) + 1e-6)
                    s4n = (s4 - np.mean(s4)) / (np.std(s4) + 1e-6)
                    return 0.5 * s3n + 0.5 * s4n

            for gen in range(args.n_gens):
                new_smis = []
                for p_s in frontier:
                    for mut in _mutate_clean_5op(p_s, max_out=32):
                        if mut not in pool:
                            pool[mut] = mut
                            new_smis.append(mut)
                all_p = list(pool.keys())
                sc_all = _score_list(all_p)
                top_idx = np.argsort(-sc_all)[: args.beam]
                frontier = [all_p[i] for i in top_idx]

            # Final ranking over entire pool
            all_p = list(pool.keys())
            sc_final = _score_list(all_p)
            ord_idx = np.argsort(-sc_final)
            ranked = [all_p[i] for i in ord_idx]
            ranked_iks = [_ik14(s) for s in ranked]

            if gt_ik in ranked_iks:
                pool_hits += 1
                rk = ranked_iks.index(gt_ik) + 1
                if rk <= 25:
                    top25_hits += 1
                    mrr25_sum += 1.0 / rk
                if rk == 1:
                    top1_hits += 1

        n_q = len(pure_c3)
        res = {
            "mode": mode_name,
            "n_pure_c3": n_q,
            "pool_hit": pool_hits,
            "pool_hit_pct": round(100.0 * pool_hits / n_q, 2),
            "top25_hit": top25_hits,
            "top25_hit_pct": round(100.0 * top25_hits / n_q, 2),
            "top1_hit": top1_hits,
            "mrr25": round(mrr25_sum / n_q, 5),
        }
        print(f"[pure-c3] {mode_name:12s} | pool={pool_hits:2d}/{n_q} ({res['pool_hit_pct']:5.2f}%) | top25={top25_hits:2d}/{n_q} ({res['top25_hit_pct']:5.2f}%) | top1={top1_hits:2d}/{n_q} | MRR@25={res['mrr25']:.5f}", flush=True)
        return res

    results = {}
    for m_name in ("v3_hard", "v4_posiso", "blend_50_50"):
        results[m_name] = eval_mode(m_name)

    # Also check 400-mol 0.512 Top-25 rescoring (zero-shot rerank of submission.csv Top-25)
    print("\n[400-mol] Checking zero-shot Top-25 reranking on all 400 val mols (C1/C2/C3)...", flush=True)
    rerank_stats = {k: {"C1": [], "C2": [], "C3": []} for k in ("orig_0512", "v3_hard", "v4_posiso", "blend_50_50")}
    for r in gt.itertuples(index=False):
        cid = str(r.molecule_id)
        cls = str(r.class_label)
        gt_ik = _ik14(str(r.smiles))
        cands = sub_map.get(cid, [])[:25]
        c_iks = [_ik14(c) for c in cands]
        # orig
        rk0 = (c_iks.index(gt_ik) + 1) if gt_ik in c_iks else 0
        rerank_stats["orig_0512"][cls].append(1.0 / rk0 if rk0 > 0 else 0.0)
        if rk0 == 0:
            for k in ("v3_hard", "v4_posiso", "blend_50_50"):
                rerank_stats[k][cls].append(0.0)
            continue
        rows = spec_by_cid.get(cid, [])
        so3 = encode_query_spectra(m_v3, rows, dev)
        so4 = encode_query_spectra(m_v4, rows, dev)
        s3 = score_smiles_batch(m_v3, so3, cands, feat_cache, dev)
        s4 = score_smiles_batch(m_v4, so4, cands, feat_cache, dev)
        sb = 0.5 * ((s3 - s3.mean()) / (s3.std() + 1e-6)) + 0.5 * ((s4 - s4.mean()) / (s4.std() + 1e-6))
        for k, sc in (("v3_hard", s3), ("v4_posiso", s4), ("blend_50_50", sb)):
            ord_i = np.argsort(-sc)
            r_iks = [c_iks[i] for i in ord_i]
            rk = (r_iks.index(gt_ik) + 1) if gt_ik in r_iks else 0
            rerank_stats[k][cls].append(1.0 / rk if rk > 0 else 0.0)

    rr_summary = {}
    for k in ("orig_0512", "v3_hard", "v4_posiso", "blend_50_50"):
        c1 = float(np.mean(rerank_stats[k]["C1"]))
        c2 = float(np.mean(rerank_stats[k]["C2"]))
        c3 = float(np.mean(rerank_stats[k]["C3"]))
        ov = float(np.mean(rerank_stats[k]["C1"] + rerank_stats[k]["C2"] + rerank_stats[k]["C3"]))
        rr_summary[k] = {"overall": round(ov, 5), "c1": round(c1, 5), "c2": round(c2, 5), "c3": round(c3, 5)}
        print(f"[400-mol] {k:12s} | Overall={ov:.5f} | C1={c1:.5f} | C2={c2:.5f} | C3={c3:.5f}", flush=True)

    out_obj = {"pure_c3": results, "rerank_400": rr_summary, "sec": round(time.time() - t0, 1)}
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(out_obj, indent=2))
    print(f"[done] Completed in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
