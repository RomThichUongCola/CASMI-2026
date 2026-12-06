"""Phase H2 Overlay: Union >25 + SpecCrossRanker-(v4-PosIso + v5-PosIso-25k)
+ Zero-Leak Scale-Invariant 5-Fold Pairwise-LR Meta-Ranker (gate mlib < 0.65)
+ Safe 8-Operator Pure-C3 De Novo Tail Injection.

Works identically on:
  - Kaggle T4 GPU competition rerun (/kaggle/working/ + /kaggle/input/...)
  - Local / Vast.ai 400-mol offline validation (stage_cache_0512/)
"""

from __future__ import annotations

import json
import os
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, QED, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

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


def _mol_info(s: str):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return "", "", "", None
    try:
        ik = Chem.MolToInchiKey(m)[:14]
        fm = rdMolDescriptors.CalcMolFormula(m)
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        return ik, fm, sc, fp
    except Exception:
        return "", "", "", None


def _can(s: str) -> str | None:
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    try:
        Chem.SanitizeMol(m)
        return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
    except Exception:
        return None


def _ik14(s: str) -> str:
    m = Chem.MolFromSmiles(s)
    if m is None:
        return ""
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return ""


def _mutate_8op(smi: str, max_out: int = 24) -> list[str]:
    """Fast 8-operator exact-formula isomer generator for Pure-C3 de novo rescue."""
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
    for li in leaves[:10]:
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
    for oi in dbl_o[:5]:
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

    # Op 3: Heteroatom swap
    het_atoms = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() in (7, 8)]
    c_atoms = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6]
    for hi in het_atoms[:6]:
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

    # Op 5: Ester / Amide inversion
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
                    _try_add(rw)
                except Exception:
                    pass

    # Op 6: 2-opt single-bond rewiring
    single_bonds = [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        for b in mol.GetBonds()
        if b.GetBondType() == Chem.BondType.SINGLE and not b.GetIsAromatic()
    ]
    n_sb = min(len(single_bonds), 10)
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

    return list(out)[:max_out]


def _load_model(ckpt_path: str, dev: torch.device) -> SpecCrossRankerV1:
    net = SpecCrossRankerV1().to(dev)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k.replace("_orig_mod.", ""): v for k, v in ck.get("state_dict", ck).items()}
    net.load_state_dict(sd, strict=True)
    net.eval()
    return net


@torch.inference_mode()
def _encode_query_spectra(net: SpecCrossRankerV1, rows: list, dev: torch.device, amp_dtype):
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
    with torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
        tpk = expand_peaks_v3_torch(
            torch.from_numpy(mz).to(dev), torch.from_numpy(it).to(dev),
            torch.from_numpy(mt).to(dev), torch.from_numpy(pl).to(dev),
        )
        return net.encode_spectra(
            tpk, torch.from_numpy(mt).to(dev), torch.from_numpy(ad).to(dev),
            torch.from_numpy(pl).to(dev), torch.from_numpy(sv).to(dev),
        )


def run_phase_h2_overlay(
    work_dir: Path,
    test_parquet: Path,
    v4_ckpt: Path,
    v5_ckpt: Path,
    weights_json: Path,
    out_csv: Path | None = None,
    enable_pure_c3_tail: bool = True,
    c3_gens: int = 3,
    c3_beam: int = 16,
    c3_max_mut: int = 24,
    c3_tail_start: int = 18,
) -> Path:
    """Run full Phase H2 overlay on work_dir (containing submission*.csv, vt_lists.json, frozen_candidate_evidence.parquet)."""
    t0 = time.time()
    work_dir = Path(work_dir)
    base_sub_p = work_dir / "submission.csv"
    if not base_sub_p.exists():
        raise FileNotFoundError(f"Base submission.csv not found at {base_sub_p}")
    out_csv = Path(out_csv) if out_csv is not None else base_sub_p

    base_sub = pd.read_csv(base_sub_p)
    mol_ids = base_sub["molecule_id"].astype(str).tolist()
    base_map = {str(r.molecule_id): [s.strip() for s in str(r.smiles).split(";") if s.strip()] for r in base_sub.itertuples(index=False)}

    w_cfg = json.loads(Path(weights_json).read_text())
    feat_names: list[str] = w_cfg["features"]
    gate_mlib: float = float(w_cfg.get("gate_mlib", 0.65))
    w_pair_blend: float = float(w_cfg.get("w_pair_blend", 1.0))
    w_lr_blend: float = float(w_cfg.get("w_lr_blend", 0.0))
    fold_models: list[dict] = w_cfg["fold_models"]

    # 1. Load stage CSVs, evidence parquet, and VT lists
    csv_files = sorted(work_dir.glob("submission*.csv"))
    stage_names = [p.stem for p in csv_files]
    stage_ranks: dict[str, dict[str, dict[str, int]]] = {mid: {} for mid in mol_ids}
    for p, st_name in zip(csv_files, stage_names):
        df_s = pd.read_csv(p)
        for r in df_s.itertuples(index=False):
            mid = str(r.molecule_id)
            if mid not in stage_ranks:
                continue
            for rk, s in enumerate(str(r.smiles).split(";"), 1):
                s = s.strip()
                if s:
                    stage_ranks[mid].setdefault(s, {})[st_name] = rk

    ev_by_smi, ev_by_key, mol_lib_max = {}, {}, {}
    ev_p = work_dir / "frozen_candidate_evidence.parquet"
    if ev_p.exists():
        ev_df = pd.read_parquet(ev_p)
        for r in ev_df.itertuples(index=False):
            mid = str(r.molecule_id)
            lm = float(r.library_max) if pd.notna(r.library_max) else 0.0
            mol_lib_max[mid] = max(mol_lib_max.get(mid, 0.0), lm)
            rec = {
                "ev_proxy_gl": float(r.proxy_gl) if pd.notna(r.proxy_gl) else np.nan,
                "ev_ice": float(r.ice) if pd.notna(r.ice) else np.nan,
                "ev_gl": float(r.gl) if pd.notna(r.gl) else np.nan,
                "ev_main_rk": float(r.main_rank) if pd.notna(r.main_rank) else 999.0,
                "ev_prefus_rk": float(r.prefusion_rank) if pd.notna(r.prefusion_rank) else 999.0,
                "ev_eng2_rk": float(r.engine2_rank) if pd.notna(r.engine2_rank) else 999.0,
                "ev_pc_rk": float(r.pubchem_rank) if pd.notna(r.pubchem_rank) else 999.0,
                "ev_base_rk": float(r.baseline_rank) if pd.notna(r.baseline_rank) else 999.0,
            }
            ev_by_smi[(mid, str(r.smiles).strip())] = rec
            mk = str(r.metric_key)[:14] if pd.notna(r.metric_key) else ""
            if mk:
                ev_by_key[(mid, mk)] = rec

    vt_by_smi = {}
    vt_p = work_dir / "vt_lists.json"
    if vt_p.exists():
        vt = json.loads(vt_p.read_text())
        for mid, obj in vt.items():
            if mid not in stage_ranks:
                continue
            smis = obj.get("smiles", [])
            for i, s in enumerate(smis):
                s = str(s).strip()
                if not s:
                    continue
                stage_ranks[mid].setdefault(s, {})
                rec = {"vt_rk": float(i + 1)}
                for fld in ("fz", "prior", "pc"):
                    arr = obj.get(fld, [])
                    rec[f"vt_{fld}"] = float(arr[i]) if (isinstance(arr, list) and i < len(arr) and arr[i] is not None) else np.nan
                vt_by_smi[(mid, s)] = rec

    # Separate C1-protected vs active rerank molecules
    active_mids = [mid for mid in mol_ids if mol_lib_max.get(mid, 0.0) < gate_mlib]
    print(f"[H2] Total mols={len(mol_ids)} | C1-protected (mlib>={gate_mlib})={len(mol_ids)-len(active_mids)} | Active C2/C3={len(active_mids)}", flush=True)

    if not active_mids:
        if out_csv != base_sub_p:
            base_sub.to_csv(out_csv, index=False)
        return out_csv

    # 2. Build Union >25 table for active_mids
    rows = []
    mol_cache = {}
    for mid in active_mids:
        by_ik = {}
        for s, st_d in stage_ranks[mid].items():
            if s not in mol_cache:
                mol_cache[s] = _mol_info(s)
            ik, fm, sc, fp = mol_cache[s]
            if not ik:
                continue
            cur_rk = st_d.get("submission", 999)
            if ik not in by_ik:
                by_ik[ik] = (s, dict(st_d))
            else:
                prev_s, prev_d = by_ik[ik]
                merged = dict(prev_d)
                for k_st, v_rk in st_d.items():
                    if k_st not in merged or v_rk < merged[k_st]:
                        merged[k_st] = v_rk
                best_s = s if cur_rk < prev_d.get("submission", 999) else prev_s
                by_ik[ik] = (best_s, merged)

        for ik, (s, st_d) in by_ik.items():
            ev_r = ev_by_smi.get((mid, s)) or ev_by_key.get((mid, ik)) or {}
            vt_r = vt_by_smi.get((mid, s), {})
            rrf_all = sum(1.0 / (10.0 + rk) for rk in st_d.values())
            sub_rk = float(st_d.get("submission", 999))
            rows.append({
                "molecule_id": mid,
                "smiles": s,
                "inchikey14": ik,
                "sub_rk": sub_rk,
                "sub_rr": 1.0 / (sub_rk + 2.0) if sub_rk < 999 else 0.0,
                "rrf_all": rrf_all,
                "ev_proxy_gl": ev_r.get("ev_proxy_gl", np.nan),
                "ev_ice": ev_r.get("ev_ice", np.nan),
                "ev_gl": ev_r.get("ev_gl", np.nan),
                "ev_main_rr": 1.0 / (ev_r.get("ev_main_rk", 999.0) + 2.0) if ev_r.get("ev_main_rk", 999.0) < 999 else 0.0,
                "ev_prefus_rr": 1.0 / (ev_r.get("ev_prefus_rk", 999.0) + 2.0) if ev_r.get("ev_prefus_rk", 999.0) < 999 else 0.0,
                "ev_eng2_rr": 1.0 / (ev_r.get("ev_eng2_rk", 999.0) + 2.0) if ev_r.get("ev_eng2_rk", 999.0) < 999 else 0.0,
                "ev_pc_rr": 1.0 / (ev_r.get("ev_pc_rk", 999.0) + 2.0) if ev_r.get("ev_pc_rk", 999.0) < 999 else 0.0,
                "ev_base_rr": 1.0 / (ev_r.get("ev_base_rk", 999.0) + 2.0) if ev_r.get("ev_base_rk", 999.0) < 999 else 0.0,
                "vt_rr": 1.0 / (vt_r.get("vt_rk", 999.0) + 2.0) if vt_r.get("vt_rk", 999.0) < 999 else 0.0,
                "vt_fz": vt_r.get("vt_fz", np.nan),
                "vt_prior": vt_r.get("vt_prior", np.nan),
                "vt_pc": vt_r.get("vt_pc", np.nan),
            })

    df = pd.DataFrame(rows)
    print(f"[H2] Union >25 built: {len(df)} rows across {len(active_mids)} active mols ({time.time()-t0:.1f}s)", flush=True)

    # 3. Score all unique active SMILES with v4-PosIso & v5-PosIso-25k on GPU
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    test_df = pd.read_parquet(test_parquet)
    spec_by_mid = {}
    for r in test_df.itertuples(index=False):
        spec_by_mid.setdefault(str(r.molecule_id), []).append(r)

    uniq_smis = df["smiles"].unique().tolist()
    smi_to_idx = {}
    mol_feats = []
    for s in uniq_smis:
        mf = featurize_molecule_v3(s, canonicalize_tautomer=False)
        gf = featurize_graph_v1(s, canonicalize_tautomer=False)
        if mf is not None and gf is not None:
            smi_to_idx[s] = len(mol_feats)
            mol_feats.append((
                mf["fp_r2_u8"], mf["fp_r3_pack"], mf["fp_ap_pack"], mf["maccs_desc_fp16"],
                gf["atom_u8"], np.uint8(gf["n_atoms"]), gf["pair_triu_u8"],
            ))

    @torch.inference_mode()
    def _encode_mols_batch(net: SpecCrossRankerV1, f_list: list, bs: int = 256):
        n = len(f_list)
        c_slots = torch.empty((n, 16, 128), dtype=amp_dtype, device=dev)
        z_mol = torch.empty((n, 512), dtype=amp_dtype, device=dev)
        for st in range(0, n, bs):
            ch = f_list[st : st + bs]
            r2 = torch.from_numpy(np.stack([x[0] for x in ch])).to(dev)
            r3 = torch.from_numpy(np.stack([x[1] for x in ch])).to(dev)
            ap_a = torch.from_numpy(np.stack([x[2] for x in ch])).to(dev)
            mc = torch.from_numpy(np.stack([x[3] for x in ch])).to(dev)
            at = torch.from_numpy(np.stack([x[4] for x in ch])).to(dev)
            na = torch.from_numpy(np.asarray([x[5] for x in ch], dtype=np.uint8)).to(dev)
            pt = torch.from_numpy(np.stack([x[6] for x in ch])).to(dev)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                mf = expand_mol_feat_v3_torch(r2, r3, ap_a, mc)[0]
                af = expand_atom_feat_v1_torch(at, na.to(torch.int32))
                mo = net.encode_molecules(mf, af, na.to(torch.int32), pt)
                c_slots[st : st + len(ch)] = mo["c_slots"].to(amp_dtype)
                z_mol[st : st + len(ch)] = mo["z_mol"].to(amp_dtype)
        return c_slots, z_mol

    spec_cache_v4, spec_cache_v5 = {}, {}
    for tag, ck_p in (("v4", v4_ckpt), ("v5", v5_ckpt)):
        t_m = time.time()
        net = _load_model(str(ck_p), dev)
        c_all, z_all = _encode_mols_batch(net, mol_feats)
        p_arr = np.full(len(df), np.nan, dtype=np.float32)
        c_arr = np.full(len(df), np.nan, dtype=np.float32)
        for mid, grp in df.groupby("molecule_id", sort=False):
            so = _encode_query_spectra(net, spec_by_mid.get(str(mid), []), dev, amp_dtype)
            if so is None:
                continue
            if tag == "v4":
                spec_cache_v4[str(mid)] = (so["q_slots"][0].detach().clone(), so["z_spec"][0].detach().clone())
            else:
                spec_cache_v5[str(mid)] = (so["q_slots"][0].detach().clone(), so["z_spec"][0].detach().clone())
            q_s, q_z = so["q_slots"][0], so["z_spec"][0]
            row_idxs = grp.index.to_numpy()
            m_idxs = [smi_to_idx.get(s, -1) for s in grp["smiles"].tolist()]
            vpos = [p for p, mi in enumerate(m_idxs) if mi >= 0]
            if not vpos:
                continue
            mi_t = torch.tensor([m_idxs[p] for p in vpos], dtype=torch.long, device=dev)
            with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                cs, zm = c_all[mi_t], z_all[mi_t]
                ps = net.pair_head.score_query_candidates(q_s, cs, q_z, zm, chunk_size=256).detach().float().cpu().numpy()
                co = (q_z.float().unsqueeze(0) * zm.float()).sum(dim=-1).detach().cpu().numpy()
            for j, p in enumerate(vpos):
                p_arr[row_idxs[p]] = ps[j]
                c_arr[row_idxs[p]] = co[j]
        df[f"scr_{tag}_pair"] = p_arr
        df[f"scr_{tag}_cos"] = c_arr
        del net, c_all, z_all
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[H2] Scored {tag} on {len(mol_feats)} unique SMILES in {time.time()-t_m:.1f}s", flush=True)

    # 4. Compute neural-weighted Tanimoto consensus (tan_w_v4) + scale-invariant features
    tan_w_v4 = np.zeros(len(df), dtype=np.float32)
    for mid, grp in df.groupby("molecule_id", sort=False):
        idxs = grp.index.to_numpy()
        fps = [mol_cache[s][3] for s in grp["smiles"].tolist()]
        v4p = grp["scr_v4_pair"].to_numpy(dtype=np.float64)
        mu, sd = np.nanmean(v4p) if np.any(np.isfinite(v4p)) else 0.0, np.nanstd(v4p) + 1e-5 if np.any(np.isfinite(v4p)) else 1.0
        v4z = np.where(np.isfinite(v4p), (v4p - mu) / sd, -3.0)
        w4 = np.exp(np.clip(v4z - v4z.max(), -10.0, 0.0))
        w4 /= w4.sum() + 1e-9
        for i in range(len(idxs)):
            if fps[i] is None:
                continue
            sims = np.array([DataStructs.TanimotoSimilarity(fps[i], f) if f is not None else 0.0 for f in fps], dtype=np.float64)
            sims[i] = 0.0
            tan_w_v4[idxs[i]] = float(np.dot(sims, w4))
    df["tan_w_v4"] = tan_w_v4

    for col, tag in (
        ("scr_v5_pair", "v5p"), ("scr_v5_cos", "v5c"),
        ("scr_v4_pair", "v4p"), ("scr_v4_cos", "v4c"),
        ("ev_ice", "ice"), ("ev_gl", "gl"), ("ev_proxy_gl", "pgl"),
        ("vt_fz", "vt"), ("vt_pc", "vtpc"), ("vt_prior", "vtpr"),
        ("rrf_all", "rrf"), ("tan_w_v4", "tan4"),
    ):
        grp = df.groupby("molecule_id")[col]
        mu = grp.transform("mean")
        sd = grp.transform("std").fillna(1.0).clip(lower=1e-5)
        mx = grp.transform("max")
        df[f"{col}_mz"] = (df[col] - mu) / sd
        df[f"{col}_mgap"] = df[col] - mx
        rk = grp.rank(ascending=False, method="min").fillna(999.0)
        df[f"rr_{tag}"] = 1.0 / (rk + 2.0)
        ex = np.exp(np.clip(df[f"{col}_mz"].fillna(-3.0) * 1.5, -10.0, 10.0))
        df[f"prob_{tag}"] = ex / ex.groupby(df["molecule_id"]).transform("sum").clip(lower=1e-9)

    df["scr_v45_pair_mz"] = 0.5 * df["scr_v4_pair_mz"] + 0.5 * df["scr_v5_pair_mz"]
    df["scr_v45_cos_mz"] = 0.5 * df["scr_v4_cos_mz"] + 0.5 * df["scr_v5_cos_mz"]

    # 5. Score with 5-fold averaged Pairwise-LR (+ optional LR) linear ensemble
    X = df[feat_names].to_numpy(dtype=np.float64)
    sc_pair = np.zeros(len(df), dtype=np.float64)
    sc_lr = np.zeros(len(df), dtype=np.float64)
    for fm in fold_models:
        med = np.asarray(fm["med"], dtype=np.float64)
        mean = np.asarray(fm["mean"], dtype=np.float64)
        scale = np.asarray(fm["scale"], dtype=np.float64)
        Xi = np.where(np.isfinite(X), X, med)
        Xs = np.clip((Xi - mean) / np.where(scale > 1e-9, scale, 1.0), -5.0, 5.0)
        sc_pair += Xs @ np.asarray(fm["w_pair"], dtype=np.float64)
        sc_lr += Xs @ np.asarray(fm["w_lr"], dtype=np.float64) + float(fm["b_lr"])
    sc_pair /= len(fold_models)
    sc_lr /= len(fold_models)

    df["h2_pair"] = sc_pair
    df["h2_lr"] = sc_lr
    for k in ("h2_pair", "h2_lr"):
        g = df.groupby("molecule_id")[k]
        df[f"{k}_z"] = (df[k] - g.transform("mean")) / g.transform("std").fillna(1.0).clip(lower=1e-5)
    df["h2_score"] = w_pair_blend * df["h2_pair_z"] + w_lr_blend * df["h2_lr_z"]

    # Build initial Top-25 ranked lists for active mols
    final_map: dict[str, list[str]] = {mid: list(base_map[mid][:25]) for mid in mol_ids}
    active_ranked: dict[str, list[str]] = {}
    active_v5_ref: dict[str, float] = {}
    for mid, grp in df.groupby("molecule_id", sort=False):
        gs = grp.sort_values("h2_score", ascending=False, kind="mergesort")
        smis_top = gs["smiles"].tolist()[:25]
        active_ranked[str(mid)] = smis_top
        v5_vals = gs["scr_v5_pair"].to_numpy(dtype=np.float64)
        # Reference score at tail_start (only inject novel isomers that beat this!)
        ref_idx = min(len(v5_vals) - 1, max(0, c3_tail_start - 1))
        active_v5_ref[str(mid)] = float(v5_vals[ref_idx]) if np.isfinite(v5_vals[ref_idx]) else -999.0

    # 6. Safe 8-Op Pure-C3 De Novo Tail Injection (slots c3_tail_start..25 ONLY if novel isomer beats retrieved tail!)
    n_injected_mols = 0
    n_injected_cands = 0
    if enable_pure_c3_tail and len(active_mids) > 0:
        t_c3 = time.time()
        m5 = _load_model(str(v5_ckpt), dev)
        feat_cache_c3: dict = {}

        @torch.inference_mode()
        def _score_v5_list(q_s, q_z, smis: list[str], bs: int = 256) -> np.ndarray:
            sc_out = np.full(len(smis), -1e9, dtype=np.float32)
            v_idx, fl = [], []
            for i, s in enumerate(smis):
                if s not in feat_cache_c3:
                    mf = featurize_molecule_v3(s, canonicalize_tautomer=False)
                    gf = featurize_graph_v1(s, canonicalize_tautomer=False)
                    feat_cache_c3[s] = None if (mf is None or gf is None) else (
                        mf["fp_r2_u8"], mf["fp_r3_pack"], mf["fp_ap_pack"], mf["maccs_desc_fp16"],
                        gf["atom_u8"], np.uint8(gf["n_atoms"]), gf["pair_triu_u8"],
                    )
                if feat_cache_c3[s] is not None:
                    v_idx.append(i)
                    fl.append(feat_cache_c3[s])
            if not v_idx:
                return sc_out
            for st in range(0, len(v_idx), bs):
                ch = fl[st : st + bs]
                r2 = torch.from_numpy(np.stack([x[0] for x in ch])).to(dev)
                r3 = torch.from_numpy(np.stack([x[1] for x in ch])).to(dev)
                ap_a = torch.from_numpy(np.stack([x[2] for x in ch])).to(dev)
                mc = torch.from_numpy(np.stack([x[3] for x in ch])).to(dev)
                at = torch.from_numpy(np.stack([x[4] for x in ch])).to(dev)
                na = torch.from_numpy(np.asarray([x[5] for x in ch], dtype=np.uint8)).to(dev)
                pt = torch.from_numpy(np.stack([x[6] for x in ch])).to(dev)
                with torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                    mf = expand_mol_feat_v3_torch(r2, r3, ap_a, mc)[0]
                    af = expand_atom_feat_v1_torch(at, na.to(torch.int32))
                    mo = m5.encode_molecules(mf, af, na.to(torch.int32), pt)
                    ps = m5.pair_head.score_query_candidates(q_s, mo["c_slots"], q_z, mo["z_mol"], chunk_size=256).float().cpu().numpy()
                for j, vi in enumerate(v_idx[st : st + bs]):
                    sc_out[vi] = ps[j]
            return sc_out

        for mid in active_mids:
            if mid not in spec_cache_v5 or mid not in active_ranked:
                continue
            q_s, q_z = spec_cache_v5[mid]
            top_ret = active_ranked[mid]
            ret_iks = {_ik14(s) for s in top_ret}
            pool = {}
            for s in top_ret[:c3_beam]:
                cs = _can(s)
                if cs:
                    pool[cs] = cs
            frontier = list(pool.keys())[:c3_beam]
            for _ in range(c3_gens):
                for p_s in frontier:
                    for mut in _mutate_8op(p_s, max_out=c3_max_mut):
                        if mut not in pool:
                            pool[mut] = mut
                all_p = list(pool.keys())
                sc_p = _score_v5_list(q_s, q_z, all_p)
                frontier = [all_p[i] for i in np.argsort(-sc_p)[:c3_beam]]

            # Collect novel evolved candidates (not already in top_ret) whose v5 score beats retrieved tail!
            all_p = list(pool.keys())
            sc_p = _score_v5_list(q_s, q_z, all_p)
            ord_i = np.argsort(-sc_p)
            ref_thr = active_v5_ref.get(mid, -999.0)
            novel_picks = []
            seen_new_iks = set(ret_iks)
            for idx in ord_i:
                if sc_p[idx] <= ref_thr:
                    break
                s_cand = all_p[idx]
                ik_c = _ik14(s_cand)
                if not ik_c or ik_c in seen_new_iks:
                    continue
                seen_new_iks.add(ik_c)
                novel_picks.append(s_cand)
                if len(novel_picks) >= (25 - c3_tail_start):
                    break

            if novel_picks:
                keep_n = 25 - len(novel_picks)
                merged = top_ret[:keep_n] + novel_picks
                active_ranked[mid] = merged[:25]
                n_injected_mols += 1
                n_injected_cands += len(novel_picks)

        del m5
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[H2] Pure-C3 8-op tail injection done in {time.time()-t_c3:.1f}s | mols={n_injected_mols}/{len(active_mids)}, novel_cands={n_injected_cands}", flush=True)

    # 7. Write final submission.csv with strict 25-candidate validation
    out_rows = []
    for mid in mol_ids:
        cands = active_ranked.get(mid, final_map[mid])
        # Pad from base_map if < 25
        seen = set(cands)
        for s in base_map[mid]:
            if len(cands) >= 25:
                break
            if s not in seen:
                cands.append(s)
                seen.add(s)
        cands = cands[:25]
        out_rows.append({"molecule_id": mid, "smiles": ";".join(cands)})

    out_df = pd.DataFrame(out_rows)
    assert len(out_df) == len(base_sub), f"Row count mismatch: {len(out_df)} vs {len(base_sub)}"
    out_df.to_csv(out_csv, index=False)
    print(f"[H2] Wrote {out_csv} ({len(out_df)} rows) cleanly in {time.time()-t0:.1f}s!", flush=True)
    return out_csv
