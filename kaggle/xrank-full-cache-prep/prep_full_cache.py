"""Build 100% refit_full, stereo-free, NIST-clean unified SpecGraphNet-v3 + 2D Graphormer cache on free Kaggle CPU."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

try:
    import rdkit  # noqa: F401
except ImportError:
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    wheels = sorted(glob.glob(f"/kaggle/input/**/rdkit*{py_tag}*.whl", recursive=True)) or sorted(
        glob.glob("/kaggle/input/**/rdkit*.whl", recursive=True)
    )
    assert wheels, f"RDKit wheel not found for {py_tag}"
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", wheels[0]])

from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import Descriptors, MACCSkeys, rdMolDescriptors  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402
from rdkit.Chem.rdFingerprintGenerator import GetAtomPairGenerator, GetMorganGenerator  # noqa: E402

RDLogger.DisableLog("rdApp.*")

MAX_PEAKS = 128
MAX_SPECTRA = 6
MAX_SPEC_PER_MOL = 12
FP_R2_DIM = 4096
FP_R3_DIM = 2048
FP_AP_DIM = 2048
MACCS_DIM = 167
DESC_DIM = 19
ELEM_DIM = 11
ELEM_BIN_DIM = 6

MAX_ATOMS = 63
PAIR_TRIU_LEN = (MAX_ATOMS * (MAX_ATOMS - 1)) // 2  # 1953
_ELEM_VOCAB_GNN = ("C", "H", "O", "N", "S", "P", "F", "Cl", "Br", "I", "B")
_ELEM_TO_ID_GNN = {e: i for i, e in enumerate(_ELEM_VOCAB_GNN)}
_TRIU_I, _TRIU_J = np.triu_indices(MAX_ATOMS, k=1)

ADDUCT_VOCAB = [
    "<unk>", "[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+",
    "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O+H]+", "[M-2H2O+H]+",
    "[M+C2H4O2-H]-", "[M+CH3COO]-", "[M]+", "[M]-",
]
ADDUCT_ALIASES = {"[M+HCOO]-": "[M+CH2O2-H]-", "[M+FA-H]-": "[M+CH2O2-H]-", "[M+H-H2O]+": "[M-H2O+H]+"}
ADDUCT_TO_ID = {a: i for i, a in enumerate(ADDUCT_VOCAB)}
ADDUCT_DELTAS = {
    "[M+H]+": 1.007276466, "[M-H]-": -1.007276466, "[M+Na]+": 22.989220701,
    "[M+NH4]+": 18.033823154, "[M+K]+": 38.963158100, "[M+CH2O2-H]-": 44.998201246,
    "[M+Cl]-": 34.969401260, "[M-H2O+H]+": -17.003288233, "[M-2H2O+H]+": -35.013852932,
    "[M+C2H4O2-H]-": 59.013851310, "[M+CH3COO]-": 59.013851310,
    "[M]+": -0.000548580, "[M]-": 0.000548580,
}
_ELEM_LIST = ("C", "H", "O", "N", "S", "P", "F", "Cl", "Br", "I")
_ELEM_SCALES = np.array([50.0, 100.0, 20.0, 10.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0], dtype=np.float32)

_W_R2 = _W_R3 = _W_AP = _W_TAUT = None


def _init_mol_worker() -> None:
    global _W_R2, _W_R3, _W_AP, _W_TAUT
    _W_R2 = GetMorganGenerator(radius=2, fpSize=FP_R2_DIM)
    _W_R3 = GetMorganGenerator(radius=3, fpSize=FP_R3_DIM)
    _W_AP = GetAtomPairGenerator(fpSize=FP_AP_DIM)
    _W_TAUT = rdMolStandardize.TautomerEnumerator()
    _W_TAUT.SetMaxTautomers(64)
    _W_TAUT.SetMaxTransforms(64)


def _formula_hash_i64(formula: str) -> int:
    h = hashlib.blake2b(formula.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little", signed=True)


def _hybrid_id(hyb: Any) -> int:
    ht = Chem.HybridizationType
    if hyb == ht.SP:
        return 1
    if hyb == ht.SP2:
        return 2
    if hyb == ht.SP3:
        return 3
    if hyb in (ht.SP3D, ht.SP3D2):
        return 4
    return 0


def _bond_type_id(bond: Any) -> int:
    bt = Chem.BondType
    t = bond.GetBondType()
    if t == bt.SINGLE:
        return 1
    if t == bt.DOUBLE:
        return 2
    if t == bt.TRIPLE:
        return 3
    if t == bt.AROMATIC:
        return 4
    return 1


def _mol_and_graph_worker(item: tuple[int, str]):
    idx, smi = item
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return idx, None
    Chem.RemoveStereochemistry(mol)
    try:
        mol = _W_TAUT.Canonicalize(mol)
    except Exception:
        pass
    ik14 = Chem.MolToInchiKey(mol)[:14]
    n_raw = mol.GetNumAtoms()
    if not ik14 or n_raw == 0:
        return idx, None

    # --- V3 FP & descriptors ---
    r2_u8 = np.clip(_W_R2.GetCountFingerprintAsNumPy(mol), 0, 255).astype(np.uint8)
    r3_pk = np.packbits(_W_R3.GetFingerprintAsNumPy(mol).astype(np.uint8))
    ap_pk = np.packbits(_W_AP.GetFingerprintAsNumPy(mol).astype(np.uint8))
    maccs = np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)[:MACCS_DIM]

    counts = {el: 0 for el in _ELEM_LIST}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym in counts:
            counts[sym] += 1
        counts["H"] += atom.GetTotalNumHs()
    nC, nH, nO, nN = counts["C"], counts["H"], counts["O"], counts["N"]
    dbe = nC - (nH + counts["F"] + counts["Cl"] + counts["Br"] + counts["I"]) / 2.0 + nN / 2.0 + 1.0

    desc19 = np.array([
        Descriptors.ExactMolWt(mol) / 1000.0, Descriptors.MolLogP(mol) / 10.0, Descriptors.TPSA(mol) / 200.0,
        rdMolDescriptors.CalcFractionCSP3(mol), rdMolDescriptors.CalcNumRings(mol) / 10.0,
        rdMolDescriptors.CalcNumAromaticRings(mol) / 6.0, rdMolDescriptors.CalcNumAliphaticRings(mol) / 6.0,
        rdMolDescriptors.CalcNumHBD(mol) / 10.0, rdMolDescriptors.CalcNumHBA(mol) / 15.0,
        rdMolDescriptors.CalcNumRotatableBonds(mol) / 15.0, mol.GetNumHeavyAtoms() / 100.0, dbe / 20.0,
        nO / max(nC, 1), nN / max(nC, 1), 1.0 if nN > 0 else 0.0, 1.0 if counts["S"] > 0 else 0.0,
        1.0 if counts["P"] > 0 else 0.0, 1.0 if counts["F"] > 0 else 0.0, 1.0 if counts["Cl"] > 0 else 0.0,
    ], dtype=np.float32)
    md = np.concatenate([maccs, desc19]).astype(np.float32)
    np.nan_to_num(md, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    elem_t = np.empty(ELEM_DIM, dtype=np.float32)
    elem_t[:10] = np.array([counts[el] for el in _ELEM_LIST], dtype=np.float32) / _ELEM_SCALES
    elem_t[10] = dbe / 20.0
    elem_b = np.array([
        1.0 if nN > 0 else 0.0, 1.0 if counts["S"] > 0 else 0.0, 1.0 if counts["P"] > 0 else 0.0,
        1.0 if counts["F"] > 0 else 0.0, 1.0 if counts["Cl"] > 0 else 0.0, 1.0 if counts["Br"] > 0 else 0.0,
    ], dtype=np.float32)
    fhash = _formula_hash_i64(rdMolDescriptors.CalcMolFormula(mol))

    # --- 2D Graphormer features ---
    n_atoms = min(n_raw, MAX_ATOMS)
    atom_u8 = np.zeros((MAX_ATOMS, 6), dtype=np.uint8)
    large_ring_atoms: set[int] = set()
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) >= 7:
            large_ring_atoms.update(ring)
    for ai in range(n_atoms):
        a = mol.GetAtomWithIdx(ai)
        atom_u8[ai, 0] = _ELEM_TO_ID_GNN.get(a.GetSymbol(), len(_ELEM_VOCAB_GNN))
        atom_u8[ai, 1] = min(7, max(0, int(a.GetDegree())))
        atom_u8[ai, 2] = min(4, max(0, int(a.GetFormalCharge()) + 2))
        atom_u8[ai, 3] = min(4, max(0, int(a.GetTotalNumHs())))
        atom_u8[ai, 4] = _hybrid_id(a.GetHybridization())
        mask = 0
        if a.GetIsAromatic():
            mask |= 1
        if a.IsInRing():
            mask |= 2
        if a.IsInRingSize(3):
            mask |= 4
        if a.IsInRingSize(4):
            mask |= 8
        if a.IsInRingSize(5):
            mask |= 16
        if a.IsInRingSize(6):
            mask |= 32
        if ai in large_ring_atoms:
            mask |= 64
        atom_u8[ai, 5] = mask
    dmat = Chem.GetDistanceMatrix(mol)
    spd_mat = np.full((MAX_ATOMS, MAX_ATOMS), 15, dtype=np.uint8)
    sub_d = np.where(np.isfinite(dmat[:n_atoms, :n_atoms]) & (dmat[:n_atoms, :n_atoms] < 1000.0), dmat[:n_atoms, :n_atoms], 15.0)
    spd_mat[:n_atoms, :n_atoms] = np.clip(np.rint(sub_d), 0, 15).astype(np.uint8)
    bond_mat = np.zeros((MAX_ATOMS, MAX_ATOMS), dtype=np.uint8)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i < n_atoms and j < n_atoms:
            bt = _bond_type_id(b)
            bond_mat[i, j] = bt
            bond_mat[j, i] = bt
    pair_triu_u8 = ((bond_mat << 4) | spd_mat)[_TRIU_I, _TRIU_J].astype(np.uint8)

    return idx, (r2_u8, r3_pk, ap_pk, md.astype(np.float16), elem_t, elem_b, fhash, ik14, atom_u8, n_atoms, pair_triu_u8)


def featurize_all_parallel(smiles_list: list[str], workers: int):
    n = len(smiles_list)
    r2_u8 = np.zeros((n, FP_R2_DIM), dtype=np.uint8)
    r3_pk = np.zeros((n, FP_R3_DIM // 8), dtype=np.uint8)
    ap_pk = np.zeros((n, FP_AP_DIM // 8), dtype=np.uint8)
    md_fp16 = np.zeros((n, MACCS_DIM + DESC_DIM), dtype=np.float16)
    elem_t = np.zeros((n, ELEM_DIM), dtype=np.float32)
    elem_b = np.zeros((n, ELEM_BIN_DIM), dtype=np.float32)
    fhash = np.zeros(n, dtype=np.int64)
    atom_u8 = np.zeros((n, MAX_ATOMS, 6), dtype=np.uint8)
    n_atoms = np.zeros(n, dtype=np.uint8)
    pair_triu = np.full((n, PAIR_TRIU_LEN), 15, dtype=np.uint8)
    ik14_l = [""] * n
    valid = np.zeros(n, dtype=bool)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_mol_worker) as ex:
        for idx, res in ex.map(_mol_and_graph_worker, enumerate(smiles_list), chunksize=512):
            if res is None:
                continue
            valid[idx] = True
            (
                r2_u8[idx], r3_pk[idx], ap_pk[idx], md_fp16[idx], elem_t[idx], elem_b[idx],
                fhash[idx], ik14_l[idx], atom_u8[idx], n_atoms[idx], pair_triu[idx],
            ) = res
    return r2_u8, r3_pk, ap_pk, md_fp16, elem_t, elem_b, fhash, ik14_l, atom_u8, n_atoms, pair_triu, valid


def adduct_to_id(adduct: str | None) -> int:
    if not adduct:
        return 0
    return ADDUCT_TO_ID.get(ADDUCT_ALIASES.get(str(adduct).strip(), str(adduct).strip()), 0)


def parse_ce_mean(val: Any) -> float:
    if val is None:
        return -1.0
    if isinstance(val, (int, float, np.floating, np.integer)):
        v = float(val)
        return v if np.isfinite(v) and v > 0.0 else -1.0
    arr = np.asarray(val, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    return float(np.mean(arr)) if len(arr) > 0 else -1.0


def featurize_spectrum_v3(mzs: Any, intensities: Any, precursor_mz: float, neutral_mass: float, ce_ev: float | None, pol_sign: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    mz_arr = np.asarray(mzs, dtype=np.float32).ravel()
    it_arr = np.asarray(intensities, dtype=np.float32).ravel()
    n = min(len(mz_arr), len(it_arr))
    mz_arr, it_arr = mz_arr[:n], it_arr[:n]
    valid = np.isfinite(mz_arr) & np.isfinite(it_arr) & (mz_arr > 0.0) & (it_arr > 0.0)
    mz_arr, it_arr = mz_arr[valid], it_arr[valid]
    n_peaks = int(len(mz_arr))
    p_mz = np.zeros(MAX_PEAKS, dtype=np.float32)
    p_it = np.zeros(MAX_PEAKS, dtype=np.uint16)
    plen = min(n_peaks, MAX_PEAKS)
    if plen > 0:
        if n_peaks > MAX_PEAKS:
            top_idx = np.argpartition(it_arr, -MAX_PEAKS)[-MAX_PEAKS:]
            mz_arr, it_arr = mz_arr[top_idx], it_arr[top_idx]
        order = np.argsort(mz_arr, kind="mergesort")
        mz_arr, it_arr = mz_arr[order], it_arr[order]
        max_it = float(np.max(it_arr))
        it_norm = np.clip(it_arr / max_it, 0.0, 1.0) if max_it > 0.0 else np.zeros_like(it_arr)
        p_mz[:plen] = mz_arr
        p_it[:plen] = np.round(it_norm * 65535.0).astype(np.uint16)
    ce_known = 1.0 if (ce_ev is not None and np.isfinite(ce_ev) and float(ce_ev) > 0.0) else 0.0
    ce_val = float(np.clip(float(ce_ev), 0.0, 200.0) / 100.0) if ce_known > 0.0 else 0.0
    meta = np.array([float(neutral_mass) / 1000.0, float(precursor_mz) / 1000.0, ce_val, ce_known, float(pol_sign), math.log1p(n_peaks) / 6.0], dtype=np.float32)
    return p_mz, p_it, meta, plen


def find_input(root: Path, name: str) -> Path | None:
    hits = sorted(root.rglob(name), key=lambda p: len(str(p)))
    return hits[0] if hits else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-local", action="store_true")
    ap.add_argument("--out-dir", default="/kaggle/working")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    inp_root = Path(".") if args.smoke_local else Path("/kaggle/input")
    workers = min(4, os.cpu_count() or 2)

    train_path = Path("data/raw/train.parquet") if args.smoke_local else find_input(inp_root, "train.parquet")
    c2_mols_path = Path("artifacts/np_benchmark/np_class2_strict_mols.parquet") if args.smoke_local else find_input(inp_root, "np_class2_strict_mols.parquet")
    c2_spec_path = Path("artifacts/np_benchmark/np_class2_strict_spectra.parquet") if args.smoke_local else find_input(inp_root, "np_class2_strict_spectra.parquet")
    c3_mols_path = Path("artifacts/np_benchmark/np_class3_strict_mols.parquet") if args.smoke_local else find_input(inp_root, "np_class3_strict_mols.parquet")
    c3_spec_path = Path("artifacts/np_benchmark/np_class3_strict_spectra.parquet") if args.smoke_local else find_input(inp_root, "np_class3_strict_spectra.parquet")
    superpool_path = (
        Path("artifacts/specgraphnet_v1/fold0_cand_meta.parquet") if args.smoke_local else find_input(inp_root, "np_superpool_v1.parquet")
    )
    assert all(p is not None and p.is_file() for p in (train_path, c2_mols_path, c2_spec_path, c3_mols_path, c3_spec_path, superpool_path))

    # 1. REFIT_FULL = True: ZERO fold exclusions from train.parquet (100% Class-1 coverage, matching v1 & v80)
    # Still 100% NIST-clean (strips all NIST from GNPS ExtLib and is_casmi_subset from MassBank).
    print("[prep-full] Mode: refit_full=True (100% train.parquet + 100% NIST-clean external libraries)", flush=True)

    sp_df = pd.read_parquet(superpool_path, columns=["scorer_key", "is_np_core"])
    np_core_keys = set(sp_df.loc[sp_df["is_np_core"].astype(bool), "scorer_key"].astype(str))
    del sp_df

    # 2. Scan 100% of train.parquet
    pf = pq.ParquetFile(train_path)
    valid_adducts = (set(ADDUCT_TO_ID.keys()) - {"<unk>"}) | set(ADDUCT_ALIASES.keys())
    mol_spectra: dict[str, list[tuple[str, int, int, float, float, int, float, int]]] = {}
    mol_smiles: dict[str, str] = {}
    mol_non_e180: set[str] = set()
    max_rgs = 1 if args.smoke_local else pf.num_row_groups

    for rg_idx in range(max_rgs):
        df = pf.read_row_group(
            rg_idx,
            columns=["ingest_lib", "normalized_smiles", "inchikey14", "ionization_mode", "adduct", "precursor_mz", "precursor_error_ppm", "num_peaks", "collision_energy_ev"],
        ).to_pandas()
        ok = (
            df["precursor_mz"].between(100.0, 1200.0)
            & (df["precursor_error_ppm"].abs() <= 20.0)
            & (df["num_peaks"] >= 3)
            & df["adduct"].isin(valid_adducts)
            & df["inchikey14"].notna()
            & df["normalized_smiles"].notna()
        )
        df = df.loc[ok]
        if args.smoke_local:
            df = df.head(150)
        for row_i, r in zip(df.index.to_numpy(), df.itertuples(index=False)):
            key = str(r.inchikey14)
            add_canon = ADDUCT_ALIASES.get(str(r.adduct), str(r.adduct))
            delta = ADDUCT_DELTAS.get(add_canon)
            if delta is None:
                continue
            nm = float(r.precursor_mz) - delta
            if not np.isfinite(nm) or nm <= 0.0:
                continue
            if key not in mol_smiles:
                mol_smiles[key] = str(r.normalized_smiles)
                mol_spectra[key] = []
            if str(r.ingest_lib) != "enveda-180":
                mol_non_e180.add(key)
            pol_s = -1 if str(r.ionization_mode).strip().lower().startswith("n") or str(r.adduct).endswith("-") else 1
            mol_spectra[key].append(("train", rg_idx, int(row_i), float(r.precursor_mz), nm, ADDUCT_TO_ID[add_canon], parse_ce_mean(r.collision_energy_ev), pol_s))
    print(f"[prep-full] train.parquet scanned: {len(mol_smiles)} unique molecules ({time.time()-t0:.1f}s)", flush=True)

    # 3. External NIST-clean libraries (Kaggle only)
    ext_mb_spectra: list[tuple[str, float, float, int, int, np.ndarray, np.ndarray]] = []
    ext_gnps_meta: list[tuple[str, int, float, float, int, int]] = []
    ext_mz_arr = ext_in_arr = None
    if not args.smoke_local:
        ext_meta_p = find_input(inp_root, "ext_meta.parquet")
        ext_mz_p = find_input(inp_root, "ext_mz.npy")
        ext_in_p = find_input(inp_root, "ext_in.npy")
        if ext_meta_p and ext_mz_p and ext_in_p:
            mdf = pd.read_parquet(ext_meta_p)
            ext_mz_arr = np.load(ext_mz_p, mmap_mode="r")
            ext_in_arr = np.load(ext_in_p, mmap_mode="r")
            mass_p = ext_meta_p.with_name("ext_mass.parquet")
            if mass_p.is_file():
                ms_df = pd.read_parquet(mass_p)
                if "exact_mass" in ms_df.columns and len(ms_df) == len(mdf):
                    mdf["exact_mass"] = ms_df["exact_mass"].values
            nist_mask = pd.Series(False, index=mdf.index)
            for col in mdf.columns:
                if "smiles" not in str(col).lower() and (mdf[col].dtype == object or str(mdf[col].dtype).startswith(("str", "string"))):
                    nist_mask = nist_mask | mdf[col].astype(str).str.contains("NIST", case=False, na=False)
            print(f"[prep-full] GNPS ExtLib NIST excluded={int(nist_mask.sum())}", flush=True)
            mdf = mdf.loc[~nist_mask]
            smi_col = "normalized_smiles" if "normalized_smiles" in mdf.columns else "smiles"
            ik_col = "inchikey14" if "inchikey14" in mdf.columns else None
            added_gnps = 0
            for idx, row in mdf.iterrows():
                smi = str(row.get(smi_col, ""))
                if not smi or smi == "nan":
                    continue
                ik14 = str(row[ik_col])[:14] if ik_col and pd.notna(row[ik_col]) else ""
                pol_s = 1 if "pos" in str(row.get("ionization_mode", "pos")).lower() else -1
                prec = float(row.get("precursor_mz", 0.0))
                if not (100.0 <= prec <= 1200.0):
                    continue
                add_s = str(row.get("adduct", "[M+H]+" if pol_s > 0 else "[M-H]-"))
                add_id = adduct_to_id(add_s)
                nm = float(row["exact_mass"]) if pd.notna(row.get("exact_mass")) and float(row.get("exact_mass", 0)) > 0 else prec - ADDUCT_DELTAS.get(add_s, 1.007276 * pol_s)
                if ik14:
                    if ik14 not in mol_smiles:
                        mol_smiles[ik14] = smi
                        mol_spectra[ik14] = []
                        mol_non_e180.add(ik14)
                    if len(mol_spectra[ik14]) < MAX_SPEC_PER_MOL:
                        g_idx = len(ext_gnps_meta)
                        ext_gnps_meta.append((ik14, int(idx), prec, nm, add_id, pol_s))
                        mol_spectra[ik14].append(("gnps", 0, g_idx, prec, nm, add_id, -1.0, pol_s))
                        added_gnps += 1
            print(f"[prep-full] GNPS ExtLib added={added_gnps} spectra", flush=True)

        mb_p = find_input(inp_root, "spectra.parquet")
        if mb_p:
            mb_df = pd.read_parquet(mb_p, columns=["smiles", "exact_mass", "ion_mode", "mzs", "intensities", "is_casmi_subset"])
            mb_df = mb_df[(~mb_df["is_casmi_subset"].astype(bool)) & mb_df["smiles"].notna() & (mb_df["exact_mass"] > 80.0)]
            added_mb = 0
            for r in mb_df.itertuples(index=False):
                mol = Chem.MolFromSmiles(str(r.smiles))
                if mol is None:
                    continue
                Chem.RemoveStereochemistry(mol)
                ik14 = Chem.MolToInchiKey(mol)[:14]
                if not ik14:
                    continue
                pol_s = 1 if "pos" in str(r.ion_mode).lower() else -1
                add_s = "[M+H]+" if pol_s > 0 else "[M-H]-"
                add_id = ADDUCT_TO_ID[add_s]
                nm = float(r.exact_mass)
                prec = nm + ADDUCT_DELTAS[add_s]
                if ik14 not in mol_smiles:
                    mol_smiles[ik14] = str(r.smiles)
                    mol_spectra[ik14] = []
                    mol_non_e180.add(ik14)
                if len(mol_spectra[ik14]) < MAX_SPEC_PER_MOL:
                    mb_idx = len(ext_mb_spectra)
                    ext_mb_spectra.append((ik14, prec, nm, add_id, pol_s, np.asarray(r.mzs, dtype=np.float32), np.asarray(r.intensities, dtype=np.float32)))
                    mol_spectra[ik14].append(("mb", 0, mb_idx, prec, nm, add_id, -1.0, pol_s))
                    added_mb += 1
            print(f"[prep-full] MassBank added={added_mb} spectra", flush=True)

    train_keys = sorted(mol_smiles.keys())
    print(f"[prep-full] Featurizing {len(train_keys)} molecules (V3 FP + 2D Graph in 1 pass, workers={workers})...", flush=True)
    r2_u8, r3_pk, ap_pk, md_fp16, elem_t, elem_b, fhash, _, atom_u8, n_atoms, pair_triu, valid_mol = featurize_all_parallel(
        [mol_smiles[k] for k in train_keys], workers=workers
    )
    keep_arr = np.flatnonzero(valid_mol).astype(np.int64)
    kept_keys = [train_keys[i] for i in keep_arr]
    n_mol = len(kept_keys)
    np.save(out_dir / "fp_r2_u8.npy", r2_u8[keep_arr])
    np.save(out_dir / "fp_r3_pack.npy", r3_pk[keep_arr])
    np.save(out_dir / "fp_ap_pack.npy", ap_pk[keep_arr])
    np.save(out_dir / "maccs_desc_fp16.npy", md_fp16[keep_arr])
    np.save(out_dir / "elem_target.npy", elem_t[keep_arr])
    np.save(out_dir / "elem_bin.npy", elem_b[keep_arr])
    np.save(out_dir / "formula_hash.npy", fhash[keep_arr])
    np.save(out_dir / "atom_u8.npy", atom_u8[keep_arr])
    np.save(out_dir / "n_atoms.npy", n_atoms[keep_arr])
    np.save(out_dir / "pair_triu_u8.npy", pair_triu[keep_arr])
    del r2_u8, r3_pk, ap_pk, md_fp16, elem_t, elem_b, fhash, atom_u8, n_atoms, pair_triu

    mono_mass = np.zeros(n_mol, dtype=np.float32)
    is_np = np.zeros(n_mol, dtype=np.uint8)
    mol_spec_start = np.zeros(n_mol, dtype=np.int32)
    mol_spec_count = np.zeros(n_mol, dtype=np.int32)
    rg_reqs: dict[int, list[tuple[int, int, float, float, int, float, int]]] = {}
    gnps_reqs: list[tuple[int, int, float, float, int, int]] = []
    mb_reqs: list[tuple[int, int, float, float, int, int]] = []
    cur_slot = 0
    for mid, key in enumerate(kept_keys):
        specs = mol_spectra[key]
        mono_mass[mid] = float(np.mean([s[4] for s in specs]))
        is_np[mid] = 1 if (key in np_core_keys or key in mol_non_e180) else 0
        if len(specs) > MAX_SPEC_PER_MOL:
            specs = sorted(specs, key=lambda s: (s[7], s[6]))
            specs = [specs[j] for j in np.linspace(0, len(specs) - 1, MAX_SPEC_PER_MOL, dtype=int)]
        mol_spec_start[mid], mol_spec_count[mid] = cur_slot, len(specs)
        for src, rg, r_i, prec, nm, add_id, ce, pol_s in specs:
            if src == "train":
                rg_reqs.setdefault(rg, []).append((r_i, cur_slot, prec, nm, add_id, ce, pol_s))
            elif src == "gnps":
                gnps_reqs.append((r_i, cur_slot, prec, nm, add_id, pol_s))
            else:
                mb_reqs.append((r_i, cur_slot, prec, nm, add_id, pol_s))
            cur_slot += 1

    n_spec = cur_slot
    np.save(out_dir / "mono_mass.npy", mono_mass)
    np.save(out_dir / "is_np.npy", is_np)
    np.save(out_dir / "mol_spec_start.npy", mol_spec_start)
    np.save(out_dir / "mol_spec_count.npy", mol_spec_count)

    mz_mm = np.lib.format.open_memmap(out_dir / "peaks_mz_fp32.npy", mode="w+", dtype=np.float32, shape=(n_spec, MAX_PEAKS))
    it_mm = np.lib.format.open_memmap(out_dir / "peaks_it_u16.npy", mode="w+", dtype=np.uint16, shape=(n_spec, MAX_PEAKS))
    meta_mm = np.lib.format.open_memmap(out_dir / "meta_fp32.npy", mode="w+", dtype=np.float32, shape=(n_spec, 6))
    add_arr = np.zeros(n_spec, dtype=np.uint8)
    plen_arr = np.zeros(n_spec, dtype=np.uint8)
    pol_arr = np.zeros(n_spec, dtype=np.int8)

    for rg_idx in sorted(rg_reqs.keys()):
        tb = pf.read_row_group(rg_idx, columns=["ms2_mzs", "ms2_normalized_intensities"])
        mzs_c, its_c = tb["ms2_mzs"].to_pylist(), tb["ms2_normalized_intensities"].to_pylist()
        for r_i, slot, prec, nm, add_id, ce, pol_s in rg_reqs[rg_idx]:
            pm, pi, mt, pl = featurize_spectrum_v3(mzs_c[r_i], its_c[r_i], prec, nm, ce, pol_s)
            mz_mm[slot], it_mm[slot], meta_mm[slot] = pm, pi, mt
            add_arr[slot], plen_arr[slot], pol_arr[slot] = add_id, pl, pol_s

    for r_i, slot, prec, nm, add_id, pol_s in gnps_reqs:
        _, orig_idx, _, _, _, _ = ext_gnps_meta[r_i]
        pm, pi, mt, pl = featurize_spectrum_v3(ext_mz_arr[orig_idx], ext_in_arr[orig_idx], prec, nm, None, pol_s)
        mz_mm[slot], it_mm[slot], meta_mm[slot] = pm, pi, mt
        add_arr[slot], plen_arr[slot], pol_arr[slot] = add_id, pl, pol_s

    for r_i, slot, prec, nm, add_id, pol_s in mb_reqs:
        _, _, _, _, _, mzs, its = ext_mb_spectra[r_i]
        pm, pi, mt, pl = featurize_spectrum_v3(mzs, its, prec, nm, None, pol_s)
        mz_mm[slot], it_mm[slot], meta_mm[slot] = pm, pi, mt
        add_arr[slot], plen_arr[slot], pol_arr[slot] = add_id, pl, pol_s

    mz_mm.flush(); it_mm.flush(); meta_mm.flush()
    del mz_mm, it_mm, meta_mm
    np.save(out_dir / "adduct_id.npy", add_arr)
    np.save(out_dir / "peak_len.npy", plen_arr)
    np.save(out_dir / "polarity.npy", pol_arr)

    # 4. Small sanity validation split (same format as fold0 cache for trainer compatibility)
    sp = pd.read_parquet(superpool_path, columns=["scorer_key", "smiles", "exact_mass", "is_multicomponent"])
    sp = sp.loc[~sp["is_multicomponent"].astype(bool)].reset_index(drop=True)
    sp_order = np.argsort(sp["exact_mass"].to_numpy(dtype=np.float64))
    sp_masses = sp["exact_mass"].to_numpy(dtype=np.float64)[sp_order]
    sp_keys = sp["scorer_key"].astype(str).to_numpy()[sp_order]
    sp_smis = sp["smiles"].astype(str).to_numpy()[sp_order]

    c2_mdf = pd.read_parquet(c2_mols_path)
    c2_mdf = c2_mdf.loc[c2_mdf["fold_identity"] == 0].head(100 if not args.smoke_local else 10).reset_index(drop=True)
    c3_mdf = pd.read_parquet(c3_mols_path).head(100 if not args.smoke_local else 10).reset_index(drop=True)
    c2_sp = pd.read_parquet(c2_spec_path)
    c3_sp = pd.read_parquet(c3_spec_path)

    all_q_masses = np.concatenate([c2_mdf["mono_mass"].to_numpy(dtype=np.float64), c3_mdf["mono_mass"].to_numpy(dtype=np.float64)])
    used_sp: set[int] = set()
    q_wins: list[np.ndarray] = []
    for qm in all_q_masses:
        tol = qm * 10e-6
        lo = int(np.searchsorted(sp_masses, qm - tol, side="left"))
        hi = int(np.searchsorted(sp_masses, qm + tol, side="right"))
        sl = np.arange(lo, hi, dtype=np.int64)
        q_wins.append(sl)
        used_sp.update(sl.tolist())
    unique_sp = sorted(used_sp)
    sp_to_loc = {sp_i: loc_i for loc_i, sp_i in enumerate(unique_sp)}
    c_smis = [sp_smis[i] for i in unique_sp]
    c_keys = [sp_keys[i] for i in unique_sp]
    c_r2, c_r3, c_ap, c_md, c_et, c_eb, _, _, ca, cn, cp, c_valid = featurize_all_parallel(c_smis, workers=workers)
    np.save(out_dir / "val_cand_r2_u8.npy", c_r2)
    np.save(out_dir / "val_cand_r3_pack.npy", c_r3)
    np.save(out_dir / "val_cand_ap_pack.npy", c_ap)
    np.save(out_dir / "val_cand_md_fp16.npy", c_md)
    np.save(out_dir / "val_cand_atom_u8.npy", ca)
    np.save(out_dir / "val_cand_n_atoms.npy", cn)
    np.save(out_dir / "val_cand_pair_triu_u8.npy", cp)
    np.savez(out_dir / "val_cand_meta.npz", c_elem_t=c_et, c_elem_b=c_eb)

    def _save_val_split(mdf: pd.DataFrame, sdf: pd.DataFrame, win_offset: int, out_npz: Path) -> None:
        nq = len(mdf)
        qk = mdf["scorer_key"].astype(str).tolist()
        q_mz = np.zeros((nq, MAX_SPECTRA, MAX_PEAKS), dtype=np.float32)
        q_it = np.zeros((nq, MAX_SPECTRA, MAX_PEAKS), dtype=np.uint16)
        q_mt = np.zeros((nq, MAX_SPECTRA, 6), dtype=np.float32)
        q_ad = np.zeros((nq, MAX_SPECTRA), dtype=np.uint8)
        q_pl = np.zeros((nq, MAX_SPECTRA), dtype=np.uint8)
        q_sv = np.zeros((nq, MAX_SPECTRA), dtype=bool)
        sgrp = sdf.groupby("scorer_key")
        rng = np.random.default_rng(42)
        for qi, key in enumerate(qk):
            if key not in sgrp.groups:
                continue
            sub = sgrp.get_group(key)
            idx_all = sub.index.to_numpy()
            if len(idx_all) > MAX_SPECTRA:
                idx_all = rng.choice(idx_all, size=MAX_SPECTRA, replace=False)
            for si, ri in enumerate(idx_all[:MAX_SPECTRA]):
                r = sdf.loc[ri]
                pol_s = -1 if str(r["ionization_mode"]).strip().lower().startswith("n") or str(r["adduct"]).endswith("-") else 1
                pm, pi, mt, pl = featurize_spectrum_v3(r["ms2_mzs"], r["ms2_normalized_intensities"], float(r["precursor_mz"]), float(r["mono_mass"]), parse_ce_mean(r["collision_energy_ev"]), pol_s)
                q_mz[qi, si], q_it[qi, si], q_mt[qi, si] = pm, pi, mt
                q_ad[qi, si], q_pl[qi, si], q_sv[qi, si] = adduct_to_id(str(r["adduct"])), pl, True
        w_flat, w_off, q_true = [], [0], []
        for qi in range(nq):
            loc = [sp_to_loc[i] for i in q_wins[win_offset + qi] if c_valid[sp_to_loc[i]]]
            w_flat.extend(loc)
            w_off.append(len(w_flat))
            q_true.append(next((int(li) for li in loc if c_keys[li] == qk[qi]), -1))
        np.savez(
            out_npz, n_q=nq, q_peaks_mz=q_mz, q_peaks_it_u16=q_it, q_meta=q_mt,
            q_add=q_ad, q_plen=q_pl, q_svalid=q_sv,
            win_flat=np.asarray(w_flat, dtype=np.int32),
            win_offsets=np.asarray(w_off, dtype=np.int32),
            q_true_local=np.asarray(q_true, dtype=np.int32),
        )

    _save_val_split(c2_mdf, c2_sp, 0, out_dir / "val_c2_fold0.npz")
    _save_val_split(c3_mdf, c3_sp, len(c2_mdf), out_dir / "val_c3_strict.npz")

    keys_sha = hashlib.sha256("\n".join(kept_keys).encode("utf-8")).hexdigest()
    meta = {
        "refit_full": True,
        "nist_clean": True,
        "n_mol": n_mol,
        "n_spec": n_spec,
        "n_np": int(is_np.sum()),
        "n_val_cand": len(c_smis),
        "train_keys_sha256": keys_sha,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    (out_dir / "graph_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[prep-full] ALL DONE: {meta}", flush=True)


if __name__ == "__main__":
    main()
