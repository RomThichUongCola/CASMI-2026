"""Build compact SpecGraphNet-v1 training + Fold-0 validation cache on free Kaggle CPU."""

from __future__ import annotations

import glob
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

# Install RDKit wheel if not already present
try:
    import rdkit  # noqa: F401
except ImportError:
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    wheels = sorted(glob.glob(f"/kaggle/input/**/rdkit*{py_tag}*.whl", recursive=True))
    if not wheels:
        wheels = sorted(glob.glob("/kaggle/input/**/rdkit*.whl", recursive=True))
    assert wheels, f"RDKit wheel not found under /kaggle/input for {py_tag}!"
    print(f"[setup] Installing RDKit from {wheels[0]}", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", wheels[0]])

from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import Descriptors, MACCSkeys, rdMolDescriptors  # noqa: E402
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator  # noqa: E402

RDLogger.DisableLog("rdApp.*")

MAX_PEAKS = 128
MAX_SPECTRA = 4
MAX_SPEC_PER_MOL = 12
FP_DIM = 4096
MACCS_DIM = 167
DESC_DIM = 20
ELEM_DIM = 11
ELEM_BIN_DIM = 6

ADDUCT_VOCAB = [
    "<unk>",
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+NH4]+",
    "[M+K]+",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+C2H4O2-H]-",
    "[M+CH3COO]-",
    "[M]+",
    "[M]-",
]
ADDUCT_ALIASES = {
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
}
ADDUCT_TO_ID = {a: i for i, a in enumerate(ADDUCT_VOCAB)}

# Exact monoisotopic adduct mass deltas (m_mod - z * m_e) / |z|
ADDUCT_DELTAS = {
    "[M+H]+": 1.007276466,
    "[M-H]-": -1.007276466,
    "[M+Na]+": 22.989220701,
    "[M+NH4]+": 18.033823154,
    "[M+K]+": 38.963158100,
    "[M+CH2O2-H]-": 44.998201246,
    "[M+Cl]-": 34.969401260,
    "[M-H2O+H]+": -17.003288233,
    "[M-2H2O+H]+": -35.013852932,
    "[M+C2H4O2-H]-": 59.013851310,
    "[M+CH3COO]-": 59.013851310,
    "[M]+": -0.000548580,
    "[M]-": 0.000548580,
}

_ELEM_LIST = ("C", "H", "O", "N", "S", "P", "F", "Cl", "Br", "I")
_ELEM_SCALES = np.array([50.0, 100.0, 20.0, 10.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0], dtype=np.float32)
_MORGAN_GEN = None


def _get_morgan_gen():
    global _MORGAN_GEN
    if _MORGAN_GEN is None:
        _MORGAN_GEN = GetMorganGenerator(radius=2, fpSize=FP_DIM)
    return _MORGAN_GEN


def adduct_to_id(adduct: str | None) -> int:
    if not adduct:
        return 0
    s = ADDUCT_ALIASES.get(str(adduct).strip(), str(adduct).strip())
    return ADDUCT_TO_ID.get(s, 0)


def parse_ce_mean(val: Any) -> float:
    if val is None:
        return -1.0
    if isinstance(val, (int, float, np.floating, np.integer)):
        v = float(val)
        return v if np.isfinite(v) and v > 0.0 else -1.0
    arr = np.asarray(val, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    return float(np.mean(arr)) if len(arr) > 0 else -1.0


def featurize_spectrum_compact(
    mzs: Any,
    intensities: Any,
    precursor_mz: float,
    neutral_mass: float,
    adduct_id: int,
    ce_ev: float | None,
    pol_sign: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    mz_arr = np.asarray(mzs, dtype=np.float32).ravel()
    it_arr = np.asarray(intensities, dtype=np.float32).ravel()
    n = min(len(mz_arr), len(it_arr))
    mz_arr, it_arr = mz_arr[:n], it_arr[:n]
    valid = np.isfinite(mz_arr) & np.isfinite(it_arr) & (mz_arr > 0.0) & (it_arr > 0.0)
    mz_arr, it_arr = mz_arr[valid], it_arr[valid]
    n_peaks = int(len(mz_arr))
    peaks_mz_it = np.zeros((MAX_PEAKS, 2), dtype=np.float16)
    peak_len = min(n_peaks, MAX_PEAKS)

    if peak_len > 0:
        if n_peaks > MAX_PEAKS:
            top_idx = np.argpartition(it_arr, -MAX_PEAKS)[-MAX_PEAKS:]
            mz_arr, it_arr = mz_arr[top_idx], it_arr[top_idx]
        order = np.argsort(mz_arr, kind="mergesort")
        mz_arr, it_arr = mz_arr[order], it_arr[order]
        max_it = float(np.max(it_arr))
        it_norm = np.clip(it_arr / max_it, 0.0, 1.0) if max_it > 0.0 else np.zeros_like(it_arr)
        peaks_mz_it[:peak_len, 0] = mz_arr.astype(np.float16)
        peaks_mz_it[:peak_len, 1] = it_norm.astype(np.float16)

    ce_known = 1.0 if (ce_ev is not None and np.isfinite(ce_ev) and float(ce_ev) > 0.0) else 0.0
    ce_val = float(np.clip(float(ce_ev), 0.0, 200.0) / 100.0) if ce_known > 0.0 else 0.0
    meta = np.array(
        [
            float(neutral_mass) / 1000.0,
            float(precursor_mz) / 1000.0,
            ce_val,
            ce_known,
            float(pol_sign),
            math.log1p(n_peaks) / 6.0,
        ],
        dtype=np.float16,
    )
    return peaks_mz_it, meta, peak_len


def _mol_worker(item: tuple[int, str]):
    idx, smi = item
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return idx, None
    count_fp = _get_morgan_gen().GetCountFingerprintAsNumPy(mol)
    fp_u8 = np.clip(count_fp, 0, 255).astype(np.uint8)

    maccs_bits = MACCSkeys.GenMACCSKeys(mol)
    maccs = np.asarray(maccs_bits, dtype=np.float32)[:MACCS_DIM]

    mol_h = Chem.AddHs(mol)
    counts = {el: 0 for el in _ELEM_LIST}
    for atom in mol_h.GetAtoms():
        sym = atom.GetSymbol()
        if sym in counts:
            counts[sym] += 1
    nC, nH, nO, nN = counts["C"], counts["H"], counts["O"], counts["N"]
    nS, nP, nF, nCl, nBr, nI = counts["S"], counts["P"], counts["F"], counts["Cl"], counts["Br"], counts["I"]
    dbe_val = nC - (nH + nF + nCl + nBr + nI) / 2.0 + nN / 2.0 + 1.0
    chiral_centers = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))

    desc20 = np.array(
        [
            Descriptors.ExactMolWt(mol) / 1000.0,
            Descriptors.MolLogP(mol) / 10.0,
            Descriptors.TPSA(mol) / 200.0,
            rdMolDescriptors.CalcFractionCSP3(mol),
            rdMolDescriptors.CalcNumRings(mol) / 10.0,
            rdMolDescriptors.CalcNumAromaticRings(mol) / 6.0,
            rdMolDescriptors.CalcNumAliphaticRings(mol) / 6.0,
            rdMolDescriptors.CalcNumHBD(mol) / 10.0,
            rdMolDescriptors.CalcNumHBA(mol) / 15.0,
            rdMolDescriptors.CalcNumRotatableBonds(mol) / 15.0,
            mol.GetNumHeavyAtoms() / 100.0,
            dbe_val / 20.0,
            nO / max(nC, 1),
            nN / max(nC, 1),
            1.0 if nN > 0 else 0.0,
            1.0 if nS > 0 else 0.0,
            1.0 if nP > 0 else 0.0,
            1.0 if nF > 0 else 0.0,
            1.0 if nCl > 0 else 0.0,
            chiral_centers / 15.0,
        ],
        dtype=np.float32,
    )
    md = np.concatenate([maccs, desc20]).astype(np.float32)
    np.nan_to_num(md, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    md_fp16 = md.astype(np.float16)

    elem_counts = np.array([counts[el] for el in _ELEM_LIST], dtype=np.float32)
    elem_t = np.empty(ELEM_DIM, dtype=np.float32)
    elem_t[:10] = elem_counts / _ELEM_SCALES
    elem_t[10] = dbe_val / 20.0
    elem_b = np.array(
        [
            1.0 if nN > 0 else 0.0,
            1.0 if nS > 0 else 0.0,
            1.0 if nP > 0 else 0.0,
            1.0 if nF > 0 else 0.0,
            1.0 if nCl > 0 else 0.0,
            1.0 if nBr > 0 else 0.0,
        ],
        dtype=np.float32,
    )
    return idx, (fp_u8, md_fp16, elem_t, elem_b)


def featurize_mols_parallel(smiles_list: list[str], workers: int):
    n = len(smiles_list)
    fp_u8 = np.zeros((n, FP_DIM), dtype=np.uint8)
    md_fp16 = np.zeros((n, MACCS_DIM + DESC_DIM), dtype=np.float16)
    elem_t = np.zeros((n, ELEM_DIM), dtype=np.float32)
    elem_b = np.zeros((n, ELEM_BIN_DIM), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, res in ex.map(_mol_worker, enumerate(smiles_list), chunksize=512):
            if res is None:
                continue
            valid[idx] = True
            fp_u8[idx], md_fp16[idx], elem_t[idx], elem_b[idx] = res
    return fp_u8, md_fp16, elem_t, elem_b, valid


def find_input(name: str) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    assert hits, f"Missing input file {name} under /kaggle/input"
    return Path(hits[0])


def main() -> None:
    t0 = time.time()
    out_dir = Path("/kaggle/working")
    workers = min(4, os.cpu_count() or 2)

    train_path = find_input("train.parquet")
    superpool_path = find_input("np_superpool_v1.parquet")
    excl_path = find_input("np_benchmark_exclude_keys.parquet")
    c2_mols_path = find_input("np_class2_strict_mols.parquet")
    c2_spec_path = find_input("np_class2_strict_spectra.parquet")
    c3_spec_path = find_input("np_class3_strict_spectra.parquet")

    # 1. Strict leakage exclusion
    excl_df = pd.read_parquet(excl_path)
    excl_mask = (excl_df["in_c2"] & (excl_df["fold_identity"] == 0)) | excl_df["in_c3"] | excl_df["in_c3_proxy"]
    exclude_keys = set(excl_df.loc[excl_mask, "scorer_key"].astype(str)) | set(excl_df.loc[excl_mask, "inchikey14"].astype(str))
    c2_sp = pd.read_parquet(c2_spec_path)
    exclude_keys |= set(c2_sp.loc[c2_sp["fold_identity"] == 0, "inchikey14"].astype(str))
    c3_sp = pd.read_parquet(c3_spec_path, columns=["inchikey14"])
    exclude_keys |= set(c3_sp["inchikey14"].astype(str))
    del excl_df, c3_sp
    print(f"[prep] Excluded keys: {len(exclude_keys)}", flush=True)

    sp_df = pd.read_parquet(superpool_path, columns=["scorer_key", "is_np_core"])
    np_core_keys = set(sp_df.loc[sp_df["is_np_core"].astype(bool), "scorer_key"].astype(str))
    del sp_df

    # 2. Pass 1: Scalar scan over train.parquet
    pf = pq.ParquetFile(train_path)
    scalar_cols = [
        "ingest_lib",
        "normalized_smiles",
        "inchikey14",
        "ionization_mode",
        "adduct",
        "precursor_mz",
        "precursor_error_ppm",
        "num_peaks",
        "collision_energy_ev",
    ]
    valid_adducts = (set(ADDUCT_TO_ID.keys()) - {"<unk>"}) | set(ADDUCT_ALIASES.keys())

    # Store per-mol candidate rows: key -> list of (rg_idx, local_row, prec, nm, add_id, ce, pol_sign)
    mol_spectra: dict[str, list[tuple[int, int, float, float, int, float, int]]] = {}
    mol_smiles: dict[str, str] = {}
    mol_non_e180: set[str] = set()

    for rg_idx in range(pf.num_row_groups):
        df = pf.read_row_group(rg_idx, columns=scalar_cols).to_pandas()
        ok = df["precursor_mz"].between(100.0, 1200.0)
        ok &= df["precursor_error_ppm"].abs() <= 20.0
        ok &= df["num_peaks"] >= 3
        ok &= df["adduct"].isin(valid_adducts)
        ok &= df["inchikey14"].notna() & df["normalized_smiles"].notna()
        df = df.loc[ok]
        if df.empty:
            continue

        row_indices = df.index.to_numpy()
        keys = df["inchikey14"].astype(str).tolist()
        libs = df["ingest_lib"].astype(str).tolist()
        smiles = df["normalized_smiles"].astype(str).tolist()
        adducts = df["adduct"].astype(str).tolist()
        precs = df["precursor_mz"].to_numpy(dtype=np.float64)
        ces = df["collision_energy_ev"].tolist()
        pols = df["ionization_mode"].astype(str).tolist()

        for i, key in enumerate(keys):
            if key in exclude_keys:
                continue
            add_canon = ADDUCT_ALIASES.get(adducts[i], adducts[i])
            delta = ADDUCT_DELTAS.get(add_canon)
            if delta is None:
                continue
            nm = float(precs[i]) - delta
            if not np.isfinite(nm) or nm <= 0.0:
                continue
            add_id = ADDUCT_TO_ID[add_canon]
            if key not in mol_smiles:
                mol_smiles[key] = smiles[i]
                mol_spectra[key] = []
            if libs[i] != "enveda-180":
                mol_non_e180.add(key)
            pol_sign = -1 if pols[i].strip().lower().startswith("n") or adducts[i].endswith("-") else 1
            ce_val = parse_ce_mean(ces[i])
            mol_spectra[key].append((rg_idx, int(row_indices[i]), float(precs[i]), nm, add_id, ce_val, pol_sign))

    train_keys = sorted(mol_smiles.keys())
    assert len(set(train_keys) & exclude_keys) == 0, "Leakage detected!"
    print(f"[prep] Pass 1 done in {time.time()-t0:.1f}s: {len(train_keys)} unique mols", flush=True)

    # 3. Featurize unique molecules
    smiles_list = [mol_smiles[k] for k in train_keys]
    fp_u8, md_fp16, elem_t, elem_b, valid_mol = featurize_mols_parallel(smiles_list, workers=workers)
    valid_idx = np.flatnonzero(valid_mol)
    kept_keys = [train_keys[i] for i in valid_idx]
    n_mol = len(kept_keys)

    np.save(out_dir / "fp_count_u8.npy", fp_u8[valid_idx])
    np.save(out_dir / "maccs_desc_fp16.npy", md_fp16[valid_idx])
    np.save(out_dir / "elem_target.npy", elem_t[valid_idx])
    np.save(out_dir / "elem_bin.npy", elem_b[valid_idx])
    del fp_u8, md_fp16, elem_t, elem_b

    mono_mass = np.zeros(n_mol, dtype=np.float32)
    is_np = np.zeros(n_mol, dtype=np.uint8)
    mol_spec_start = np.zeros(n_mol, dtype=np.int32)
    mol_spec_count = np.zeros(n_mol, dtype=np.int32)

    # Stratified cap to MAX_SPEC_PER_MOL=12 spectra/mol and assign contiguous output slots
    rg_requests: dict[int, list[tuple[int, int, float, float, int, float, int]]] = {}
    cur_slot = 0
    for mid, key in enumerate(kept_keys):
        specs = mol_spectra[key]
        mono_mass[mid] = float(np.mean([s[3] for s in specs]))
        is_np[mid] = 1 if (key in np_core_keys or key in mol_non_e180) else 0
        if len(specs) > MAX_SPEC_PER_MOL:
            specs_sorted = sorted(specs, key=lambda s: (s[6], s[5]))
            pick = np.linspace(0, len(specs_sorted) - 1, MAX_SPEC_PER_MOL, dtype=int)
            specs = [specs_sorted[j] for j in pick]
        mol_spec_start[mid] = cur_slot
        mol_spec_count[mid] = len(specs)
        for s in specs:
            rg_idx, local_row, prec, nm, add_id, ce, pol_sign = s
            rg_requests.setdefault(rg_idx, []).append((local_row, cur_slot, prec, nm, add_id, ce, pol_sign))
            cur_slot += 1

    n_spec = cur_slot
    del mol_spectra, mol_smiles
    np.save(out_dir / "mono_mass.npy", mono_mass)
    np.save(out_dir / "is_np.npy", is_np)
    np.save(out_dir / "mol_spec_start.npy", mol_spec_start)
    np.save(out_dir / "mol_spec_count.npy", mol_spec_count)
    print(f"[prep] Molecules featurized: n_mol={n_mol}, selected n_spec={n_spec}", flush=True)

    # 4. Pass 2: Stream peaks per row-group directly into disk-backed .npy memmaps
    peaks_mm = np.lib.format.open_memmap(
        out_dir / "peaks_mz_it_fp16.npy", mode="w+", dtype=np.float16, shape=(n_spec, MAX_PEAKS, 2)
    )
    meta_mm = np.lib.format.open_memmap(
        out_dir / "meta_fp16.npy", mode="w+", dtype=np.float16, shape=(n_spec, 6)
    )
    adduct_arr = np.zeros(n_spec, dtype=np.uint8)
    peak_len_arr = np.zeros(n_spec, dtype=np.uint8)
    polarity_arr = np.zeros(n_spec, dtype=np.int8)

    for rg_idx in sorted(rg_requests.keys()):
        reqs = rg_requests[rg_idx]
        tb = pf.read_row_group(rg_idx, columns=["ms2_mzs", "ms2_normalized_intensities"])
        mzs_col = tb["ms2_mzs"].to_pylist()
        its_col = tb["ms2_normalized_intensities"].to_pylist()
        for local_row, slot, prec, nm, add_id, ce, pol_sign in reqs:
            p_arr, m_arr, plen = featurize_spectrum_compact(
                mzs_col[local_row], its_col[local_row], prec, nm, add_id, ce, pol_sign
            )
            peaks_mm[slot] = p_arr
            meta_mm[slot] = m_arr
            adduct_arr[slot] = np.uint8(add_id)
            peak_len_arr[slot] = np.uint8(plen)
            polarity_arr[slot] = np.int8(pol_sign)

    peaks_mm.flush()
    meta_mm.flush()
    del peaks_mm, meta_mm
    np.save(out_dir / "adduct_id.npy", adduct_arr)
    np.save(out_dir / "peak_len.npy", peak_len_arr)
    np.save(out_dir / "polarity.npy", polarity_arr)
    with open(out_dir / "meta.json", "w") as f:
        json.dump({"n_mol": n_mol, "n_spec": n_spec, "n_np": int(is_np.sum())}, f, indent=2)
    print(f"[prep] Pass 2 done in {time.time()-t0:.1f}s", flush=True)

    # 5. Build Fold-0 Class-2 NP validation benchmark
    mols_df = pd.read_parquet(c2_mols_path)
    mols_df = mols_df.loc[mols_df["fold_identity"] == 0].reset_index(drop=True)
    spec_df = c2_sp.loc[c2_sp["fold_identity"] == 0].reset_index(drop=True)
    n_q = len(mols_df)
    q_keys = mols_df["scorer_key"].astype(str).tolist()
    q_masses = mols_df["mono_mass"].to_numpy(dtype=np.float64)
    q_smiles = mols_df["smiles"].astype(str).tolist()
    q_fp_u8, _, _, _, _ = featurize_mols_parallel(q_smiles, workers=workers)

    spec_groups = spec_df.groupby("scorer_key")
    q_peaks_mz_it = np.zeros((n_q, MAX_SPECTRA, MAX_PEAKS, 2), dtype=np.float16)
    q_meta = np.zeros((n_q, MAX_SPECTRA, 6), dtype=np.float16)
    q_add = np.zeros((n_q, MAX_SPECTRA), dtype=np.uint8)
    q_plen = np.zeros((n_q, MAX_SPECTRA), dtype=np.uint8)
    q_svalid = np.zeros((n_q, MAX_SPECTRA), dtype=bool)

    rng = np.random.default_rng(42)
    for qi, key in enumerate(q_keys):
        if key not in spec_groups.groups:
            continue
        sub = spec_groups.get_group(key)
        pos_idx = sub.index[sub["ionization_mode"].astype(str).str.lower().str.startswith("p")].to_numpy()
        neg_idx = sub.index[sub["ionization_mode"].astype(str).str.lower().str.startswith("n")].to_numpy()
        chosen: list[int] = []
        if len(pos_idx) > 0 and len(neg_idx) > 0:
            chosen.append(int(rng.choice(pos_idx)))
            chosen.append(int(rng.choice(neg_idx)))
            rest = np.setdiff1d(sub.index.to_numpy(), np.array(chosen))
            if len(rest) > 0:
                chosen.extend(int(x) for x in rng.choice(rest, size=min(MAX_SPECTRA - 2, len(rest)), replace=False))
        else:
            all_idx = sub.index.to_numpy()
            chosen.extend(int(x) for x in rng.choice(all_idx, size=min(MAX_SPECTRA, len(all_idx)), replace=False))

        for si, row_i in enumerate(chosen[:MAX_SPECTRA]):
            row = spec_df.loc[row_i]
            add_id = adduct_to_id(str(row["adduct"]))
            pol_s = -1 if str(row["ionization_mode"]).strip().lower().startswith("n") or str(row["adduct"]).endswith("-") else 1
            ce_v = parse_ce_mean(row["collision_energy_ev"])
            p_arr, m_arr, plen = featurize_spectrum_compact(
                row["ms2_mzs"], row["ms2_normalized_intensities"], float(row["precursor_mz"]), float(row["mono_mass"]), add_id, ce_v, pol_s
            )
            q_peaks_mz_it[qi, si] = p_arr
            q_meta[qi, si] = m_arr
            q_add[qi, si] = np.uint8(add_id)
            q_plen[qi, si] = np.uint8(plen)
            q_svalid[qi, si] = True

    sp = pd.read_parquet(superpool_path, columns=["scorer_key", "smiles", "exact_mass", "is_multicomponent"])
    sp = sp.loc[~sp["is_multicomponent"].astype(bool)].reset_index(drop=True)
    sp_masses = sp["exact_mass"].to_numpy(dtype=np.float64)
    order = np.argsort(sp_masses)
    sp_masses = sp_masses[order]
    sp_keys = sp["scorer_key"].astype(str).to_numpy()[order]
    sp_smiles = sp["smiles"].astype(str).to_numpy()[order]

    win_sp_indices = []
    used_sp = set()
    for qm in q_masses:
        tol = qm * 10e-6
        lo = int(np.searchsorted(sp_masses, qm - tol, side="left"))
        hi = int(np.searchsorted(sp_masses, qm + tol, side="right"))
        sl = np.arange(lo, hi, dtype=np.int64)
        win_sp_indices.append(sl)
        used_sp.update(sl.tolist())

    unique_sp = sorted(used_sp)
    sp_to_local = {sp_i: loc_i for loc_i, sp_i in enumerate(unique_sp)}
    cand_smiles = [sp_smiles[i] for i in unique_sp]
    cand_keys = [sp_keys[i] for i in unique_sp]
    cand_masses = np.array([sp_masses[i] for i in unique_sp], dtype=np.float64)

    c_fp_u8, c_md_fp16, c_elem_t, c_elem_b, c_valid = featurize_mols_parallel(cand_smiles, workers=workers)
    win_flat_l = []
    win_offsets = [0]
    q_true_local = []
    for qi in range(n_q):
        loc = [sp_to_local[i] for i in win_sp_indices[qi] if c_valid[sp_to_local[i]]]
        win_flat_l.extend(loc)
        win_offsets.append(len(win_flat_l))
        t_idx = -1
        for li in loc:
            if cand_keys[li] == q_keys[qi]:
                t_idx = int(li)
                break
        q_true_local.append(t_idx)

    cov = sum(1 for t in q_true_local if t >= 0) / n_q
    np.savez(
        out_dir / "val_q.npz",
        n_q=n_q,
        q_masses=q_masses,
        q_peaks_mz_it=q_peaks_mz_it,
        q_meta=q_meta,
        q_add=q_add,
        q_plen=q_plen,
        q_svalid=q_svalid,
        q_fp_u8=q_fp_u8,
        win_flat=np.array(win_flat_l, dtype=np.int64),
        win_offsets=np.array(win_offsets, dtype=np.int64),
        q_true_local=np.array(q_true_local, dtype=np.int64),
    )
    np.save(out_dir / "val_cand_fp_u8.npy", c_fp_u8)
    np.save(out_dir / "val_cand_maccs_desc_fp16.npy", c_md_fp16)
    np.savez(out_dir / "val_cand_meta.npz", c_elem_t=c_elem_t, c_elem_b=c_elem_b, c_masses=cand_masses)

    total_bytes = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    print(f"[done] Total cache size={total_bytes/1e9:.3f} GB, coverage@10ppm={cov:.4f}, time={time.time()-t0:.1f}s", flush=True)
    assert n_mol > 200000, f"n_mol too small: {n_mol}"
    assert n_spec > 1000000, f"n_spec too small: {n_spec}"
    assert cov > 0.90, f"coverage_10ppm too low: {cov}"


if __name__ == "__main__":
    main()
