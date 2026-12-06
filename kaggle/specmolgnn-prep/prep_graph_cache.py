"""Build compact 2D molecular graph cache (aligned 1-to-1 with casmi26-specgraphnet-v3-cache-prep)."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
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
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402

RDLogger.DisableLog("rdApp.*")

MAX_ATOMS = 63
PAIR_TRIU_LEN = (MAX_ATOMS * (MAX_ATOMS - 1)) // 2  # 1953
_ELEM_VOCAB = ("C", "H", "O", "N", "S", "P", "F", "Cl", "Br", "I", "B")
_ELEM_TO_ID = {e: i for i, e in enumerate(_ELEM_VOCAB)}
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

_W_TAUT = None


def _init_worker() -> None:
    global _W_TAUT
    _W_TAUT = rdMolStandardize.TautomerEnumerator()
    _W_TAUT.SetMaxTautomers(64)
    _W_TAUT.SetMaxTransforms(64)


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


def _graph_worker(item: tuple[int, str]):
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
    n_atoms = min(n_raw, MAX_ATOMS)
    atom_u8 = np.zeros((MAX_ATOMS, 6), dtype=np.uint8)
    large_ring_atoms: set[int] = set()
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) >= 7:
            large_ring_atoms.update(ring)
    for ai in range(n_atoms):
        a = mol.GetAtomWithIdx(ai)
        atom_u8[ai, 0] = _ELEM_TO_ID.get(a.GetSymbol(), len(_ELEM_VOCAB))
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
    return idx, (atom_u8, n_atoms, pair_triu_u8, ik14)


def featurize_graphs_parallel(smiles_list: list[str], workers: int):
    n = len(smiles_list)
    atom_u8 = np.zeros((n, MAX_ATOMS, 6), dtype=np.uint8)
    n_atoms = np.zeros(n, dtype=np.uint8)
    pair_triu = np.zeros((n, PAIR_TRIU_LEN), dtype=np.uint8)
    ik14_l = [""] * n
    valid = np.zeros(n, dtype=bool)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        for idx, res in ex.map(_graph_worker, enumerate(smiles_list), chunksize=512):
            if res is None:
                continue
            valid[idx] = True
            atom_u8[idx], n_atoms[idx], pair_triu[idx], ik14_l[idx] = res
    return atom_u8, n_atoms, pair_triu, ik14_l, valid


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
    excl_path = Path("artifacts/np_benchmark/np_benchmark_exclude_keys.parquet") if args.smoke_local else find_input(inp_root, "np_benchmark_exclude_keys.parquet")
    c2_mols_path = Path("artifacts/np_benchmark/np_class2_strict_mols.parquet") if args.smoke_local else find_input(inp_root, "np_class2_strict_mols.parquet")
    c2_spec_path = Path("artifacts/np_benchmark/np_class2_strict_spectra.parquet") if args.smoke_local else find_input(inp_root, "np_class2_strict_spectra.parquet")
    c3_mols_path = Path("artifacts/np_benchmark/np_class3_strict_mols.parquet") if args.smoke_local else find_input(inp_root, "np_class3_strict_mols.parquet")
    c3_spec_path = Path("artifacts/np_benchmark/np_class3_strict_spectra.parquet") if args.smoke_local else find_input(inp_root, "np_class3_strict_spectra.parquet")
    superpool_path = Path("artifacts/specgraphnet_v1/fold0_cand_meta.parquet") if args.smoke_local else find_input(inp_root, "np_superpool_v1.parquet")
    assert all(p is not None and p.is_file() for p in (train_path, excl_path, c2_mols_path, c2_spec_path, c3_mols_path, c3_spec_path, superpool_path))

    excl_df = pd.read_parquet(excl_path)
    excl_mask = (excl_df["in_c2"] & (excl_df["fold_identity"] == 0)) | excl_df["in_c3"] | excl_df["in_c3_proxy"]
    exclude_keys = set(excl_df.loc[excl_mask, "scorer_key"].astype(str)) | set(excl_df.loc[excl_mask, "inchikey14"].astype(str))
    c2_sp = pd.read_parquet(c2_spec_path)
    exclude_keys |= set(c2_sp.loc[c2_sp["fold_identity"] == 0, "inchikey14"].astype(str))
    c3_sp = pd.read_parquet(c3_spec_path)
    exclude_keys |= set(c3_sp["inchikey14"].astype(str))

    pf = pq.ParquetFile(train_path)
    valid_adducts = (set(ADDUCT_TO_ID.keys()) - {"<unk>"}) | set(ADDUCT_ALIASES.keys())
    mol_smiles: dict[str, str] = {}
    max_rgs = 1 if args.smoke_local else pf.num_row_groups
    for rg_idx in range(max_rgs):
        df = pf.read_row_group(rg_idx, columns=["normalized_smiles", "inchikey14", "adduct", "precursor_mz", "precursor_error_ppm", "num_peaks"]).to_pandas()
        ok = df["precursor_mz"].between(100.0, 1200.0) & (df["precursor_error_ppm"].abs() <= 20.0) & (df["num_peaks"] >= 3) & df["adduct"].isin(valid_adducts) & df["inchikey14"].notna() & df["normalized_smiles"].notna()
        df = df.loc[ok]
        if args.smoke_local:
            df = df.head(150)
        for r in df.itertuples(index=False):
            key = str(r.inchikey14)
            if key in exclude_keys or key in mol_smiles:
                continue
            add_canon = ADDUCT_ALIASES.get(str(r.adduct), str(r.adduct))
            delta = ADDUCT_DELTAS.get(add_canon)
            if delta is None or float(r.precursor_mz) - delta <= 0.0:
                continue
            mol_smiles[key] = str(r.normalized_smiles)

    if not args.smoke_local:
        ext_meta_p = find_input(inp_root, "ext_meta.parquet")
        if ext_meta_p:
            mdf = pd.read_parquet(ext_meta_p)
            nist_mask = pd.Series(False, index=mdf.index)
            for col in mdf.columns:
                if "smiles" not in str(col).lower() and (mdf[col].dtype == object or str(mdf[col].dtype).startswith(("str", "string"))):
                    nist_mask = nist_mask | mdf[col].astype(str).str.contains("NIST", case=False, na=False)
            mdf = mdf.loc[~nist_mask]
            smi_col = "normalized_smiles" if "normalized_smiles" in mdf.columns else "smiles"
            ik_col = "inchikey14" if "inchikey14" in mdf.columns else None
            for _, row in mdf.iterrows():
                smi = str(row.get(smi_col, ""))
                if not smi or smi == "nan":
                    continue
                ik14 = str(row[ik_col])[:14] if ik_col and pd.notna(row[ik_col]) else ""
                if ik14 and ik14 not in exclude_keys and (100.0 <= float(row.get("precursor_mz", 0.0)) <= 1200.0):
                    mol_smiles.setdefault(ik14, smi)

        mb_p = find_input(inp_root, "spectra.parquet")
        if mb_p:
            mb_df = pd.read_parquet(mb_p, columns=["smiles", "exact_mass", "is_casmi_subset"])
            mb_df = mb_df[(~mb_df["is_casmi_subset"].astype(bool)) & mb_df["smiles"].notna() & (mb_df["exact_mass"] > 80.0)]
            for r in mb_df.itertuples(index=False):
                mol = Chem.MolFromSmiles(str(r.smiles))
                if mol is None:
                    continue
                Chem.RemoveStereochemistry(mol)
                ik14 = Chem.MolToInchiKey(mol)[:14]
                if ik14 and ik14 not in exclude_keys:
                    mol_smiles.setdefault(ik14, str(r.smiles))

    train_keys = sorted(mol_smiles.keys())
    assert len(set(train_keys) & exclude_keys) == 0
    atom_u8, n_atoms, pair_triu, canon_ik14, valid_mol = featurize_graphs_parallel([mol_smiles[k] for k in train_keys], workers=workers)
    keep_idx = [i for i in np.flatnonzero(valid_mol) if canon_ik14[i] not in exclude_keys]
    kept_keys = [train_keys[i] for i in keep_idx]
    keep_arr = np.array(keep_idx, dtype=np.int64)
    np.save(out_dir / "atom_u8.npy", atom_u8[keep_arr])
    np.save(out_dir / "n_atoms.npy", n_atoms[keep_arr])
    np.save(out_dir / "pair_triu_u8.npy", pair_triu[keep_arr])
    del atom_u8, n_atoms, pair_triu

    sp = pd.read_parquet(superpool_path, columns=["smiles", "exact_mass", "is_multicomponent"])
    sp = sp.loc[~sp["is_multicomponent"].astype(bool)].reset_index(drop=True)
    sp_order = np.argsort(sp["exact_mass"].to_numpy(dtype=np.float64))
    sp_masses = sp["exact_mass"].to_numpy(dtype=np.float64)[sp_order]
    sp_smis = sp["smiles"].astype(str).to_numpy()[sp_order]
    c2_mdf = pd.read_parquet(c2_mols_path)
    c2_mdf = c2_mdf.loc[c2_mdf["fold_identity"] == 0].reset_index(drop=True)
    c3_mdf = pd.read_parquet(c3_mols_path).reset_index(drop=True)
    if args.smoke_local:
        c2_mdf, c3_mdf = c2_mdf.head(10), c3_mdf.head(10)
    used_sp: set[int] = set()
    for qm in np.concatenate([c2_mdf["mono_mass"].to_numpy(dtype=np.float64), c3_mdf["mono_mass"].to_numpy(dtype=np.float64)]):
        tol = qm * 10e-6
        lo, hi = int(np.searchsorted(sp_masses, qm - tol, side="left")), int(np.searchsorted(sp_masses, qm + tol, side="right"))
        used_sp.update(range(lo, hi))
    c_smis = [sp_smis[i] for i in sorted(used_sp)]
    ca, cn, cp, _, _ = featurize_graphs_parallel(c_smis, workers=workers)
    np.save(out_dir / "val_cand_atom_u8.npy", ca)
    np.save(out_dir / "val_cand_n_atoms.npy", cn)
    np.save(out_dir / "val_cand_pair_triu_u8.npy", cp)

    keys_sha = hashlib.sha256("\n".join(kept_keys).encode("utf-8")).hexdigest()
    meta = {"n_mol": len(kept_keys), "n_val_cand": len(c_smis), "train_keys_sha256": keys_sha, "elapsed_sec": round(time.time() - t0, 1)}
    (out_dir / "graph_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[prep-gnn] DONE: {meta}", flush=True)


if __name__ == "__main__":
    main()
