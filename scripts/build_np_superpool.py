"""Build the MIT/open-license Natural-Product Super-Pool (np_superpool_v1.parquet) in ~30s on CPU (0 Colab CU).

Indexes precomputed InChIKey14 + exact_mass + formula across 5 open-license / competition sources:
  1. LOTUS (candidates_lotus.parquet, CC BY 4.0)
  2. COCONUT Nov 2026 (coconut_csv-11-2026.zip, CC0) + coconut_structures.parquet
  3. ChEBI / LMSD (bio_structures.parquet, CC BY 4.0)
  4. Non-enveda-180 competition train structures (structures.parquet, official RDKit 2026.03.3 scorer_key)
  5. PubChemLite (pubchemlite_structures.parquet, CC0)

Tautomers share identical exact_mass and formula, and 500/500 COCONUT molecules match raw==tautomer key,
so TautomerEnumerator is applied lazily ONLY on shortlisted ±10 ppm window candidates during evaluation/inference.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import sys
import time
import zipfile

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi.chem import neutral_mass  # noqa: E402

SRC_PRIORITY = {"lotus": 0, "coconut": 1, "chebi_lmsd": 2, "train_np": 3, "pubchemlite": 4}
_EL_RE = re.compile(r"([A-Z][a-z]?)")

DEFAULT_INPUTS = {
    "lotus": ROOT / "artifacts/datasets/kaggle/lotus_candidates/candidates_lotus.parquet",
    "coconut_zip": ROOT / "data/external/coconut/coconut_csv-11-2026.zip",
    "coconut_pq": ROOT / "artifacts/datasets/kaggle/coconut_candidates/coconut_structures.parquet",
    "chebi_lmsd": ROOT / "artifacts/datasets/kaggle/chebi_lmsd/bio_structures.parquet",
    "train_structs": ROOT / "data/external/casmi26_panel/casmi26-identity-disjoint-validation-folds/structures.parquet",
    "pubchemlite": ROOT / "artifacts/datasets/kaggle/pubchemlite_candidates/pubchemlite_structures.parquet",
}


def _has_n_hal(formula: str) -> tuple[bool, bool]:
    els = set(_EL_RE.findall(str(formula or "")))
    return ("N" in els), bool(els & {"F", "Cl", "Br", "I"})


def _load_sources(inputs: dict[str, pathlib.Path], limit: int = 0) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    def _cap(df: pd.DataFrame) -> pd.DataFrame:
        return df.iloc[:limit].copy() if limit and len(df) > limit else df

    # 1. LOTUS
    p = inputs.get("lotus")
    if p and p.is_file():
        df = _cap(pd.read_parquet(p, columns=["inchikey14", "smiles", "formula", "monoisotopic_mass"]))
        frames.append(pd.DataFrame({
            "raw_ik14": df["inchikey14"].astype(str).str[:14],
            "scorer_key": "",
            "smiles": df["smiles"].astype(str),
            "formula": df["formula"].astype(str),
            "exact_mass": pd.to_numeric(df["monoisotopic_mass"], errors="coerce"),
            "n_heavy": np.int16(-1),
            "source": "lotus",
            "ann_level": np.int8(0),
        }))
        print(f"[superpool] loaded LOTUS: {len(df):,}", flush=True)

    # 2. COCONUT Nov 2026 zip
    p = inputs.get("coconut_zip")
    if p and p.is_file():
        csv.field_size_limit(10 * 1024 * 1024)
        iks, smis, fms, masses, heavies, anns = [], [], [], [], [], []
        with zipfile.ZipFile(p) as zf:
            csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
            with zf.open(csv_name) as f:
                reader = csv.DictReader(line.decode("utf-8", errors="replace") for line in f)
                for row in reader:
                    ik = (row.get("standard_inchi_key") or "")[:14]
                    s = row.get("canonical_smiles") or ""
                    if len(ik) != 14 or not s:
                        continue
                    try:
                        m = float(row.get("exact_molecular_weight") or 0.0)
                    except ValueError:
                        continue
                    try:
                        nh = int(float(row.get("heavy_atom_count") or -1))
                    except ValueError:
                        nh = -1
                    try:
                        ann = int(float(row.get("annotation_level") or 0))
                    except ValueError:
                        ann = 0
                    iks.append(ik)
                    smis.append(s)
                    fms.append(row.get("molecular_formula") or "")
                    masses.append(m)
                    heavies.append(nh)
                    anns.append(ann)
                    if limit and len(iks) >= limit:
                        break
        frames.append(pd.DataFrame({
            "raw_ik14": iks,
            "scorer_key": "",
            "smiles": smis,
            "formula": fms,
            "exact_mass": np.asarray(masses, dtype=np.float64),
            "n_heavy": np.asarray(heavies, dtype=np.int16),
            "source": "coconut",
            "ann_level": np.asarray(anns, dtype=np.int8),
        }))
        print(f"[superpool] loaded COCONUT Nov 2026: {len(iks):,}", flush=True)

    # 3. COCONUT 2021 parquet
    p = inputs.get("coconut_pq")
    if p and p.is_file():
        df = _cap(pd.read_parquet(p, columns=["key", "smiles", "formula", "exact_mass", "n_heavy"]))
        frames.append(pd.DataFrame({
            "raw_ik14": df["key"].astype(str).str[:14],
            "scorer_key": "",
            "smiles": df["smiles"].astype(str),
            "formula": df["formula"].astype(str),
            "exact_mass": pd.to_numeric(df["exact_mass"], errors="coerce"),
            "n_heavy": pd.to_numeric(df["n_heavy"], errors="coerce").fillna(-1).astype(np.int16),
            "source": "coconut",
            "ann_level": np.int8(1),
        }))
        print(f"[superpool] loaded COCONUT 2021: {len(df):,}", flush=True)

    # 4. ChEBI / LMSD
    p = inputs.get("chebi_lmsd")
    if p and p.is_file():
        df = _cap(pd.read_parquet(p, columns=["inchikey14", "smiles", "monoisotopic_mass"]))
        frames.append(pd.DataFrame({
            "raw_ik14": df["inchikey14"].astype(str).str[:14],
            "scorer_key": "",
            "smiles": df["smiles"].astype(str),
            "formula": "",
            "exact_mass": pd.to_numeric(df["monoisotopic_mass"], errors="coerce"),
            "n_heavy": np.int16(-1),
            "source": "chebi_lmsd",
            "ann_level": np.int8(0),
        }))
        print(f"[superpool] loaded ChEBI/LMSD: {len(df):,}", flush=True)

    # 5. Non-enveda-180 competition train structures (official scorer_key!)
    p = inputs.get("train_structs")
    if p and p.is_file():
        df = pd.read_parquet(p, columns=["inchikey14", "scorer_key", "smiles", "formula", "mono_mass", "n_heavy", "libs"])
        df = _cap(df[df["libs"].astype(str) != "enveda-180"])
        frames.append(pd.DataFrame({
            "raw_ik14": df["inchikey14"].astype(str).str[:14],
            "scorer_key": df["scorer_key"].astype(str).str[:14],
            "smiles": df["smiles"].astype(str),
            "formula": df["formula"].astype(str),
            "exact_mass": pd.to_numeric(df["mono_mass"], errors="coerce"),
            "n_heavy": pd.to_numeric(df["n_heavy"], errors="coerce").fillna(-1).astype(np.int16),
            "source": "train_np",
            "ann_level": np.int8(0),
        }))
        print(f"[superpool] loaded train non-e180: {len(df):,}", flush=True)

    # 6. PubChemLite
    p = inputs.get("pubchemlite")
    if p and p.is_file():
        df = _cap(pd.read_parquet(p, columns=["key", "smiles", "formula", "exact_mass", "n_heavy"]))
        frames.append(pd.DataFrame({
            "raw_ik14": df["key"].astype(str).str[:14],
            "scorer_key": "",
            "smiles": df["smiles"].astype(str),
            "formula": df["formula"].astype(str),
            "exact_mass": pd.to_numeric(df["exact_mass"], errors="coerce"),
            "n_heavy": pd.to_numeric(df["n_heavy"], errors="coerce").fillna(-1).astype(np.int16),
            "source": "pubchemlite",
            "ann_level": np.int8(0),
        }))
        print(f"[superpool] loaded PubChemLite: {len(df):,}", flush=True)

    all_df = pd.concat(frames, ignore_index=True)
    return all_df


def build_superpool(
    inputs: dict[str, pathlib.Path],
    out_dir: pathlib.Path,
    limit: int = 0,
) -> pathlib.Path:
    t0 = time.monotonic()
    df = _load_sources(inputs, limit=limit)
    df = df[
        (df["raw_ik14"].str.len() == 14)
        & df["smiles"].str.len().gt(0)
        & np.isfinite(df["exact_mass"])
        & (df["exact_mass"] >= 50.0)
        & (df["exact_mass"] <= 2000.0)
    ].copy()

    # Canonical grouping key: prefer official scorer_key if present, else raw_ik14
    df["key"] = np.where(df["scorer_key"].str.len() == 14, df["scorer_key"], df["raw_ik14"])
    df["prio"] = df["source"].map(SRC_PRIORITY).astype(np.int8)

    # Source membership flags via fast groupby-any (vectorized)
    for src in SRC_PRIORITY:
        df[f"in_{src}"] = df["source"] == src

    # Sort by priority so 'first' picks best SMILES/formula/mass
    df = df.sort_values(["key", "prio"], kind="mergesort")
    agg = df.groupby("key", sort=False, as_index=False).agg(
        raw_ik14=("raw_ik14", "first"),
        scorer_key=("scorer_key", lambda s: next((x for x in s if len(x) == 14), "")),
        smiles=("smiles", "first"),
        formula=("formula", lambda s: next((x for x in s if x), "")),
        exact_mass=("exact_mass", "first"),
        n_heavy=("n_heavy", "max"),
        in_coconut=("in_coconut", "any"),
        in_lotus=("in_lotus", "any"),
        in_chebi_lmsd=("in_chebi_lmsd", "any"),
        in_pubchemlite=("in_pubchemlite", "any"),
        in_train_np=("in_train_np", "any"),
        coconut_annotation_level=("ann_level", "max"),
    )
    agg["scorer_key"] = np.where(agg["scorer_key"].str.len() == 14, agg["scorer_key"], agg["key"])
    agg["is_multicomponent"] = agg["smiles"].str.contains(".", regex=False)
    agg["is_np_core"] = agg["in_coconut"] | agg["in_lotus"] | agg["in_chebi_lmsd"]
    agg["n_sources"] = (
        agg["in_coconut"].astype(np.int8)
        + agg["in_lotus"].astype(np.int8)
        + agg["in_chebi_lmsd"].astype(np.int8)
        + agg["in_pubchemlite"].astype(np.int8)
        + agg["in_train_np"].astype(np.int8)
    )
    has_n_hal = [_has_n_hal(f) for f in agg["formula"]]
    agg["has_N"] = [x[0] for x in has_n_hal]
    agg["has_halogen"] = [x[1] for x in has_n_hal]

    agg = agg.sort_values("exact_mass", kind="mergesort").reset_index(drop=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "np_superpool_v1.parquet"
    agg.to_parquet(out_path, index=False)
    print(f"[superpool] wrote {out_path} ({len(agg):,} unique keys in {time.monotonic()-t0:.1f}s)", flush=True)
    return out_path


def evaluate_superpool(pool_path: pathlib.Path, bm_dir: pathlib.Path, out_path: pathlib.Path) -> dict:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    te = rdMolStandardize.TautomerEnumerator()

    pool = pd.read_parquet(pool_path).sort_values("exact_mass").reset_index(drop=True)
    c2_mols = pd.read_parquet(bm_dir / "np_class2_strict_mols.parquet")
    c2_spec = pd.read_parquet(bm_dir / "np_class2_strict_spectra.parquet")
    c3_mols = pd.read_parquet(bm_dir / "np_class3_strict_mols.parquet")

    c2_spec["nm"] = neutral_mass(c2_spec["precursor_mz"].to_numpy(np.float64), c2_spec["adduct"].tolist())
    mol_nm = c2_spec.groupby("scorer_key")["nm"].median().to_dict()
    c2_mols["measured_nm"] = c2_mols["scorer_key"].map(mol_nm)

    taut_cache: dict[str, str] = {}

    def lazy_taut_key(smi: str) -> str:
        k = taut_cache.get(smi)
        if k is None:
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                Chem.RemoveStereochemistry(m)
                m = te.Canonicalize(m)
                k = Chem.MolToInchiKey(m)[:14]
            else:
                k = ""
            taut_cache[smi] = k
        return k

    def eval_subset(df_sub: pd.DataFrame, sub_pool: pd.DataFrame, ppm_center: float, ppm_tol: float) -> dict:
        masses = sub_pool["exact_mass"].to_numpy()
        skeys = sub_pool["scorer_key"].to_numpy()
        rkeys = sub_pool["raw_ik14"].to_numpy()
        smis = sub_pool["smiles"].to_numpy()
        hits = 0
        lazy_hits = 0
        win_sizes = []
        for r in df_sub.itertuples(index=False):
            nm = float(r.measured_nm)
            center = nm / (1.0 + ppm_center * 1e-6)
            tol = center * ppm_tol * 1e-6
            lo = int(np.searchsorted(masses, center - tol, side="left"))
            hi = int(np.searchsorted(masses, center + tol, side="right"))
            win_sizes.append(hi - lo)
            target = r.scorer_key
            if target in skeys[lo:hi] or target in rkeys[lo:hi]:
                hits += 1
            elif any(lazy_taut_key(s) == target for s in smis[lo:hi]):
                hits += 1
                lazy_hits += 1
        arr = np.asarray(win_sizes, dtype=np.int64)
        return {
            "n_queries": int(len(df_sub)),
            "recall_10ppm": round(hits / max(1, len(df_sub)), 4),
            "hits": int(hits),
            "lazy_tautomer_hits": int(lazy_hits),
            "window_median": float(np.median(arr)),
            "window_p75": float(np.percentile(arr, 75)),
            "window_p90": float(np.percentile(arr, 90)),
        }

    core = pool[pool["is_np_core"] & ~pool["is_multicomponent"]].reset_index(drop=True)
    full_single = pool[~pool["is_multicomponent"]].reset_index(drop=True)
    c2_env = c2_mols[c2_mols["subset"] == "enveda_np_250"]

    report = {
        "pool_total_keys": int(len(pool)),
        "pool_single_component_keys": int(len(full_single)),
        "pool_np_core_keys": int(len(core)),
        "c3_overlap_before_exclusion": int(len(set(c3_mols["scorer_key"]) & set(pool["scorer_key"]))),
        "eval_0ppm": {
            "np_core_enveda_250": eval_subset(c2_env, core, 0.0, 10.0),
            "np_core_c2_1500": eval_subset(c2_mols, core, 0.0, 10.0),
            "full_enveda_250": eval_subset(c2_env, full_single, 0.0, 10.0),
            "full_c2_1500": eval_subset(c2_mols, full_single, 0.0, 10.0),
        },
        "eval_minus1_5ppm_center": {
            "np_core_enveda_250": eval_subset(c2_env, core, -1.5, 10.0),
            "full_c2_1500": eval_subset(c2_mols, full_single, -1.5, 10.0),
        },
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "artifacts/np_superpool"))
    ap.add_argument("--benchmark-dir", default=str(ROOT / "artifacts/np_benchmark"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--eval-benchmark", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    pool_path = build_superpool(DEFAULT_INPUTS, out_dir, limit=args.limit)
    if args.eval_benchmark:
        evaluate_superpool(pool_path, pathlib.Path(args.benchmark_dir), out_dir / "superpool_eval_report.json")


if __name__ == "__main__":
    main()
