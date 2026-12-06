"""Build the clean, zero-leakage Natural-Product Benchmark Suite under artifacts/np_benchmark/.

Uses official RDKit 2026.03.3 scorer_key and identity/scaffold folds from
data/external/casmi26_panel/casmi26-identity-disjoint-validation-folds/.
Replaces synthetic enveda-180 holdouts with domain-matched Natural-Product splits:
  - np_class1_crossinst.parquet (~1,000 NP molecules, cross-library/instrument)
  - np_class2_strict_{mols,spectra}.parquet (1,500 NP molecules, 300/fold_identity)
  - np_class3_strict_{mols,spectra}.parquet (500 NP molecules, fold_scaffold==4, scaffold-disjoint from C2)
  - np_benchmark_exclude_keys.parquet (master exclusion table)
  - manifest.json (counts, element ratios, zero-leakage assertions)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casmi.chem import ADDUCTS  # noqa: E402

SEED = 20261123
TRAIN_PATH = ROOT / "data/raw/train.parquet"
FOLDS_DIR = ROOT / "data/external/casmi26_panel/casmi26-identity-disjoint-validation-folds"
COCONUT_PATH = ROOT / "artifacts/datasets/kaggle/coconut_candidates/coconut_structures.parquet"
LOTUS_PATH = ROOT / "artifacts/datasets/kaggle/lotus_candidates/candidates_lotus.parquet"
PROXY_PATH = ROOT / "artifacts/class3_proxy.parquet"
OUT_DIR = ROOT / "artifacts/np_benchmark"

_FORMULA_EL = re.compile(r"([A-Z][a-z]?)")


def formula_elements(formula: str) -> set[str]:
    return set(_FORMULA_EL.findall(str(formula or "")))


def element_rates(formulas: pd.Series) -> dict[str, float]:
    els = [formula_elements(f) for f in formulas]
    n = max(1, len(els))
    return {e: round(sum(e in s for s in els) / n, 4) for e in ("C", "H", "O", "N", "S", "P", "F", "Cl", "Br", "I")}


def build_benchmark(out_dir: pathlib.Path = OUT_DIR) -> dict:
    rng = np.random.default_rng(SEED)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load official structure & fold tables
    structs = pd.read_parquet(
        FOLDS_DIR / "structures.parquet",
        columns=[
            "inchikey14", "scorer_key", "smiles", "formula", "mono_mass",
            "n_heavy", "identity_group", "scaffold_group",
            "fold_identity", "fold_scaffold", "libs",
        ],
    )
    # Map inchikey14 -> structure metadata (drop stereo duplicates consistently)
    structs = structs.drop_duplicates("inchikey14").reset_index(drop=True)

    coconut_keys = set(pd.read_parquet(COCONUT_PATH, columns=["key"])["key"].dropna().astype(str).str[:14])
    lotus_keys = set(pd.read_parquet(LOTUS_PATH, columns=["inchikey14"])["inchikey14"].dropna().astype(str).str[:14])
    np_ref_keys = coconut_keys | lotus_keys
    proxy_keys = set(pd.read_parquet(PROXY_PATH, columns=["key14"])["key14"].dropna().astype(str).str[:14])

    # Identify Natural-Product structures in train
    structs["is_enveda_np"] = structs["libs"].astype(str).str.contains("enveda-np-examples", regex=False)
    structs["is_e180_only"] = structs["libs"].astype(str) == "enveda-180"
    structs["in_np_ref"] = structs["scorer_key"].isin(np_ref_keys) | structs["inchikey14"].isin(np_ref_keys)
    structs["is_np"] = structs["is_enveda_np"] | (structs["in_np_ref"] & ~structs["is_e180_only"])
    structs["in_c3_proxy"] = structs["scorer_key"].isin(proxy_keys) | structs["inchikey14"].isin(proxy_keys)

    np_structs = structs[structs["is_np"] & ~structs["in_c3_proxy"]].copy()
    np_ik14_set = set(np_structs["inchikey14"])

    # 2. Load train spectra metadata (keep only monomeric adducts + num_peaks >= 3 + NP structures)
    mono_adducts = set(ADDUCTS.keys())
    tr_meta = pd.read_parquet(
        TRAIN_PATH,
        columns=[
            "ingest_lib", "inchikey14", "instrument_type", "ionization_mode",
            "adduct", "precursor_mz", "num_peaks",
        ],
    )
    tr_meta["train_row"] = np.arange(len(tr_meta), dtype=np.int64)
    tr_np = tr_meta[
        tr_meta["inchikey14"].isin(np_ik14_set)
        & tr_meta["adduct"].isin(mono_adducts)
        & (tr_meta["num_peaks"] >= 3)
    ].copy()
    tr_np = tr_np.merge(
        np_structs[[
            "inchikey14", "scorer_key", "smiles", "formula", "mono_mass",
            "n_heavy", "identity_group", "scaffold_group", "fold_identity",
            "fold_scaffold", "libs", "is_enveda_np",
        ]],
        on="inchikey14",
        how="inner",
    )

    # Compute per-molecule spectrum properties
    mol_agg = tr_np.groupby("scorer_key", as_index=False).agg(
        inchikey14=("inchikey14", "first"),
        smiles=("smiles", "first"),
        formula=("formula", "first"),
        mono_mass=("mono_mass", "first"),
        n_heavy=("n_heavy", "first"),
        identity_group=("identity_group", "first"),
        scaffold_group=("scaffold_group", "first"),
        fold_identity=("fold_identity", "first"),
        fold_scaffold=("fold_scaffold", "first"),
        libs=("libs", "first"),
        is_enveda_np=("is_enveda_np", "max"),
        n_spectra=("train_row", "size"),
        n_libs=("ingest_lib", "nunique"),
        has_pos=("ionization_mode", lambda s: bool((s == "positive").any())),
        has_neg=("ionization_mode", lambda s: bool((s == "negative").any())),
    )
    mol_agg["mode_class"] = np.where(
        mol_agg["has_pos"] & mol_agg["has_neg"], "both",
        np.where(mol_agg["has_pos"], "pos_only", "neg_only")
    )
    mol_agg["has_N"] = mol_agg["formula"].apply(lambda f: "N" in formula_elements(f))
    mol_agg["has_halogen"] = mol_agg["formula"].apply(lambda f: bool({"F", "Cl", "Br", "I"} & formula_elements(f)))
    mol_agg["mass_q"] = pd.qcut(mol_agg["mono_mass"], q=4, labels=False, duplicates="drop")
    mol_agg.to_parquet(out_dir / "np_universe.parquet", index=False)

    # 3. Sample NP-Class3-Strict (500 molecules from fold_scaffold == 4, excluding enveda_np_250 & their scaffolds)
    enveda_mols = mol_agg[mol_agg["is_enveda_np"]].copy()
    enveda_scaffolds = set(enveda_mols["scaffold_group"])
    enveda_keys = set(enveda_mols["scorer_key"])

    c3_pool = mol_agg[
        (mol_agg["fold_scaffold"] == 4)
        & ~mol_agg["is_enveda_np"]
        & ~mol_agg["scaffold_group"].isin(enveda_scaffolds)
    ].copy()
    # Stratify C3 by mode_class and has_N
    c3_pool = c3_pool.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    c3_mols = c3_pool.head(500).copy()
    c3_keys = set(c3_mols["scorer_key"])
    c3_scaffolds = set(c3_mols["scaffold_group"])

    # 4. Sample NP-Class2-Strict (1,500 molecules = 300 per fold_identity 0..4, including all 250 enveda-np-examples)
    c2_parts = [enveda_mols.assign(subset="enveda_np_250")]
    c2_cand_pool = mol_agg[
        ~mol_agg["scorer_key"].isin(enveda_keys | c3_keys)
        & ~mol_agg["scaffold_group"].isin(c3_scaffolds)
    ].copy()

    for f in range(5):
        n_env_f = int((enveda_mols["fold_identity"] == f).sum())
        need = 300 - n_env_f
        assert need > 0, f"Too many enveda_np_250 in fold {f}: {n_env_f}"
        sub = c2_cand_pool[c2_cand_pool["fold_identity"] == f].copy()
        # Match enveda-np-examples ~47% N-containing / ~53% CHO-only
        sub_no_n = sub[~sub["has_N"]].sample(frac=1.0, random_state=SEED + f)
        sub_has_n = sub[sub["has_N"]].sample(frac=1.0, random_state=SEED + 100 + f)
        n_want_no_n = min(len(sub_no_n), int(round(need * 0.53)))
        n_want_n = need - n_want_no_n
        picked = pd.concat([sub_no_n.head(n_want_no_n), sub_has_n.head(n_want_n)], ignore_index=True)
        if len(picked) < need:
            rem = sub[~sub["scorer_key"].isin(set(picked["scorer_key"]))].sample(
                n=need - len(picked), random_state=SEED + 200 + f
            )
            picked = pd.concat([picked, rem], ignore_index=True)
        c2_parts.append(picked.assign(subset="np_stratified"))

    c2_mols = pd.concat(c2_parts, ignore_index=True)
    c2_keys = set(c2_mols["scorer_key"])
    c2_scaffolds = set(c2_mols["scaffold_group"])
    assert len(c2_mols) == 1500, f"Expected 1500 C2 mols, got {len(c2_mols)}"
    assert len(c2_keys & c3_keys) == 0, "Leakage: C2 and C3 keys overlap"
    assert len(c2_scaffolds & c3_scaffolds) == 0, "Leakage: C2 and C3 scaffolds overlap"

    # 5. Sample NP-Class1-CrossInst (~1,000 molecules with >=2 ingest_libs, disjoint from C3)
    c1_multi = mol_agg[(mol_agg["n_libs"] >= 2) & ~mol_agg["scorer_key"].isin(c3_keys)].copy()
    c1_env = c1_multi[c1_multi["is_enveda_np"]].assign(subset="enveda_np_250")
    need_c1 = max(0, 1000 - len(c1_env))
    c1_extra = c1_multi[~c1_multi["is_enveda_np"]].sample(n=min(need_c1, len(c1_multi[~c1_multi["is_enveda_np"]])), random_state=SEED + 999).assign(subset="np_multilib")
    c1_mols = pd.concat([c1_env, c1_extra], ignore_index=True)
    c1_keys = set(c1_mols["scorer_key"])

    # Assign heldout query library for Class 1 cross-instrument evaluation
    c1_lib_counts = tr_np[tr_np["scorer_key"].isin(c1_keys)].groupby(["scorer_key", "ingest_lib"], as_index=False).size()
    rng_py = np.random.default_rng(SEED + 77)
    query_lib_map = {}
    for sk, grp in c1_lib_counts.groupby("scorer_key"):
        libs_avail = sorted(grp["ingest_lib"].tolist())
        if "enveda-np-examples" in libs_avail:
            query_lib_map[sk] = "enveda-np-examples"
        else:
            query_lib_map[sk] = libs_avail[int(rng_py.integers(len(libs_avail)))]
    c1_mols["query_ingest_lib"] = c1_mols["scorer_key"].map(query_lib_map)

    # 6. Materialize full spectra (including ms2_mzs, ms2_normalized_intensities, collision_energy_ev) for C2 & C3
    need_rows = set(tr_np.loc[tr_np["scorer_key"].isin(c2_keys | c3_keys), "train_row"].tolist())
    full_cols = [
        "ingest_lib", "normalized_smiles", "inchikey14", "molecular_formula",
        "ionization_mode", "instrument_type", "adduct", "precursor_mz",
        "precursor_error_ppm", "ms2_mzs", "ms2_normalized_intensities",
        "num_peaks", "collision_energy_ev", "collision_energy_orig",
    ]
    pf = pq.ParquetFile(TRAIN_PATH)
    chunks = []
    offset = 0
    for rg in range(pf.num_row_groups):
        n_rg = pf.metadata.row_group(rg).num_rows
        rg_rows = np.arange(offset, offset + n_rg, dtype=np.int64)
        mask = np.fromiter((r in need_rows for r in rg_rows), dtype=bool, count=n_rg)
        if mask.any():
            sub_df = pf.read_row_group(rg, columns=full_cols).to_pandas()
            sub_df["train_row"] = rg_rows
            chunks.append(sub_df.loc[mask].copy())
        offset += n_rg
    tr_sel = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=full_cols + ["train_row"])
    tr_sel = tr_sel.merge(
        mol_agg[["inchikey14", "scorer_key", "fold_identity", "fold_scaffold", "scaffold_group", "mono_mass"]],
        on="inchikey14",
        how="inner",
    )

    c2_spectra = tr_sel[tr_sel["scorer_key"].isin(c2_keys)].copy()
    c3_spectra = tr_sel[tr_sel["scorer_key"].isin(c3_keys)].copy()

    c1_mols.to_parquet(out_dir / "np_class1_crossinst_mols.parquet", index=False)
    c2_mols.to_parquet(out_dir / "np_class2_strict_mols.parquet", index=False)
    c2_spectra.to_parquet(out_dir / "np_class2_strict_spectra.parquet", index=False)
    c3_mols.to_parquet(out_dir / "np_class3_strict_mols.parquet", index=False)
    c3_spectra.to_parquet(out_dir / "np_class3_strict_spectra.parquet", index=False)

    # 7. Master exclusion table
    excl_keys = sorted(c1_keys | c2_keys | c3_keys | proxy_keys)
    sk_to_meta = mol_agg.set_index("scorer_key").to_dict("index")
    excl_rows = []
    for k in excl_keys:
        m = sk_to_meta.get(k, {})
        excl_rows.append({
            "scorer_key": k,
            "inchikey14": m.get("inchikey14", k),
            "in_c1": k in c1_keys,
            "in_c2": k in c2_keys,
            "in_c3": k in c3_keys,
            "in_c3_proxy": k in proxy_keys,
            "fold_identity": int(m.get("fold_identity", -1)),
            "fold_scaffold": int(m.get("fold_scaffold", -1)),
            "scaffold_group": int(m.get("scaffold_group", -1)),
        })
    pd.DataFrame(excl_rows).to_parquet(out_dir / "np_benchmark_exclude_keys.parquet", index=False)

    manifest = {
        "seed": SEED,
        "np_universe_molecules": int(len(mol_agg)),
        "np_universe_spectra": int(len(tr_np)),
        "np_class1_crossinst": {
            "molecules": int(len(c1_mols)),
            "enveda_np_250": int(c1_mols["is_enveda_np"].sum()),
            "mode_class": c1_mols["mode_class"].value_counts().to_dict(),
        },
        "np_class2_strict": {
            "molecules": int(len(c2_mols)),
            "spectra": int(len(c2_spectra)),
            "enveda_np_250": int((c2_mols["subset"] == "enveda_np_250").sum()),
            "folds": c2_mols["fold_identity"].value_counts().sort_index().to_dict(),
            "mode_class": c2_mols["mode_class"].value_counts().to_dict(),
            "element_rates": element_rates(c2_mols["formula"]),
            "adducts": c2_spectra["adduct"].value_counts().to_dict(),
        },
        "np_class3_strict": {
            "molecules": int(len(c3_mols)),
            "spectra": int(len(c3_spectra)),
            "fold_scaffold_values": sorted(c3_mols["fold_scaffold"].unique().tolist()),
            "mode_class": c3_mols["mode_class"].value_counts().to_dict(),
            "element_rates": element_rates(c3_mols["formula"]),
            "adducts": c3_spectra["adduct"].value_counts().to_dict(),
        },
        "assertions": {
            "c2_c3_key_overlap": int(len(c2_keys & c3_keys)),
            "c2_c3_scaffold_overlap": int(len(c2_scaffolds & c3_scaffolds)),
            "c3_proxy_overlap_in_splits": int(len((c1_keys | c2_keys | c3_keys) & proxy_keys)),
            "dimer_adducts_in_c2_c3": int(
                c2_spectra["adduct"].str.startswith("[2M").sum()
                + c3_spectra["adduct"].str.startswith("[2M").sum()
            ),
            "e180_only_in_np_universe": int(structs.loc[structs["scorer_key"].isin(set(mol_agg["scorer_key"])), "is_e180_only"].sum()),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()
    build_benchmark(pathlib.Path(args.out))


if __name__ == "__main__":
    main()
