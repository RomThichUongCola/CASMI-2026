"""Build a 400-molecule, 100% ZERO-LEAK, Gold-Standard 50/25/25 Offline Validation Set
(`artifacts/offline_pipeline_val_50_25_25_clean/`) faithful to CASMI-2026:

  - 200 C1 (50%):
      * 150 real Bruker timsTOF spectra from `enveda-np-examples` (in `train.parquet`, tests Stage-1)
      * 50 real spectra NOT in `train.parquet` but IN Stage-7 `ExtLib2` (`28 msnlib + 22 massbank_open_nov`),
        so Stage-7 `ExtLib2` protection is realistically tested offline!
  - 100 C2 (25%):
      * STRICTLY NOT in `train.parquet`, NOT in `massbankharmonized`, NOT in `extlib-gnps-full`,
        NOT in `external_reference_spectra` (0% spectral library leak!)
      * STRICTLY IN PubChem 100M (`pc_ik14.npy`)
      * Standard CASMI-2026 adducts only (`[M+H]+`, `[M-H]-`, `[M+Na]+`, `[M+NH4]+`, `[M+K]+`, `[M+CH2O2-H]-`)
      * Scaffold-disjoint from C3
  - 100 C3 (25%):
      * STRICTLY NOT in ANY spectral library (`train | massbankharmonized | extlib-gnps-full | external_reference_spectra`)
      * Standard CASMI-2026 adducts only
      * 62 PURE DE NOVO molecules STRICTLY NOT IN PubChem 100M (`pc_ik14.npy`)
      * 38 hard unseen-scaffold `enveda180_novel` (`tier_a_hard_unseen_scaffold`, NOT in PubChemLite)

Outputs:
  - test.parquet (exact Kaggle test.parquet schema)
  - ground_truth.parquet (with `in_train`, `in_extlib`, `in_pubchem_100m` audit flags)
  - sample_submission.csv
  - manifest.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from build_offline_pipeline_val import _load_c1_timstof_spectra, _parse_ce

OUT_DIR = Path("artifacts/offline_pipeline_val_50_25_25_clean")
STD_ADDUCTS = {"[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+CH2O2-H]-", "[M+FA-H]-"}


def _clean_recs(g: pd.DataFrame, max_per_mol: int = 4) -> list[dict]:
    recs: list[dict] = []
    # Prefer standard adducts only
    g_std = g.loc[g["adduct"].isin(STD_ADDUCTS)]
    for sr in g_std.itertuples(index=False):
        mzs = np.asarray(sr.ms2_mzs, dtype=np.float64)
        ints = np.asarray(sr.ms2_normalized_intensities, dtype=np.float64)
        if len(mzs) < 3 or len(mzs) != len(ints):
            continue
        pmz = float(sr.precursor_mz)
        if not np.isfinite(pmz) or pmz <= 50.0:
            continue
        add = str(sr.adduct)
        if add == "[M+FA-H]-":
            add = "[M+CH2O2-H]-"
        recs.append({
            "ms2_mzs": mzs.tolist(),
            "ms2_normalized_intensities": ints.tolist(),
            "precursor_mz": pmz,
            "adduct": add,
            "ionization_mode": str(sr.ionization_mode),
            "collision_energy_ev": _parse_ce(getattr(sr, "collision_energy_ev", 20.0)),
        })
        if len(recs) >= max_per_mol:
            break
    return recs


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load exact exclusion sets
    ext_iks = {x.strip() for x in Path("artifacts/all_extlib_ik14.txt").read_text().splitlines() if x.strip()}
    in_pc_100m = {x.strip() for x in Path("artifacts/clean_in_pc.txt").read_text().splitlines() if x.strip()}
    tr = pd.read_parquet("data/raw/train.parquet", columns=["inchikey"])
    train_iks = set(tr["inchikey"].dropna().astype(str).str[:14])
    all_speclib = train_iks | ext_iks
    print(f"[val-clean] Exclusion sets: train={len(train_iks)}, extlib={len(ext_iks)}, union={len(all_speclib)}", flush=True)

    val_mols = pd.read_parquet("artifacts/true_zero_leak_c3_val/true_c3_val_mols.parquet")
    val_specs = pd.read_parquet("artifacts/true_zero_leak_c3_val/true_c3_val_spectra.parquet")
    val_sgrp = {str(ik): g for ik, g in val_specs.groupby("inchikey14", sort=False)}

    # Pre-filter to molecules with >=1 valid standard-adduct spectrum
    valid_recs: dict[str, list[dict]] = {}
    for ik, g in val_sgrp.items():
        r = _clean_recs(g, max_per_mol=4)
        if r:
            valid_recs[ik] = r
    val_mols = val_mols.loc[val_mols["inchikey14"].isin(valid_recs.keys())].copy()
    val_mols["in_train"] = val_mols["inchikey14"].isin(train_iks)
    val_mols["in_extlib"] = val_mols["inchikey14"].isin(ext_iks)
    val_mols["in_any_speclib"] = val_mols["inchikey14"].isin(all_speclib)
    val_mols["in_pc_100m"] = val_mols["inchikey14"].isin(in_pc_100m)

    # ------------------------------------------------------------------
    # 1. C1 (200 mols = 50%): 150 Stage-1 enveda-np-examples + 50 ExtLib2-only
    # ------------------------------------------------------------------
    c1_df = pd.read_parquet("artifacts/np_benchmark/np_class1_crossinst_mols.parquet")
    c1_df = c1_df.loc[c1_df["is_enveda_np"] == True].sort_values("inchikey14").reset_index(drop=True)  # noqa: E712
    c1_specs = _load_c1_timstof_spectra(set(c1_df["inchikey14"].astype(str)), max_per_mol=4)
    c1_stage1 = c1_df.loc[c1_df["inchikey14"].isin(c1_specs.keys())].head(150).copy()
    assert len(c1_stage1) == 150, f"Expected 150 Stage-1 C1, got {len(c1_stage1)}"
    c1_s1_iks = set(c1_stage1["inchikey14"].astype(str))

    # 50 ExtLib2-only C1 (NOT in train.parquet, YES in ExtLib2: prefer msnlib first, then massbank_open_nov)
    c1_ext_pool = val_mols.loc[
        (~val_mols["in_train"])
        & (val_mols["in_extlib"])
        & (~val_mols["inchikey14"].isin(c1_s1_iks))
    ].copy()
    c1_ext_pool["ext_prio"] = c1_ext_pool["source"].map({"msnlib": 0, "massbank_open_nov": 1}).fillna(9)
    c1_extlib = c1_ext_pool.sort_values(["ext_prio", "n_spectra", "inchikey14"], ascending=[True, False, True]).head(50).copy()
    assert len(c1_extlib) == 50, f"Expected 50 ExtLib2 C1, got {len(c1_extlib)}"
    c1_all_iks = c1_s1_iks | set(c1_extlib["inchikey14"].astype(str))

    # ------------------------------------------------------------------
    # 2. C3 (100 mols = 25%): 0% in ANY spectral library!
    #    - All available NOT-in-PubChem-100M molecules (pure de novo C3!)
    #    - Remainder filled with hard unseen-scaffold enveda180_novel
    # ------------------------------------------------------------------
    clean_pool = val_mols.loc[
        (~val_mols["in_any_speclib"]) & (~val_mols["inchikey14"].isin(c1_all_iks))
    ].copy()

    c3_pure = clean_pool.loc[~clean_pool["in_pc_100m"]].copy()
    c3_pure["src_prio"] = c3_pure["source"].map({"enveda180_novel": 0, "massbank_open_nov": 1, "msnlib": 2}).fillna(9)
    c3_pure = c3_pure.sort_values(["src_prio", "n_spectra", "inchikey14"], ascending=[True, False, True]).head(100)
    n_need_c3 = 100 - len(c3_pure)
    c3_pure_iks = set(c3_pure["inchikey14"].astype(str))

    if n_need_c3 > 0:
        c3_hard = clean_pool.loc[
            (clean_pool["in_pc_100m"])
            & (~clean_pool["inchikey14"].isin(c3_pure_iks))
            & (clean_pool["tier"] == "tier_a_hard_unseen_scaffold")
            & (clean_pool["source"] == "enveda180_novel")
        ].sort_values(["n_spectra", "inchikey14"], ascending=[False, True]).head(n_need_c3)
        c3_pick = pd.concat([c3_pure, c3_hard], ignore_index=True)
    else:
        c3_pick = c3_pure.copy()
    assert len(c3_pick) == 100, f"Expected 100 C3, got {len(c3_pick)}"
    c3_iks = set(c3_pick["inchikey14"].astype(str))
    c3_scaffolds = set(c3_pick["murcko_scaffold"].dropna().astype(str))

    # ------------------------------------------------------------------
    # 3. C2 (100 mols = 25%): 0% in ANY spectral library, 100% IN PubChem 100M!
    #    Scaffold-disjoint from C3, prefer enveda180_novel tier_b + msnlib + clean massbank
    # ------------------------------------------------------------------
    c2_pool = clean_pool.loc[
        (clean_pool["in_pc_100m"])
        & (~clean_pool["inchikey14"].isin(c3_iks))
        & (~clean_pool["murcko_scaffold"].astype(str).isin(c3_scaffolds))
    ].copy()
    c2_pool["c2_prio"] = c2_pool["tier"].map({
        "tier_b_analog_known_scaffold": 0,
        "tier_a2_unseen_scaffold_sim60p": 1,
        "tier_a_hard_unseen_scaffold": 2,
    }).fillna(9)
    c2_pool["src_prio"] = c2_pool["source"].map({"enveda180_novel": 0, "msnlib": 1, "massbank_open_nov": 2}).fillna(9)
    c2_pick = c2_pool.sort_values(["c2_prio", "src_prio", "n_spectra", "inchikey14"], ascending=[True, True, False, True]).head(100).copy()
    assert len(c2_pick) == 100, f"Expected 100 C2, got {len(c2_pick)}"

    # Strict leak assertions!
    assert len(set(c2_pick["inchikey14"]) & all_speclib) == 0, "LEAK: C2 overlaps spectral library!"
    assert len(set(c3_pick["inchikey14"]) & all_speclib) == 0, "LEAK: C3 overlaps spectral library!"
    assert len(set(c2_pick["inchikey14"]) & set(c3_pick["inchikey14"])) == 0, "Overlap C2/C3!"
    assert len(set(c2_pick["inchikey14"]) & c1_all_iks) == 0, "Overlap C1/C2!"
    assert len(set(c3_pick["inchikey14"]) & c1_all_iks) == 0, "Overlap C1/C3!"

    gt_rows, spec_rows = [], []
    mol_idx = 0

    def _add_mol(
        cls_lbl: str,
        sub_lbl: str,
        ik: str,
        smi: str,
        form: str,
        mass: float,
        src: str,
        tier: str,
        scaf: str,
        in_tr: bool,
        in_ext: bool,
        in_pc: bool,
        recs: list[dict],
    ) -> None:
        nonlocal mol_idx
        mol_idx += 1
        mid = f"valclean_{cls_lbl.lower()}_{mol_idx:04d}"
        gt_rows.append({
            "molecule_id": mid,
            "class_label": cls_lbl,
            "subclass": sub_lbl,
            "inchikey14": ik,
            "smiles": smi,
            "formula": form,
            "exact_mass": float(mass),
            "source": src,
            "tier": tier,
            "murcko_scaffold": scaf,
            "in_train": bool(in_tr),
            "in_extlib": bool(in_ext),
            "in_pubchem_100m": bool(in_pc),
        })
        for si, rec in enumerate(recs, 1):
            spec_rows.append({
                "molecule_id": mid,
                "spectrum_id": f"{mid}_s{si}",
                "ms2_mzs": rec["ms2_mzs"],
                "ms2_normalized_intensities": rec["ms2_normalized_intensities"],
                "base_peak_intensity": 10000.0,
                "adduct": rec["adduct"],
                "ionization_mode": rec["ionization_mode"],
                "instrument_type": "timsTOF",
                "precursor_mz": float(rec["precursor_mz"]),
                "collision_energy_orig": str(rec["collision_energy_ev"]),
                "collision_energy_ev": float(rec["collision_energy_ev"]),
                "collision_energy_orig_units": "eV",
            })

    # Add C1 Stage-1
    for r in c1_stage1.itertuples(index=False):
        ik = str(r.inchikey14)
        _add_mol(
            "C1", "c1_stage1_train", ik, str(r.smiles), str(r.formula), float(r.mono_mass),
            str(getattr(r, "query_ingest_lib", "enveda-np-examples")), "c1_stage1_train",
            str(getattr(r, "scaffold_group", "")), True, ik in ext_iks, True, c1_specs[ik],
        )

    # Add C1 ExtLib2-only
    for r in c1_extlib.itertuples(index=False):
        ik = str(r.inchikey14)
        _add_mol(
            "C1", "c1_stage7_extlib", ik, str(r.smiles), str(r.formula), float(r.exact_mass),
            str(r.source), "c1_stage7_extlib", str(getattr(r, "murcko_scaffold", "")),
            False, True, True, valid_recs[ik],
        )

    # Add C2
    for r in c2_pick.itertuples(index=False):
        ik = str(r.inchikey14)
        _add_mol(
            "C2", "c2_zero_leak_pubchem", ik, str(r.smiles), str(r.formula), float(r.exact_mass),
            str(r.source), str(r.tier), str(getattr(r, "murcko_scaffold", "")),
            False, False, True, valid_recs[ik],
        )

    # Add C3
    for r in c3_pick.itertuples(index=False):
        ik = str(r.inchikey14)
        is_pc = bool(r.in_pc_100m)
        sub_lbl = "c3_unseen_scaffold_in_pc" if is_pc else "c3_pure_denovo_not_in_pc"
        _add_mol(
            "C3", sub_lbl, ik, str(r.smiles), str(r.formula), float(r.exact_mass),
            str(r.source), str(r.tier), str(getattr(r, "murcko_scaffold", "")),
            False, False, is_pc, valid_recs[ik],
        )

    gt_df = pd.DataFrame(gt_rows)
    test_df = pd.DataFrame(spec_rows)
    sub_df = pd.DataFrame({"molecule_id": gt_df["molecule_id"], "smiles": "C"})
    gt_df.to_parquet(OUT_DIR / "ground_truth.parquet", index=False)
    test_df.to_parquet(OUT_DIR / "test.parquet", index=False)
    sub_df.to_csv(OUT_DIR / "sample_submission.csv", index=False)

    manifest = {
        "n_mols": int(len(gt_df)),
        "n_spectra": int(len(test_df)),
        "ratio": "50/25/25",
        "class_counts": gt_df["class_label"].value_counts().to_dict(),
        "subclass_counts": gt_df["subclass"].value_counts().to_dict(),
        "source_counts": gt_df.groupby(["class_label", "source"]).size().to_dict(),
        "leak_audit": {
            "c2_in_train": int(gt_df.loc[gt_df["class_label"] == "C2", "in_train"].sum()),
            "c2_in_extlib": int(gt_df.loc[gt_df["class_label"] == "C2", "in_extlib"].sum()),
            "c3_in_train": int(gt_df.loc[gt_df["class_label"] == "C3", "in_train"].sum()),
            "c3_in_extlib": int(gt_df.loc[gt_df["class_label"] == "C3", "in_extlib"].sum()),
            "c3_not_in_pubchem_100m": int((~gt_df.loc[gt_df["class_label"] == "C3", "in_pubchem_100m"]).sum()),
        },
    }
    # Convert tuple keys in source_counts to strings for JSON
    manifest["source_counts"] = {f"{k[0]}:{k[1]}": int(v) for k, v in manifest["source_counts"].items()}
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[val-clean] Built {OUT_DIR} in {time.time()-t0:.1f}s:")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
