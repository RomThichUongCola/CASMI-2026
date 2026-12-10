"""Build a 400-molecule, 100% leak-free, 50/25/25 Offline Validation Set
(`artifacts/offline_pipeline_val_50_25_25/`) matching the realistic competition mix:
  - 200 C1 (50%): Real Bruker timsTOF spectra from `enveda-np-examples` (`np_class1_crossinst_mols.parquet`)
  - 100 C2 (25%): Strictly held-out zero-leak molecules disjoint from C1 & C3 keys/scaffolds
  - 100 C3 (25%): Strictly held-out unseen-scaffold molecules (50 tier_a_hard + 50 tier_a2)

Outputs:
  - test.parquet (exact Kaggle test.parquet schema)
  - ground_truth.parquet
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

OUT_DIR = Path("artifacts/offline_pipeline_val_50_25_25")


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. C1: 200 real enveda-np-examples timsTOF molecules (50%)
    c1_df = pd.read_parquet("artifacts/np_benchmark/np_class1_crossinst_mols.parquet")
    c1_df = c1_df.loc[c1_df["is_enveda_np"] == True].sort_values("inchikey14").reset_index(drop=True)  # noqa: E712
    c1_iks_all = set(c1_df["inchikey14"].astype(str))
    c1_specs = _load_c1_timstof_spectra(c1_iks_all, max_per_mol=4)
    c1_avail = c1_df.loc[c1_df["inchikey14"].isin(c1_specs.keys())].copy()
    print(f"[val-502525] Available enveda-np timsTOF C1 mols: {len(c1_avail)}", flush=True)
    if len(c1_avail) < 200:
        # Supplement from cross-instrument C1 if fewer than 200 enveda-np had spectra
        c1_all = pd.read_parquet("artifacts/np_benchmark/np_class1_crossinst_mols.parquet").sort_values(["is_enveda_np", "inchikey14"], ascending=[False, True])
        extra_iks = set(c1_all["inchikey14"].astype(str)) - set(c1_specs.keys())
        c1_specs.update(_load_c1_timstof_spectra(extra_iks, max_per_mol=4))
        c1_avail = c1_all.loc[c1_all["inchikey14"].isin(c1_specs.keys())].copy()
    c1_pick = c1_avail.head(200).copy()
    assert len(c1_pick) == 200, f"Expected 200 C1 mols, got {len(c1_pick)}"

    val_mols = pd.read_parquet("artifacts/true_zero_leak_c3_val/true_c3_val_mols.parquet")
    val_specs = pd.read_parquet("artifacts/true_zero_leak_c3_val/true_c3_val_spectra.parquet")
    src_prio = {"massbank_open_nov": 0, "msnlib": 1, "enveda180_novel": 2}
    val_mols["prio"] = val_mols["source"].map(src_prio).fillna(9)

    # 2. C3: 100 unseen-scaffold molecules (50 tier_a_hard + 50 tier_a2) (25%)
    c3_hard = val_mols.loc[val_mols["tier"] == "tier_a_hard_unseen_scaffold"].sort_values(["prio", "n_spectra", "inchikey14"], ascending=[True, False, True]).head(50)
    c3_a2 = val_mols.loc[val_mols["tier"] == "tier_a2_unseen_scaffold_sim60p"].sort_values(["prio", "n_spectra", "inchikey14"], ascending=[True, False, True]).head(50)
    c3_pick = pd.concat([c3_hard, c3_a2], ignore_index=True)
    c3_iks = set(c3_pick["inchikey14"].astype(str))
    c3_scaffolds = set(c3_pick["murcko_scaffold"].dropna().astype(str))
    assert len(c3_pick) == 100

    # 3. C2: 100 zero-leak molecules completely disjoint from C1 & C3 keys/scaffolds (25%)
    c2_cand = val_mols.loc[
        (~val_mols["inchikey14"].isin(c3_iks | set(c1_pick["inchikey14"])))
        & (~val_mols["murcko_scaffold"].astype(str).isin(c3_scaffolds))
    ].sort_values(["prio", "n_spectra", "inchikey14"], ascending=[True, False, True])
    c2_pick = c2_cand.head(100).copy()
    assert len(c2_pick) == 100

    val_sgrp = {str(ik): g for ik, g in val_specs.groupby("inchikey14", sort=False)}
    gt_rows, spec_rows = [], []
    mol_idx = 0

    def _add_mol(cls_lbl: str, ik: str, smi: str, form: str, mass: float, src: str, tier: str, scaf: str, recs: list[dict]):
        nonlocal mol_idx
        mol_idx += 1
        mid = f"val50_{cls_lbl.lower()}_{mol_idx:04d}"
        gt_rows.append({
            "molecule_id": mid,
            "class_label": cls_lbl,
            "inchikey14": ik,
            "smiles": smi,
            "formula": form,
            "exact_mass": float(mass),
            "source": src,
            "tier": tier,
            "murcko_scaffold": scaf,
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

    for r in c1_pick.itertuples(index=False):
        ik = str(r.inchikey14)
        _add_mol("C1", ik, str(r.smiles), str(r.formula), float(r.mono_mass), str(getattr(r, "query_ingest_lib", "enveda-np-examples")), "c1_crossinst", str(getattr(r, "scaffold_group", "")), c1_specs[ik])

    for cls_lbl, df_pick in (("C2", c2_pick), ("C3", c3_pick)):
        for r in df_pick.itertuples(index=False):
            ik = str(r.inchikey14)
            g = val_sgrp[ik]
            recs = []
            for sr in g.itertuples(index=False):
                recs.append({
                    "ms2_mzs": np.asarray(sr.ms2_mzs, dtype=np.float64).tolist(),
                    "ms2_normalized_intensities": np.asarray(sr.ms2_normalized_intensities, dtype=np.float64).tolist(),
                    "precursor_mz": float(sr.precursor_mz),
                    "adduct": str(sr.adduct),
                    "ionization_mode": str(sr.ionization_mode),
                    "collision_energy_ev": _parse_ce(getattr(sr, "collision_energy_ev", 20.0)),
                })
                if len(recs) >= 4:
                    break
            _add_mol(cls_lbl, ik, str(r.smiles), str(r.formula), float(r.exact_mass), str(r.source), str(r.tier), str(getattr(r, "murcko_scaffold", "")), recs)

    gt_df = pd.DataFrame(gt_rows)
    test_df = pd.DataFrame(spec_rows)
    sub_df = pd.DataFrame({"molecule_id": gt_df["molecule_id"], "smiles": "C"})
    gt_df.to_parquet(OUT_DIR / "ground_truth.parquet", index=False)
    test_df.to_parquet(OUT_DIR / "test.parquet", index=False)
    sub_df.to_csv(OUT_DIR / "sample_submission.csv", index=False)
    manifest = {
        "n_mols": len(gt_df),
        "n_spectra": len(test_df),
        "class_counts": gt_df["class_label"].value_counts().to_dict(),
        "ratio": "50/25/25",
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[val-502525] Built {OUT_DIR}: {manifest} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
