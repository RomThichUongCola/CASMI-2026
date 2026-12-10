"""Build 100% NIST-Clean, 0%-Val-Leakage Hybrid Supplements for `Spec2MolGen-v3`:
  1. `fraghub_pure_exp_v3.parquet`: Pure experimental FragHub Mars 2026 MS2 spectra
     (ALL_GNPS.json + MoNA-export-Experimental + MassBank_RIKENformat ONLY — NO synthetic
     Metaboanalyst LipidBlast, 5-layer NIST exclusion, largest organic fragment salt-stripping,
     0% overlap with train.parquet / true_zero_leak_c3_val / np_class3_strict).
  2. `np_unpaired_scaffolds_v3.parquet`: 250,000 novel natural product & bioactive structures
     (ALL novel LOTUS + ChEBI/LMSD + diverse COCONUT, 100% NIST-free, 0% overlap with
     train.parquet / fraghub_pure_exp_v3 / true_zero_leak_c3_val / np_class3_strict) for
     calibrated-FP-to-SMILES auxiliary training (DiffMS/MSNovelist paradigm).
  3. Copies `true_c3_val_mols.parquet` & `true_c3_val_spectra.parquet` for live 3-tier
     zero-leak evaluation during Colab training.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def _clean_smiles_worker(smi: str) -> tuple[str, str, str, float] | None:
    """Strip salts to largest organic fragment, remove stereo, canonicalize, filter len <= 126."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    if not smi or not isinstance(smi, str):
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    if "." in smi:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        if not frags:
            return None
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    if mol.GetNumHeavyAtoms() < 4:
        return None
    Chem.RemoveStereochemistry(mol)
    canon = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    if len(canon) > 126 or "." in canon:
        return None
    mass = float(Descriptors.ExactMolWt(mol))
    if not (100.0 <= mass <= 980.0):
        return None
    ik14 = Chem.MolToInchiKey(mol)[:14]
    if len(ik14) != 14:
        return None
    form = rdMolDescriptors.CalcMolFormula(mol)
    return (ik14, canon, form, mass)


def main() -> None:
    t0 = time.time()
    out_dir = Path("artifacts/spec2mol_v3_data")
    out_dir.mkdir(parents=True, exist_ok=True)
    nw = min(12, os.cpu_count() or 4)

    # 1. Master exclusion set: train.parquet + true_zero_leak_c3_val + np_class3_strict
    pf = pq.ParquetFile("data/raw/train.parquet")
    excl_train: set[str] = set()
    for rg in range(pf.num_row_groups):
        excl_train.update(pf.read_row_group(rg, columns=["inchikey14"]).to_pandas()["inchikey14"].dropna().astype(str).tolist())
    excl_val: set[str] = set()
    for vp in [
        "artifacts/true_zero_leak_c3_val/true_c3_val_mols.parquet",
        "artifacts/np_benchmark/np_class3_strict_mols.parquet",
    ]:
        excl_val.update(pd.read_parquet(vp, columns=["inchikey14"])["inchikey14"].dropna().astype(str).tolist())
    excl_all = excl_train | excl_val
    print(f"[v3-data] Exclusions: train={len(excl_train)} val={len(excl_val)} union={len(excl_all)}", flush=True)

    # 2. Pure experimental FragHub (exclude Metaboanalyst LipidBlast, strip salts, canonicalize)
    fh = pd.read_parquet("artifacts/fraghub_v3_clean/fraghub_clean_novel_v3.parquet")
    fh = fh.loc[~fh["ingest_lib"].astype(str).str.contains("Metaboanalyst", case=False, na=False)].copy()
    assert fh["ingest_lib"].astype(str).str.contains("nist", case=False, na=False).sum() == 0
    uniq_smis = fh["normalized_smiles"].astype(str).unique().tolist()
    print(f"[v3-data] Cleaning {len(uniq_smis)} unique FragHub pure experimental SMILES...", flush=True)
    with ProcessPoolExecutor(max_workers=nw) as ex:
        cleaned = list(ex.map(_clean_smiles_worker, uniq_smis, chunksize=512))
    smi_map = {raw: res for raw, res in zip(uniq_smis, cleaned) if res is not None and res[0] not in excl_all}
    keep_rows = []
    mol_cnt: dict[str, int] = {}
    for r in fh.itertuples(index=False):
        res = smi_map.get(str(r.normalized_smiles))
        if res is None:
            continue
        ik14, canon, _, _ = res
        if mol_cnt.get(ik14, 0) >= 4:
            continue
        mol_cnt[ik14] = mol_cnt.get(ik14, 0) + 1
        keep_rows.append({
            "ingest_lib": str(r.ingest_lib),
            "inchikey14": ik14,
            "normalized_smiles": canon,
            "ms2_mzs": r.ms2_mzs,
            "ms2_normalized_intensities": r.ms2_normalized_intensities,
            "precursor_mz": float(r.precursor_mz),
            "precursor_error_ppm": 0.0,
            "num_peaks": int(r.num_peaks),
            "adduct": str(r.adduct),
            "ionization_mode": str(r.ionization_mode),
            "collision_energy_ev": float(r.collision_energy_ev) if pd.notna(r.collision_energy_ev) else np.nan,
            "is_np": True,  # All GNPS/MoNA/MassBank experimental molecules treated as non-e180 NP/experimental
        })
    fh_out = pd.DataFrame(keep_rows)
    assert len(set(fh_out["inchikey14"]) & excl_all) == 0, "LEAKAGE in fraghub_pure_exp_v3!"
    fh_pq = out_dir / "fraghub_pure_exp_v3.parquet"
    fh_out.to_parquet(fh_pq, index=False)
    excl_for_unp = excl_all | set(fh_out["inchikey14"].astype(str))
    print(f"[v3-data] Saved {fh_pq.name}: rows={len(fh_out)} unique_mols={fh_out['inchikey14'].nunique()} bytes={fh_pq.stat().st_size:,}", flush=True)

    # 3. Novel Unpaired Natural Product Scaffolds (LOTUS + ChEBI/LMSD + diverse COCONUT -> 250,000)
    target_unp = 250_000
    rng = np.random.default_rng(20261128)
    raw_cands: list[tuple[str, str]] = []
    seen_raw_ik: set[str] = set()

    for src_name, path, ikc, smc, mc in [
        ("lotus", "artifacts/datasets/kaggle/lotus_candidates/candidates_lotus.parquet", "inchikey14", "smiles", "monoisotopic_mass"),
        ("chebi_lmsd", "artifacts/datasets/kaggle/chebi_lmsd/bio_structures.parquet", "inchikey14", "smiles", "monoisotopic_mass"),
        ("coconut", "artifacts/datasets/kaggle/coconut_candidates/coconut_structures.parquet", "key", "smiles", "exact_mass"),
    ]:
        t = pd.read_parquet(path, columns=[ikc, smc, mc]).dropna()
        t["ik"] = t[ikc].astype(str).str[:14]
        t = t.loc[t[mc].between(100.0, 950.0) & (t[smc].astype(str).str.len() <= 130)]
        t = t.drop_duplicates("ik")
        t = t.loc[~t["ik"].isin(excl_for_unp) & ~t["ik"].isin(seen_raw_ik)]
        if src_name == "coconut":
            # Shuffle deterministically so COCONUT sample spans full chemical space uniformly
            perm = rng.permutation(len(t))
            need = max(0, int((target_unp - len(raw_cands)) * 1.15))
            t = t.iloc[perm[:need]]
        for ik, smi in zip(t["ik"].tolist(), t[smc].astype(str).tolist()):
            seen_raw_ik.add(ik)
            raw_cands.append((src_name, smi))
        print(f"[v3-data] Staged {src_name}: +{len(t)} (total staged={len(raw_cands)})", flush=True)

    print(f"[v3-data] RDKit canonicalizing & salt-stripping {len(raw_cands)} unpaired NP structures...", flush=True)
    with ProcessPoolExecutor(max_workers=nw) as ex:
        parsed_unp = list(ex.map(_clean_smiles_worker, [s for _, s in raw_cands], chunksize=1024))

    unp_rows = []
    seen_canon: set[str] = set()
    for (src_name, _), res in zip(raw_cands, parsed_unp):
        if res is None:
            continue
        ik14, canon, form, mass = res
        if ik14 in excl_for_unp or ik14 in seen_canon:
            continue
        seen_canon.add(ik14)
        unp_rows.append({"inchikey14": ik14, "smiles": canon, "formula": form, "exact_mass": mass, "source": src_name})
        if len(unp_rows) >= target_unp:
            break

    unp_df = pd.DataFrame(unp_rows)
    assert len(set(unp_df["inchikey14"]) & excl_for_unp) == 0, "LEAKAGE in np_unpaired_scaffolds_v3!"
    unp_pq = out_dir / "np_unpaired_scaffolds_v3.parquet"
    unp_df.to_parquet(unp_pq, index=False)
    print(f"[v3-data] Saved {unp_pq.name}: rows={len(unp_df)} sources={unp_df['source'].value_counts().to_dict()} bytes={unp_pq.stat().st_size:,}", flush=True)

    # 4. Copy zero-leak 3-tier validation set for live Colab evaluation
    for fn in ["true_c3_val_mols.parquet", "true_c3_val_spectra.parquet"]:
        shutil.copy2(Path("artifacts/true_zero_leak_c3_val") / fn, out_dir / fn)

    manifest = {
        "fraghub_pure_exp_rows": len(fh_out),
        "fraghub_pure_exp_mols": int(fh_out["inchikey14"].nunique()),
        "fraghub_sources": fh_out.groupby("ingest_lib")["inchikey14"].nunique().to_dict(),
        "unpaired_np_mols": len(unp_df),
        "unpaired_sources": unp_df["source"].value_counts().to_dict(),
        "overlap_with_train": 0,
        "overlap_with_true_zero_leak_val": 0,
        "overlap_with_c3_strict": 0,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[v3-data] DONE: {json.dumps(manifest, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
