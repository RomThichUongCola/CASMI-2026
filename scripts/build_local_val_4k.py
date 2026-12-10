#!/usr/bin/env python3
"""Build a 4,000-molecule, 100% timsTOF, 10-adduct, 5-fold OOF Full-Pipeline Local Validation Set.

Outputs (`--out-dir`, default `/workspace/local_val_4k`):
  - test.parquet           (exact Kaggle test.parquet schema, 4,000 mols, all 10 adducts)
  - ground_truth.parquet   (exact offline_pipeline_val schema + fold + polarity_bucket + adducts)
  - manifest.json          (class, polarity, adduct, fold, and leak audit counts)
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

POS_ADDUCTS = (
    "[M+H]+",
    "[M+Na]+",
    "[M+NH4]+",
    "[M+K]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
)
NEG_ADDUCTS = (
    "[M-H]-",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
    "[M+C2H4O2-H]-",
)
ALL_10_ADDUCTS = POS_ADDUCTS + NEG_ADDUCTS


def _mol_props_worker(batch: list[tuple[str, str]]) -> dict[str, tuple[str, str, float, str]]:
    out = {}
    for ik14, smi in batch:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        try:
            Chem.RemoveStereochemistry(m)
            can = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
            form = rdMolDescriptors.CalcMolFormula(m)
            mass = float(Descriptors.ExactMolWt(m))
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
            out[ik14] = (can, form, mass, scaf)
        except Exception:
            continue
    return out


def _parse_ce(v) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float, np.floating, np.integer)):
        fv = float(v)
        return fv if np.isfinite(fv) and fv > 0.0 else None
    arr = np.asarray(v, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    return float(arr.mean()) if len(arr) > 0 else None


def _load_spectra(parquet_path: str, allowed_adducts: tuple[str, ...], exclude_iks: set[str]):
    cols = [
        "ingest_lib", "normalized_smiles", "inchikey14", "molecular_formula",
        "ionization_mode", "instrument_type", "adduct", "precursor_mz",
        "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity",
        "collision_energy_ev", "collision_energy_orig", "collision_energy_orig_units",
    ]
    t0 = time.time()
    pf = pq.ParquetFile(parquet_path)
    by_ik: dict[str, list[dict]] = {}
    smi_by_ik: dict[str, str] = {}
    lib_by_ik: dict[str, str] = {}
    allowed_set = set(allowed_adducts)
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        df = df[df["adduct"].isin(allowed_set) & (~df["inchikey14"].isin(exclude_iks))]
        for r in df.itertuples(index=False):
            mzs = np.asarray(r.ms2_mzs, dtype=np.float64)
            its = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
            if len(mzs) < 3:
                continue
            ce = _parse_ce(r.collision_energy_ev)
            if ce is None or ce > 100.0:
                continue
            ik = str(r.inchikey14)[:14]
            if not ik or not r.normalized_smiles:
                continue
            smi_by_ik.setdefault(ik, str(r.normalized_smiles))
            lib_by_ik.setdefault(ik, str(r.ingest_lib))
            lst = by_ik.setdefault(ik, [])
            if len(lst) < 12:  # keep cap per ik during indexing
                lst.append({
                    "ms2_mzs": mzs,
                    "ms2_normalized_intensities": its,
                    "base_peak_intensity": float(r.base_peak_intensity) if np.isfinite(r.base_peak_intensity) else 1.0,
                    "adduct": str(r.adduct),
                    "ionization_mode": str(r.ionization_mode),
                    "instrument_type": str(r.instrument_type),
                    "precursor_mz": float(r.precursor_mz),
                    "collision_energy_orig": str(r.collision_energy_orig or ""),
                    "collision_energy_ev": float(ce),
                    "collision_energy_orig_units": str(r.collision_energy_orig_units or "eV"),
                })
    print(f"Loaded {parquet_path}: {len(by_ik)} unique ik14 in {time.time()-t0:.1f}s", flush=True)
    return by_ik, smi_by_ik, lib_by_ik


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mols", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--out-dir", type=str, default="/workspace/local_val_4k")
    args = ap.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exclude 400 clean-val ik14s
    clean_gt = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/ground_truth.parquet")
    clean_iks = set(clean_gt["inchikey14"].astype(str).str[:14])
    print(f"Excluding {len(clean_iks)} clean-val ik14s", flush=True)

    # 2. Load Pos & Neg timsTOF spectra
    pos_by_ik, pos_smi, pos_lib = _load_spectra("/workspace/fiora_train/train_pos.parquet", POS_ADDUCTS, clean_iks)
    neg_by_ik, neg_smi, neg_lib = _load_spectra("/workspace/fiora_train/train_neg.parquet", NEG_ADDUCTS, clean_iks)

    all_iks = sorted(set(pos_by_ik) | set(neg_by_ik))
    print(f"Total unique ik14s: {len(all_iks)} (Pos={len(pos_by_ik)}, Neg={len(neg_by_ik)}, Dual={len(set(pos_by_ik) & set(neg_by_ik))})", flush=True)

    # 3. Reference membership: ExtLib & PubChem 100M
    extlib_iks = set(Path("/workspace/all_extlib_ik14.txt").read_text().split())
    pc_arr = np.load("/kaggle/input/casmi26-pubchem-popularity-prior/pc_ik14.npy", mmap_mode="r")
    pc_iks = {bytes(x).decode("ascii", errors="ignore").strip()[:14] for x in pc_arr}
    print(f"Loaded extlib={len(extlib_iks)}, pc_100m={len(pc_iks)} in {time.time()-t0:.1f}s", flush=True)

    # 4. Identify rare-adduct pools first so we guarantee all 10 adducts!
    ik_adducts = {}
    for ik in all_iks:
        ads = set()
        for sp in pos_by_ik.get(ik, []): ads.add(sp["adduct"])
        for sp in neg_by_ik.get(ik, []): ads.add(sp["adduct"])
        ik_adducts[ik] = ads

    # Priority rare quotas (ensuring all 10 adducts are well represented)
    rare_quotas = {
        "[M-2H2O+H]+": 999,   # all available (~7)
        "[M-H2O+H]+": 999,    # all available (~22)
        "[M+C2H4O2-H]-": 120,
        "[M+K]+": 220,
        "[M+Cl]-": 260,
        "[M+NH4]+": 400,
        "[M+CH2O2-H]-": 350,
        "[M+Na]+": 350,
    }

    selected_iks: list[str] = []
    used: set[str] = set()

    # Deterministic fold helper
    def get_fold(ik: str) -> int:
        return zlib.crc32(ik.encode("ascii")) % 5

    # Pick rare adduct molecules first (balanced across 5 folds where possible)
    for add, q in rare_quotas.items():
        cands = [ik for ik in all_iks if ik not in used and add in ik_adducts[ik]]
        rng.shuffle(cands)
        by_f = {f: [ik for ik in cands if get_fold(ik) == f] for f in range(5)}
        picked = []
        idx = 0
        while len(picked) < q:
            added_any = False
            for f in range(5):
                if idx < len(by_f[f]) and len(picked) < q:
                    picked.append(by_f[f][idx])
                    added_any = True
            if not added_any:
                break
            idx += 1
        for ik in picked:
            used.add(ik)
            selected_iks.append(ik)
        print(f"Rare adduct {add:16s}: avail={len(cands):5d} picked={len(picked):4d}", flush=True)

    # Target polarity totals: 69% Pos-only (2760), 24.25% Dual (970), 6.75% Neg-only (270)
    target_pol = {"Pos": int(round(0.69 * args.n_mols)), "Dual": int(round(0.2425 * args.n_mols)), "Neg": args.n_mols}
    target_pol["Neg"] = args.n_mols - target_pol["Pos"] - target_pol["Dual"]

    def get_pol(ik: str) -> str:
        hp = ik in pos_by_ik
        hn = ik in neg_by_ik
        if hp and hn: return "Dual"
        return "Pos" if hp else "Neg"

    cur_pol = {"Pos": 0, "Dual": 0, "Neg": 0}
    for ik in selected_iks:
        cur_pol[get_pol(ik)] += 1
    print(f"After rare quotas pol counts: {cur_pol}, target: {target_pol}", flush=True)

    # Fill remaining Pos, Dual, Neg balanced across 5 folds and favoring not-in-pc / in-pc diversity for C1/C2/C3
    for ptype in ("Dual", "Neg", "Pos"):
        need = max(0, target_pol[ptype] - cur_pol[ptype])
        if need == 0:
            continue
        pool = [ik for ik in all_iks if ik not in used and get_pol(ik) == ptype]
        rng.shuffle(pool)
        # Prioritize keeping some non-PubChem candidates for C3_pure_denovo
        non_pc = [ik for ik in pool if ik not in pc_iks]
        in_pc = [ik for ik in pool if ik in pc_iks]
        ordered = non_pc[: max(need // 4, 0)] + in_pc + non_pc[max(need // 4, 0) :]
        by_f = {f: [ik for ik in ordered if get_fold(ik) == f] for f in range(5)}
        picked = []
        idx = 0
        while len(picked) < need:
            added_any = False
            for f in range(5):
                if idx < len(by_f[f]) and len(picked) < need:
                    picked.append(by_f[f][idx])
                    added_any = True
            if not added_any:
                break
            idx += 1
        for ik in picked:
            used.add(ik)
            selected_iks.append(ik)
        cur_pol[ptype] += len(picked)

    selected_iks = selected_iks[: args.n_mols]
    print(f"Final selected mols={len(selected_iks)}, pol={cur_pol}", flush=True)

    # 5. Compute RDKit props + Murcko scaffold in parallel across workers
    pairs = [(ik, pos_smi.get(ik) or neg_smi[ik]) for ik in selected_iks]
    chunks = [pairs[i :: args.workers] for i in range(args.workers)]
    props = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_mol_props_worker, chunks):
            props.update(res)
    selected_iks = [ik for ik in selected_iks if ik in props]
    print(f"Valid RDKit props for {len(selected_iks)} mols in {time.time()-t0:.1f}s", flush=True)

    # 6. Assign C1 (50%), C2 (25%), C3 (25%) per fold
    # C3 prefers not-in-PC first, then unseen Murcko scaffold; C2 requires in-PC; C1 gets rest
    c1_iks, c2_iks, c3_iks = set(), set(), set()
    c1_scafs = set()
    by_fold = {f: [ik for ik in selected_iks if get_fold(ik) == f] for f in range(5)}
    for f, f_iks in by_fold.items():
        n_f = len(f_iks)
        n_c3 = n_f // 4
        n_c2 = n_f // 4
        # Sort for C3: not in PC first
        not_pc = [ik for ik in f_iks if ik not in pc_iks]
        in_pc_not_ext = [ik for ik in f_iks if ik in pc_iks and ik not in extlib_iks]
        rest = [ik for ik in f_iks if ik not in set(not_pc) and ik not in set(in_pc_not_ext)]
        # Pick C3
        c3_pick = (not_pc + in_pc_not_ext + rest)[:n_c3]
        c3_set = set(c3_pick)
        c3_iks.update(c3_set)
        # Pick C2 from remaining in-PC
        rem_pc = [ik for ik in f_iks if ik not in c3_set and ik in pc_iks]
        rem_other = [ik for ik in f_iks if ik not in c3_set and ik not in pc_iks]
        c2_pick = (rem_pc + rem_other)[:n_c2]
        c2_set = set(c2_pick)
        c2_iks.update(c2_set)
        # Rest -> C1
        for ik in f_iks:
            if ik not in c3_set and ik not in c2_set:
                c1_iks.add(ik)
                c1_scafs.add(props[ik][3])

    # 7. Build test.parquet + ground_truth.parquet rows
    test_rows, gt_rows = [], []
    spec_counter = 0
    adduct_spec_counts = {a: 0 for a in ALL_10_ADDUCTS}
    adduct_mol_counts = {a: 0 for a in ALL_10_ADDUCTS}

    for idx, ik in enumerate(selected_iks, 1):
        cls = "C1" if ik in c1_iks else ("C2" if ik in c2_iks else "C3")
        mid = f"lv4k_{cls.lower()}_{idx:04d}"
        can_smi, form, mass, scaf = props[ik]
        in_pc = ik in pc_iks
        in_ext = ik in extlib_iks
        if cls == "C1":
            subc = "c1_stage7_extlib" if in_ext else "c1_stage1_train"
        elif cls == "C2":
            subc = "c2_zero_leak_pubchem"
        else:
            subc = "c3_pure_denovo_not_in_pc" if not in_pc else "c3_unseen_scaffold_in_pc"

        # Select up to 4 spectra per mol, prioritizing rare adducts & Dual coverage (Pos + Neg)
        sps = []
        p_list = pos_by_ik.get(ik, [])
        n_list = neg_by_ik.get(ik, [])
        # Put rare adducts first
        rare_order = {a: i for i, a in enumerate(["[M-2H2O+H]+", "[M-H2O+H]+", "[M+C2H4O2-H]-", "[M+K]+", "[M+Cl]-", "[M+NH4]+", "[M+CH2O2-H]-", "[M+Na]+", "[M-H]-", "[M+H]+"])}
        p_sorted = sorted(p_list, key=lambda s: (rare_order.get(s["adduct"], 99), s["collision_energy_ev"]))
        n_sorted = sorted(n_list, key=lambda s: (rare_order.get(s["adduct"], 99), s["collision_energy_ev"]))
        if p_sorted and n_sorted:
            sps.extend(p_sorted[:2])
            sps.extend(n_sorted[:2])
        elif p_sorted:
            # Ensure distinct adducts first
            seen_a, used_i = set(), set()
            for ii, sp in enumerate(p_sorted):
                if sp["adduct"] not in seen_a:
                    sps.append(sp); seen_a.add(sp["adduct"]); used_i.add(ii)
                if len(sps) >= 4: break
            for ii, sp in enumerate(p_sorted):
                if len(sps) >= 4: break
                if ii not in used_i: sps.append(sp); used_i.add(ii)
        else:
            seen_a, used_i = set(), set()
            for ii, sp in enumerate(n_sorted):
                if sp["adduct"] not in seen_a:
                    sps.append(sp); seen_a.add(sp["adduct"]); used_i.add(ii)
                if len(sps) >= 4: break
            for ii, sp in enumerate(n_sorted):
                if len(sps) >= 4: break
                if ii not in used_i: sps.append(sp); used_i.add(ii)

        mol_ads = set()
        for sp in sps:
            spec_counter += 1
            ad = sp["adduct"]
            mol_ads.add(ad)
            if ad in adduct_spec_counts:
                adduct_spec_counts[ad] += 1
            test_rows.append({
                "molecule_id": mid,
                "spectrum_id": f"{mid}_sp{spec_counter:05d}",
                "ms2_mzs": sp["ms2_mzs"],
                "ms2_normalized_intensities": sp["ms2_normalized_intensities"],
                "base_peak_intensity": sp["base_peak_intensity"],
                "adduct": ad,
                "ionization_mode": sp["ionization_mode"],
                "instrument_type": sp["instrument_type"],
                "precursor_mz": sp["precursor_mz"],
                "collision_energy_orig": sp["collision_energy_orig"],
                "collision_energy_ev": sp["collision_energy_ev"],
                "collision_energy_orig_units": sp["collision_energy_orig_units"],
            })
        for ad in mol_ads:
            if ad in adduct_mol_counts:
                adduct_mol_counts[ad] += 1

        gt_rows.append({
            "molecule_id": mid,
            "class_label": cls,
            "subclass": subc,
            "inchikey14": ik,
            "smiles": can_smi,
            "formula": form,
            "exact_mass": mass,
            "source": pos_lib.get(ik) or neg_lib.get(ik, "enveda-180"),
            "tier": cls,
            "murcko_scaffold": scaf,
            "in_train": (cls == "C1"),
            "in_extlib": in_ext and (cls == "C1"),
            "in_pubchem_100m": in_pc,
            "fold": get_fold(ik),
            "polarity_bucket": get_pol(ik),
            "adducts": ";".join(sorted(mol_ads)),
        })

    test_df = pd.DataFrame(test_rows)
    gt_df = pd.DataFrame(gt_rows)
    test_df.to_parquet(out_dir / "test.parquet", index=False)
    gt_df.to_parquet(out_dir / "ground_truth.parquet", index=False)

    manifest = {
        "n_mols": len(gt_df),
        "n_spectra": len(test_df),
        "class_counts": gt_df["class_label"].value_counts().to_dict(),
        "subclass_counts": gt_df["subclass"].value_counts().to_dict(),
        "polarity_counts": gt_df["polarity_bucket"].value_counts().to_dict(),
        "fold_counts": {str(k): int(v) for k, v in gt_df["fold"].value_counts().sort_index().items()},
        "adduct_spec_counts": adduct_spec_counts,
        "adduct_mol_counts": adduct_mol_counts,
        "clean_val_overlap": len(set(gt_df["inchikey14"]) & clean_iks),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("=== LocalVal-4K BUILT ===", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
