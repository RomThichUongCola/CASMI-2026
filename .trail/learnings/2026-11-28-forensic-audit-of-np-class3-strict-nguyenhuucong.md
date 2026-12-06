---
title: "Forensic audit of np_class3_strict: 59.4% Murcko overlap with full train.parquet + refit_full encoder leak"
author: Nguyenhuucong
date: 2026-11-28
branch: main
id: l-200c0a86
scope: repo
status: active
src: agent
---

## Decided
- Forensic audit of `artifacts/np_benchmark/np_class3_strict_mols.parquet` against all 275,810 unique `inchikey14` in `data/raw/train.parquet`:
  1. `C3 in train.parquet = 500/500`. While `Spec2MolGen-v1` (`fold0` encoder + decoder excluded C3) had 0% `inchikey14` leak, **`Spec2MolGen-v2-EMA` used `speccrossranker_v1_full.pt` (`refit_full=True`)**, which DID see `np_class3_strict` spectra/FPs — so `v2-EMA`'s `15.62%` on `np_class3_strict` has encoder-side leakage!
  2. `np_class3_strict` was scaffold-split ONLY within `np_universe` (26.7K), NOT across all 275.8K `train.parquet`: **57/96 (59.4%) share an exact Murcko scaffold with `train.parquet`** (`median max-Tanimoto = 0.689`, `29.2% >= 0.80`, `4.2% == 1.0`).
  3. **`Bench A` (`data/external/msnlib/msnlib_ms2.parquet`, `n=56` absent from `train.parquet`)** has **0% encoder + 0% decoder leak** even for `refit_full` models, lower `median max-Tanimoto = 0.605` (`46.5% < 0.60`), and `28/56` true Murcko-scaffold-disjoint molecules.

## Watch out
- NEVER trust `np_class3_strict` numbers for any model using `refit_full` (`SpecCrossRanker-v1-full` or `Spec2MolGen-v2`) without cross-checking on 100% external unseen molecules (`Bench A` / unseen MSnLib / unseen GNPS) and stratifying by `Murcko_overlap == 0` & `Max_Tanimoto < 0.6`.
