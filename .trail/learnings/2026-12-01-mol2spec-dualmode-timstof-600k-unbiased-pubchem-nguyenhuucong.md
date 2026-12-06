---
title: Mol2Spec-DualMode-timsTOF-600k + Unbiased PubChem 100M Wide Recall (Phase H8)
author: Nguyenhuucong
date: 2026-12-01
branch: main
id: l-f0e3d6ec
scope: repo
status: active
src: agent
---

## Decided
- Built and trained `Mol2Spec-DualMode-timsTOF-600k` (`src/casmi/mol2spec.py`, `scripts/train_mol2spec_dualmode.py`), a 51.25M-param 4-block FiLM-SwiGLU ResNet predicting 0.1 Da dual heads (10,000 fragment m/z bins + 6,000 neutral-loss bins) for BOTH Positive (70% timsTOF) and Negative Mode (`[M-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`, 55% timsTOF), uploaded to `nguynhucng/casmi26-mol2spec-dualmode-timstof-ckpt`.
- Integrated into `Phase H8` (`scripts/phase_h8_overlay.py`, `nguynhucng/casmi26-h8-0512-mol2spec-dualmode`):
  - Adds `m2s_comb_z` and `m2s_comb_gap` cleanly into the compact `Phase H6` 3-model ensemble (5-fold OOF `0.67295 -> 0.67528` rerank-only, `C3: 0.37908 -> 0.39291`).
  - Uses `Mol2Spec-DualMode` to score Unbiased PubChem 100M ±0.5ppm Wide Recall (`Top-250 NP+PubMed Popularity + Top-150 Tanimoto`, `canonicalize_tautomer=False`, 64,676 cands in 21.5s!) -> Top-4 -> GLACIER forward verification + strictly-additive tail, pushing Clean 50/25/25 5-fold OOF to **0.67663** (`+0.03708` vs `0.512`; `C1 = 0.92883`, `C2 = 0.45515 (Hit@25 = 66, +8)`, `C3 = 0.39373 (Hit@25 = 49, +3)`).

## Tried and ruled out
- Dumping 59 raw z/gap/rr/is1 features across 14 models into the 203-molecule unlocked set caused collinearity and dropped C2 (`0.455 -> 0.426`); keeping the compact 16-feature PLR/MLP + 25-feature HGB split preserved full C2 gain while lifting C3 to `0.39373`.
- Training a separate No-GL/ICE reranker for Negative Mode molecules hurt slightly (`0.6706 -> 0.6695`) compared to keeping `m2s_comb_z/gap` + `fwd3_z` inside the unified compact ensemble.

## Watch out
- Inside `torch.autocast("cuda", dtype=torch.bfloat16)`, `pf @ qf` downcasts to bf16; call `.float().cpu().numpy()` on the result before converting to numpy.
- `featurize_molecule_v3(smi, canonicalize_tautomer=False)` is 3x faster (16.1s for 62k SMILES on 14 CPUs) and returns a dict (`fp_r2_u8`, `fp_r3_pack`, `fp_ap_pack`, `maccs_desc_fp16`).
- When updating `casmi26-h2-posiso-runtime` with `--dir-mode zip`, delete any pre-existing `casmi.zip` after `--unzip` so Kaggle does not reject duplicate `casmi.zip` with 400 Bad Request.
