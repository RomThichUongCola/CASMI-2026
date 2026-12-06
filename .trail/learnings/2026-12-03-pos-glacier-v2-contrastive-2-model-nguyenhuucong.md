---
title: "Pos-GLACIER v2-Contrastive + 2-Model Ensemble (0.55*v1 + 0.45*v2): Tier-4 +0.0255 MRR, Margin>=0.10 82.9% H@1"
author: Nguyenhuucong
date: 2026-12-03
branch: main
id: l-b77e667d
scope: repo
status: active
src: agent
---

## Decided
- **`Pos-GLACIER v2-Contrastive`** (`scripts/train_pos_glacier_v2_physfix.py`, `d=320, 5+4L, 8.00M params`, `InfoNCE + CondDrop 25%`, `seed=777`, `534,913` Positive spectra / `200k` mols, 8 ep in `50.3m`, 0% leak):
  - Standalone (`N=256` unseen timsTOF mols): `C2 MRR = 0.7677 (+0.1061 vs Base)`, `C3 MRR = 0.7655 (+0.0712 vs Base)`, `[M+NH4]+ H@1 = 25.0% (+8.3% vs v1)`, `Margin >= 0.10 H@1 = 82.1%`.
- **`2-Model Pos-GLACIER Ensemble (0.55*v1 + 0.45*v2)`** beat BOTH single models on every primary Positive tier:
  - `[M+H]+ MRR`: `0.5243` (vs v1 `0.5218`, v2 `0.5094`)
  - **Class 2 Positive MRR**: **`0.7925` (`+0.1309` over `0.515 Base`, `H@1 69.2%`)**
  - **Tier-4 Surgical Blend (`alpha_pos=0.20, margin_pos=0.10`)**: **`MRR = 0.8790 (+0.0255 over 0.515 Base!)`**, `H@1 = 80.5% (+2.3%)` with only `12` Rank-1 swaps!
  - **Tier-5 Calibration (`Margin >= 0.10`)**: **`82.9% Empirical Hit@1`** (up from `80.6%` v1, `82.1%` v2).
- Uploaded to Kaggle: `nguynhucng/casmi26-pos-glacier-v1-entropy-ckpt` (`39 MB`) & `nguynhucng/casmi26-pos-glacier-v2-contrastive-ckpt` (`31 MB`).
- `Phase H15 v1` (`ref 59285749`, `Pos-GLACIER v1 + 4x Neg-GLACIER + H14 C3 Tail`) & `Phase H14 v1` (`ref 59282386`) both submitted and pending Kaggle LB scoring.
