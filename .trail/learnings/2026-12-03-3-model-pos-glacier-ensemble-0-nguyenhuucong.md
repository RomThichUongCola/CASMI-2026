---
title: "3-Model Pos-GLACIER Ensemble (0.40*v1 + 0.30*v2 + 0.30*v3): Tier-4 +0.0266 MRR, Margin>=0.10 88.6% H@1"
author: Nguyenhuucong
date: 2026-12-03
branch: main
cost: { minutes: 5, tokens: 11918 }
id: l-d3f3b545
scope: repo
status: active
replaces: l-b77e667d
src: agent
---

## Decided
- **`Pos-GLACIER v3-Ext`** (`scripts/train_pos_glacier_v3_ext.py`, `d=384, 5+3L, 10.13M params`, `seed=999`, `663,452` Positive spectra across `250,351` mols + `MassBankHarmonized +11,866`, 10 ep in `80.1m`, 0% leak) is our **NEW BEST SINGLE POSITIVE MODEL**:
  - Standalone (`N=256` unseen timsTOF mols): `MRR = 0.5213 (H@3 58.2%)`, `[M+H]+ = 0.5268`, `[M+NH4]+ = 0.3500 (H@1 25.0%)`, `[M+Na]+ = 0.7727 (H@1 75.0%)`, Tier-4 Surgical Blend `0.8789 (+0.0254 over 0.515 Base)`.
- **`3-Model Pos-GLACIER Ensemble (0.40*v1 + 0.30*v2 + 0.30*v3)`** smashed EVERY single model across ALL 5 tiers:
  - Standalone Overall: **`MRR = 0.5237 | H@3 = 59.4%`** (`+4.3%` H@3 vs v1)
  - `[M+H]+ MRR`: **`0.5310`** | Class 2 Positive MRR: **`0.7939 (+0.1323 over 0.515 Base!)`**
  - **Tier-4 Surgical Blend (`alpha_pos=0.20, margin_pos=0.10`)**: **`MRR = 0.8801 (+0.0266 over 0.515 Base!)`**, `H@1 = 80.5% (+2.3%)`
  - **Tier-5 Calibration (`Margin >= 0.10`)**: **`88.6% Empirical Hit@1`** (`+8.0%` vs v1's `80.6%`!)
- Uploaded to Kaggle: `nguynhucng/casmi26-pos-glacier-v1-entropy-ckpt` (`39 MB`), `nguynhucng/casmi26-pos-glacier-v2-contrastive-ckpt` (`31 MB`), `nguynhucng/casmi26-pos-glacier-v3-ext-ckpt` (`39 MB`).
