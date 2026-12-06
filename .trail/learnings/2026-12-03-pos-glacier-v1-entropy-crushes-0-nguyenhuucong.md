---
title: "Pos-GLACIER v1-Entropy CRUSHES 0.515 Base on Clean-Val Positive C2 (+15.4% H@1) and C3 (+9.5% H@1)"
author: Nguyenhuucong
date: 2026-12-03
branch: main
id: l-564ad692
scope: repo
status: active
src: agent
---

## Decided
- **`Pos-GLACIER v1-Entropy`** (`src/casmi/pos_glacier.py`, `scripts/train_pos_glacier_v1_entropy.py`, `d=384, 4+4L, 10.23M params`, 8 ep in `46.3m` on `493,541` Positive spectra / `180k` mols, 0% leak, `mean peak cov = 0.749`):
  - Val: `val_ent_sim = 0.7890 | val_cos50 = 0.8185` on `12,360` unseen molecule-disjoint Positive spectra.
  - **5-Tier Zero-Leak Positive Benchmark** (`scripts/eval_pos_generalization_suite.py`, `N=256` unseen timsTOF mols vs `0.515 Base`):
    - **Class 2 Positive (`n=52`)**: `Pos-GLACIER MRR = 0.7874 (H@1 69.2%)` vs `0.515 Base 0.6616 (H@1 53.8%)` -> **`+0.1258 MRR (+15.4% Hit@1)` standalone!**
    - **Class 3 Positive (`n=42`)**: `Pos-GLACIER MRR = 0.7741 (H@1 61.9%)` vs `0.515 Base 0.6943 (H@1 52.4%)` -> **`+0.0798 MRR (+9.5% Hit@1)` standalone!**
    - **`[M+Na]+` (`n=4`)**: `MRR = 0.7600 (H@1 75.0%)` vs `0.515 Base 0.6750 (50.0%)` (`+25.0% H@1`) thanks to `[Sub+Na]+` ion-shift physics!
    - **Tier 4 Surgical Blend (ALL 256 Pos mols)**: `alpha_pos = 0.20, margin_pos = 0.10` -> **`MRR = 0.8770 (+0.0236)`**, **`H@1 = 80.5% (+2.3%)`** with only `13` high-confidence Rank-1 swaps (`Margin >= 0.10` empirical `H@1 = 80.6%`!).
- Checkpoint: `/workspace/c2c3_dev/ckpts/pos_glacier_v1/pos_glacier_v1_entropy_ema.pt` (~39 MB).

## Watch out
- Always add `+ 1e-6` before `.sqrt()` and `.pow(0.25)` in `train_pos_glacier_v1_entropy.py` (`d/dx x^0.25 = inf` at `x=0` on padded fragment channels causes instant Ep-1 NaN otherwise).
- `collision_energy_ev` in `train.parquet` contains ramp-CE lists/arrays on some Positive rows; must parse via `_parse_ce()`.
- Never use `alpha_pos >= 0.35` without Stage-1 `>=0.85` lock (it degrades Class 1 library hits); keep `Stage-1 >= 0.85` locked + `alpha_pos = 0.20, margin_pos = 0.10`.
