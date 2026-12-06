---
title: Phase H9 Zero-Regression Physical Residual over 0.515 (Fix H5 LB Drop)
author: Nguyenhuucong
date: 2026-12-02
branch: main
id: l-9b9397c4
scope: repo
status: active
src: agent
---

## Decided
- Switched base notebook from `0.512` to `0.515` (`nguynhucng/casmi26-parent-spectrum-reranking`, `kaggle/ref_0515_parent_rerank/`).
- Replaced ML meta-ranker in `scripts/phase_h9_overlay.py` (`nguynhucng/casmi26-h9-0515-zero-reg-mol2spec`) with a zero-overfit 3-tier pure physical forward-MS2 residual:
  - Tier 1 (`mol_lib_max >= 0.85` OR `extlib_promo`): 100% locked.
  - Tier 2 (`0.70 <= mol_lib_max < 0.85`): Ranks 1..22 locked, strictly-additive Unbiased PubChem 100M tail at 23..25.
  - Tier 3 (`mol_lib_max < 0.70`): `sub_inv_rk + 0.18*(0.45*gl_z + 0.30*ice_z + 0.20*m2s_comb_z + 0.05*v7_cos_z)` on Pos, and `sub_inv_rk + 0.30*(0.65*m2s_comb_z + 0.25*m2s_frag_z + 0.10*v7_cos_z)` on Neg (`gl` NaN) + unanimous dual-forward promotion + Unbiased PubChem 100M tail 23..25.
- Clean 50/25/25: `0.63955 -> 0.65575 (+0.01620)` with **0 C1 Rank-1 changes** (`C1 +0.00250`, `C2 +0.03625 H=66`, `C3 +0.02356 H=48`, `NEG +0.0153 H=9`).

## Tried and ruled out
- Unlocking `mol_lib_max < 0.85` and replacing `0.512` Rank 1..3 with a meta-ranker trained on 203 unlocked offline molecules (`Phase H5`: OOF `0.668` -> LB `0.454`, `-0.058`) dropped LB because it discarded `library_max` in `[0.45, 0.85)` and `0.512/0.515`'s calibrated `aprior` (PubChem popularity/NP/LOTUS) and parent-spectrum signals.
