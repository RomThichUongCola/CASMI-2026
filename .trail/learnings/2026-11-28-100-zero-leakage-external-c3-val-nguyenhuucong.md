---
title: "100% Zero-Leakage External C3 Val (4,435 mols) confirms Spec2MolGen-v2-EMA: 25% unseen-scaffold sim60+ / 20% analog / 15% overall (N=64)"
author: Nguyenhuucong
date: 2026-11-28
branch: main
id: l-1d960852
scope: repo
status: active
src: agent
---

## Decided
- Built `artifacts/true_zero_leak_c3_val/` (`scripts/build_true_zero_leak_c3_val.py`): `4,435` 100% NIST-clean external molecules (`15,912` spectra: 3,716 Enveda-180 novel + 663 MassBank Open Nov + 56 MSnLib) with **0% `inchikey14` overlap** against ALL 275,810 molecules in `train.parquet` (0% encoder leak + 0% decoder leak even for `refit_full` models!), tagged with exact `murcko_in_train` (vs 126,081 train scaffolds) and exact `max_tanimoto_train`.
- Evaluated `Spec2MolGen-v2-EMA` (`scripts/eval_true_zero_leak_c3_denovo.py`, `artifacts/true_zero_leak_c3_val/v2_ema_zero_leak_eval.json`, `n=60 = 20/tier`, `N=64` ONLY, `T=0.70`, 0% candidate pool):
  - `tier_a_hard_unseen_scaffold` (`murcko_in_train=False, tanimoto<0.60`): `valid=88.1%, m10=48.9%, rec=0/20 (0.0%)` (hard frontier).
  - `tier_a2_unseen_scaffold_sim60p` (`murcko_in_train=False, tanimoto>=0.60`): **`formula rec=25.0% (5/20), MRR@25=0.09000`** | **`mass_only rec=10.0% (2/20), MRR@25=0.06667`** (genuinely inventing novel Murcko scaffolds absent from all 275K train mols!).
  - `tier_b_analog_known_scaffold` (`0%` in train): **`formula rec=20.0% (4/20), Top-1=10.0%, MRR@25=0.13056`** | **`mass_only rec=10.0% (2/20), MRR@25=0.07500`**.
  - **Overall 100% zero-leakage (`n=60, N=64`)**: **`formula 15.0% (9/60), MRR=0.07352`** | **`mass_only 6.67% (4/60), MRR=0.04722`**.

## Watch out
- Always use `artifacts/true_zero_leak_c3_val/` (stratified across `tier_a_hard`, `tier_a2_unseen_scaffold`, `tier_b_analog`) for any future `refit_full` scorer or generator evaluation.
