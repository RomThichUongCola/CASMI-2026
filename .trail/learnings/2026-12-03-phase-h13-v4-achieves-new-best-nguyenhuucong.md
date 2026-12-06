---
title: Phase H13 v4 achieves NEW BEST Kaggle LB 0.516 (+0.001 over 0.515 base)
author: Nguyenhuucong
date: 2026-12-03
branch: main
id: l-9ea7c060
scope: repo
status: active
src: agent
---

## Decided
- **`Phase H13 v4` (`ref 59264101`, `scripts/phase_h13_overlay.py`, `scripts/build_phase_h13_notebook.py`)** scored **`0.516`** on Kaggle Public LB (NEW BEST, beating `0.515` base `59211735` by `+0.001`, `H11 0.512` by `+0.004`, and `H12 0.506` by `+0.010`!).
- Confirmed winning formula on `0.515`: `PosLk3` (100% LOCK Positive Ranks 1..3, `alpha_pos=0.10`) + **4-Model `Neg-GLACIER` Ensemble** (`0.20*v1 + 0.25*v2 + 0.35*v3 + 0.20*v4`) at calibrated `alpha_neg=0.35` + **High-Confidence Margin Gate** (`Δs >= 0.10`, `81.8%` Hit@1) on Negative Rank 1.
- All subsequent phases (`Phase H14+`) MUST build strictly on top of **`Phase H13 v4 (LB 0.516)`** (`run_phase_h13_overlay`) with zero regression on Ranks 1..15.
