---
title: "Phase E LB results: E1=0.498, E2=0.494 (vs 0.509) — Stage-4 replacement ALWAYS hurts downstream 12-stage calibration; pivot strictly to Stage-5 Post-VT with re…"
author: Nguyenhuucong
date: 2026-11-27
branch: main
id: l-ec4184a2
scope: repo
status: active
src: agent
---

## Decided
- Phase E Kaggle LB results (100% NIST-clean):
  - **Phase E1 (`58995212`)**: Gated (`lib<0.78`) `30v1+30v80+40xrank_fold0` -> **`0.498`** (`+0.011` over D1 `0.487`, `-0.011` vs `0.509`).
  - **Phase E2 (`58995214`)**: Gated (`lib<0.78`) `15v1+15v80+25sgn2+15sgn35+10gnn+20xrank_fold0` -> **`0.494`** (`+0.011` over D2 `0.483`, `-0.015` vs `0.509`).
- Complete monotonic law across 6 Stage-4 submissions:
  - `C1 (0% Stage-4 replaced)`: `0.509`
  - `E1 (gated, 40% replaced)`: `0.498` (`-0.011`)
  - `E2 (gated, 70% replaced)`: `0.494` (`-0.015`)
  - `B2 (ungated, 50% replaced)`: `0.489` (`-0.020`)
  - `D1 (ungated, 60% replaced)`: `0.487` (`-0.022`)
  - `D2 (ungated, 65% replaced)`: `0.483` (`-0.026`)
- **Rule**: STOP modifying Stage-4 `neural_score` inside Cell 9 of `0.509`. Every downstream stage (`PARALLAX/MERGE/V8/NNET/APEX/FR3-25/APRIOR/UNIQ/NPX/E180X/VT`) was calibrated specifically to `0.5*z(v1)+0.5*z(v80)`, AND `lib<0.78` still contains cross-instrument Class-1 molecules exposed to `fold0` blind spots.
- **Next submission (`Phase F1`, `scripts/build_phase_f_post_vt_rerank.py`)**: Keep Stage 4 -> Exact VT **100% untouched (`0.509`)**, and apply **Stage-5 Post-VT Top-25 RRF** with **`SpecCrossRanker-v1-full` (`100% refit_full`)** (`lock_top1=True` for `lib>=0.78`, `full25` for `lib<0.78`).

## Tried and ruled out
- Replacing Stage-4 `neural_score` with any `fold0` ensemble (even gated at `lib<0.78`) degrades Kaggle LB monotonically with the fraction of `v1+v80` replaced.
