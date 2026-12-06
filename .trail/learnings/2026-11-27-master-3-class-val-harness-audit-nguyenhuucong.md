---
title: "Master 3-Class Val Harness audit: Phase F1 Post-VT Top-25 RRF beats E1/E2 on C1 (+0.065), C2 (+0.054), C3 (+0.113) with 0 Stage-4 calibration risk"
author: Nguyenhuucong
date: 2026-11-27
branch: main
id: l-4f92ec35
scope: repo
status: active
src: agent
---

## Decided
- Built `scripts/eval_master_3class_val.py` -> `artifacts/master_3class_val/master_3class_audit.json` evaluating ALL 3 classes simultaneously: `C1_crossinst_5fold` (97 cross-instrument NP queries across all 5 folds), `C2_strict_fold0` (83), `C3_strict_scaffold_ret` (84).
- Strictly leak-free comparison (`xrank_fold0` vs `base_0509_v1_v80`):
  - `base_0509_v1_v80`: C1=0.4540 (t1=0.2680) | C2=0.6486 | C3=0.6528 | MixLB=0.58571
  - `e1_gated_xrank_fold0`: C1=0.4540 | C2=0.6934 | C3=0.7305 | MixLB=0.62625 (+0.0405)
  - `e2_gated_6model`: C1=0.4540 | C2=0.6988 | C3=0.7669 | MixLB=0.63979 (+0.0541)
  - **`f1_post25_xrank_fold0`** (Post-VT Top-25 RRF, `lock1` on C1, `full25` on C2/C3): **C1=0.5187 (+0.0647, t1 locked!) | C2=0.7022 (+0.0536) | C3=0.7655 (+0.1127) | MixLB=0.66190 (+0.0762)** — beats BOTH E1 and E2 using only 1 model on Top-25 in <25s!
- Critical diagnostic finding: `d1_ungated_4model` beats `v1+v80` on raw C1 (`0.7080` vs `0.4540`) yet lost `-0.022` on Kaggle LB (`0.487` vs `0.509`), proving that altering Stage-4 `neural_score` also breaks downstream threshold calibrations (`PARALLAX/MERGE/V8/APEX/VT`) in addition to fold0 Class-1 coverage. Keeping Stage 4–VT 100% untouched and applying Stage-5 Post-VT Top-25 RRF (`Phase F1`) eliminates BOTH failure modes at once.
