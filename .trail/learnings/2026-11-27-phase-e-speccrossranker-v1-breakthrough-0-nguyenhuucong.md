---
title: Phase E SpecCrossRanker-v1 breakthrough (0.703/0.751/0.784) + Phase D1 0.487 Stage 4 root-cause hunt
author: Nguyenhuucong
date: 2026-11-27
branch: main
id: l-988e2ac2
scope: repo
status: active
src: agent
---

## Decided
- `SpecCrossRanker-v1` (Phase E: Hard-Isomer Peak<->Substructure Cross-Attention + Bidirectional MaxSim, warm-started from `v3.5` + `SpecMolGNN-v1`, 16ep TPU V5E1 `best=0.48430`, SHA256 `eec90aeecdb962b34200adabecfaddb5e5aa89c3c329baaee907886d2dae3464`) achieved a massive leak-free breakthrough (`artifacts/phase_a/speccrossranker_v1_ensemble_leakfree.json`):
  - Standalone `xrank_full`: Bench A `0.68760` (beats the entire 4-model D1 ensemble alone! `+0.0643` over `sgn_v35`), Bench B `0.69477`, Bench C `0.72643`.
  - 6-model `stage4_e_15_15_25_15_10_20`: Bench A **`0.70271`** (`+0.0079` vs D2, `+0.0269` vs C1), Bench B **`0.75098`** (`+0.0087` vs D2, `+0.0246` vs C1), Bench C **`0.78363`** (`+0.0095` vs C1), Mean `0.74577`.
- CRITICAL BUG DISCOVERY:
  - Phase C1 (`58938608 = 0.509`) had `_t_.is_available()` (AttributeError) -> silently fell back to unmodified `0.5*v1 + 0.5*v80`!
  - Phase D1 (`58971865`) fixed `_t_.cuda.is_available()` so Stage 4 ran for the first time -> scored **`0.487`** (`-0.022` vs `0.509`), matching Phase B2 (`58915687 = 0.489`, `-0.020`, `x1full` in Stage 4).
  - Because `COMMIT_MODE = 'fast'` skipped Cell 9 `else:` on interactive smoke runs, Cell 9 Stage 4 patches were never observed on Kaggle before hidden rerun.
  - Run a 0-quota `COMMIT_MODE = 'smoke'` diagnostic on Kaggle T4 before submitting Phase E to capture exact Cell 9–25 behavior, score stats, and downstream stage statuses.

## Watch out
- NEVER submit another Stage 4 modification until `COMMIT_MODE = 'smoke'` explains why BOTH `Phase B2 (x1full -> 0.489)` and `Phase D1 (sgn235 -> 0.487)` dropped `-0.020 / -0.022` vs `0.509` despite beating `v1+v80` by `+0.07` to `+0.14` on leak-free benchmarks.
