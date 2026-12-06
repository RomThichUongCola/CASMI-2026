---
title: SpecGraphNet-v3.5 32ep TPU + 5-model leak-free benchmark
author: Nguyenhuucong
date: 2026-11-26
branch: main
id: l-5db94eb6
scope: repo
status: active
src: agent
---

## Decided
- `SpecGraphNet-v3.5` (`artifacts/specgraphnet_v35/specgraphnet_v35_fold0.pt`, 32 epochs on Colab TPU `V5E1`, `B=256 ckpt=False lr=6e-4`, SHA256 `ad378853...`) strictly dominates `SpecGraphNet-v3` on every leak-free benchmark (`scripts/bench_sgn_v35_ensemble_leakfree.py`, `artifacts/phase_a/sgn_v35_ensemble_leakfree.json`):
  - Standalone `sgn_v35_cos` vs `sgn_v3_cos`: Bench A `0.62329` vs `0.61497` (`+0.0083`), Bench B `0.66975` vs `0.63060` (`+0.0392`), Bench C `0.72132` vs `0.69500` (`+0.0263`).
- Replacing `sgn_v3` with `sgn_v35` in the Stage 4 4-model ensemble (`0.20*v1 + 0.20*v80 + 0.35*sgn2_cos + 0.25*sgn35_cos`) beats Phase C1 (`0.20*v1 + 0.20*v80 + 0.35*sgn2_cos + 0.25*sgn3_cos`) on all 3 benchmarks:
  - Bench A: `0.68495` vs `0.67581` (`+0.0091`)
  - Bench B: `0.73741` vs `0.72641` (`+0.0110`)
  - Bench C: `0.78084` vs `0.77416` (`+0.0067`)
- Use `0.20*v1 + 0.20*v80 + 0.35*sgn2_cos + 0.25*sgn35_cos` + Exact VT for the next Kaggle submission, and proceed to Phase D2 (`SpecMolGNN-v1`) for architectural diversity.
