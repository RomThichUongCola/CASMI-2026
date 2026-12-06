---
title: SpecGraphNet-v3 40ep L4 + Leak-Free SGN-v2+v3 Ensemble Synergy
author: Nguyenhuucong
date: 2026-11-26
branch: main
id: l-0b6d7853
scope: repo
status: active
src: agent
---

## Decided
- `SpecGraphNet-v3` 40-epoch training on Colab L4 (`casmi-l4`) achieved `best_score=0.434065` (`ema_c2=0.40130`, `ema_c3=0.46683`, `SHA256=eda155baf18452abd008bdbc3665018a550c94896bc4c2b44f2f3c0c28d4817c`), published to `nguynhucng/casmi26-specgraphnet-v3-ckpt`.
- Pure-cosine ensemble `v1+v80+sgn_v2_cos+sgn_v3_cos (0.20/0.20/0.35/0.25)` outperformed `0.509` Stage 4 (`v1+v80`) across ALL 3 leak-free benchmarks (`artifacts/phase_a/sgn_v23_ensemble_leakfree.json`):
  - Bench A (45 unseen msnlib): `0.64116` -> **`0.68472`** (`+0.0436`, beating both `v2` and `v3` individually).
  - Bench B (173 C2 fold0): `0.63945` -> **`0.74358`** (`+0.1041`).
  - Bench C (135 C3 disjoint): `0.69380` -> **`0.77946`** (`+0.0857`).
- In VT (`VT_base = v1+v80+bg2+x1`), adding pure-cosine `sgn_v2_cos + sgn_v3_cos` boosted ALL 3 benchmarks (`+0.0040 / +0.0256 / +0.0257`: `0.67457 / 0.77720 / 0.77266`).
- Deployed Phase C 3-arm suite (`scripts/build_phase_c_sgnv3_suite.py`) using `src/casmi/sgn_v2_infer.py` (`score_mol_sgn_v2`, pure cosine, `recs[:12]`) + `src/casmi/sgn_v3_infer.py` (`score_mol_sgn_v3`, pure cosine, `recs[:6]`), with total VT neural weight strictly preserved at `0.500` (`0.0625*bg2 + 0.1875*x1 + 0.150*sgn2 + 0.100*sgn3`).

## Watch out
- Always use lazy-populating `mol_cache` lookup (`if smi not in mol_cache: mol_cache[smi] = ...`) in `score_mol_sgn_v2` and `score_mol_sgn_v3` rather than `.get(smi)` which leaves the cache empty.
- Never include `sgn_v2` FP head in Stage 4 or VT (`sgn_v2_fp` dropped Bench B/C vs pure cosine).
