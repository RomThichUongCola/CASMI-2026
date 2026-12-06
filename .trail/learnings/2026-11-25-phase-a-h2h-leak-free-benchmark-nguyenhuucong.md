---
title: "Phase A H2H Leak-Free Benchmark: sgn_v2_cos beats v1/v80 and boosts x1full"
author: Nguyenhuucong
date: 2026-11-25
branch: main
id: l-ad0ffa9d
scope: repo
status: active
src: agent
---

## Decided
- Leak-free evaluation (`scripts/bench_scorers_leakfree.py`, `artifacts/phase_a/h2h_leakfree.json`):
  - Bench B (173 C2 Fold-0 disjoint): `sanpier_v1` `0.5751`, `v80_best` `0.6762`, `sgn_v2_cos` **`0.7350`** (`+0.059` over `v80`), `v1+v80` `0.6395` -> `v1+v80+sgn_v2_cos` **`0.7400`** (`+0.101`).
  - Bench C (135 C3 scaffold-disjoint): `sanpier_v1` `0.6413`, `v80_best` `0.7279`, `sgn_v2_cos` **`0.7875`** (`+0.060` over `v80`), `v1+v80` `0.6938` -> `v1+v80+sgn_v2_cos` **`0.7711`** (`+0.077`).
  - Bench A (45 unseen msnlib): `v1+v80` `0.6412` -> `v1+v80+sgn_v2_cos` **`0.6582`** (`+0.017`).
- `sgn_v2_fp` (`0.470–0.538`) dragged `sgn_v2_comb` down vs `sgn_v2_cos` on both C2 (`0.7120` vs `0.7350`) and C3 (`0.7209` vs `0.7875`).
