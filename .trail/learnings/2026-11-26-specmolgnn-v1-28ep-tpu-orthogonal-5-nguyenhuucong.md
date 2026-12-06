---
title: SpecMolGNN-v1 28ep TPU + orthogonal 5-model leak-free benchmark
author: Nguyenhuucong
date: 2026-11-26
branch: main
id: l-50b25bb4
scope: repo
status: active
src: agent
---

## Decided
- `SpecMolGNN-v1` (2D Molecular Graphormer, 0 fingerprints, trained 28ep on Colab TPU V5E1, best Ep 24 `0.33463`, ckpt `artifacts/specmolgnn_v1/specmolgnn_v1_fold0.pt`, Kaggle dataset `nguynhucng/casmi26-specmolgnn-v1-ckpt`) is genuinely orthogonal to fingerprint encoders (`v1`, `v80`, `sgn_v2`, `sgn_v35`).
- In `artifacts/phase_a/specmolgnn_v1_ensemble_leakfree.json`, 5-model Stage 4 `stage4_d2_20_15_30_20_15` (`0.20*v1 + 0.15*v80 + 0.30*sgn2_cos + 0.20*sgn35_cos + 0.15*specmolgnn_v1`) strictly beats Phase D1 (`20/20/35/25/00`) AND Phase C1 (`0.509` LB) on ALL THREE leak-free benchmarks:
  - Bench A (Unseen MSnLib, n=45): `0.69479` vs D1 `0.68495` (`+0.00984`) vs C1 `0.67581` (`+0.01898`), Top-1 `60.0%` vs `57.8%` vs `55.6%`.
  - Bench B (Class 2 fold0 disjoint, n=173): `0.74229` vs D1 `0.73741` (`+0.00488`) vs C1 `0.72641` (`+0.01588`), Top-1 `61.3%` vs `60.1%` vs `59.0%`.
  - Bench C (Class 3 scaffold-disjoint, n=135): `0.78308` vs D1 `0.78084` (`+0.00224`) vs C1 `0.77416` (`+0.00892`), Top-5 `90.4%` vs `89.6%` vs `88.9%`.
  - Mean A/B/C: `0.74005` vs D1 `0.73440` (`+0.00565`) vs C1 `0.72546` (`+0.01459`).
- Proceed to build and smoke-verify Phase D2 submission notebook (`nguynhucng/casmi26-d2-stage4-sgn235-gnn`, Exact VT + 5-model orthogonal Stage 4 `20/15/30/20/15`) alongside Phase D1.

## Tried and ruled out
- Standalone `specmolgnn_v1` (`0.56916 / 0.54370 / 0.62611`) is weaker than standalone `sgn_v2_cos`/`sgn_v35_cos`, so high weight (`>=0.20`) would hurt; `0.15` weight in `20/15/30/20/15` captures full orthogonal diversity without diluting fingerprint precision.
- Unlike adding a 2nd fingerprint v3 model (`v3 + v35` hurt Bench B/C), adding a true 2D graph encoder improves all 3 benchmarks simultaneously.

## Watch out
- On Kaggle T4 inference, `SpecMolGNN-v1` uses `featurize_graph_v1` (RDKit shortest-path + bond matrix per candidate SMILES) and `mol_encoder.forward_triu`. Parallelize `featurize_graph_v1` across CPU cores (`ProcessPoolExecutor(max_workers=4)` on Kaggle 4-core VM) and batch `forward_triu` on CUDA (`batch_size=256` with FP16/BF16 autocast) so Stage 4 inference stays well under Kaggle GPU time limits.
- Keep Kaggle submission notebook JSON strictly `< 1 MiB` (Phase D1 was `1,001,356 B` — only ~47 KB headroom!). Use compact code or strip docstrings/comments when embedding `specmolgnn.py` + `specmolgnn_infer.py` into the notebook payload.
