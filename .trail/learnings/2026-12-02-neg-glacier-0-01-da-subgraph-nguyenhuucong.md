---
title: Neg-GLACIER 0.01 Da Subgraph-Fragmentation GNN for Negative Mode (Phase H11)
author: Nguyenhuucong
date: 2026-12-02
branch: main
id: l-3b1d8803
scope: repo
status: active
src: agent
---

## Decided
- Built and trained `Neg-GLACIER v1` (`src/casmi/neg_glacier.py`, `scripts/train_neg_glacier.py`, 4.08M params / 16 MB, `nguynhucng/casmi26-neg-glacier-v1-ckpt`), an exact-mass 0.01 Da bond-breaking subgraph-fragmentation neural simulator (4-layer Edge-Biased Atom Graphormer + 3-layer FiLM Fragment-Set Transformer over 96 connected 1/2-bond subgraphs x 5 ΔH shifts + 16 exact NLs + intact precursor = 497 exact-mass channels, scored by CASMI-2026 `spectral_entropy_sim` at 0.01 Da / 20 ppm) on ALL 112,322 unique Negative Mode molecules (399,667 spectra, 75k timsTOF, 0% leak) in `train.parquet`.
- Best held-out molecule-disjoint `val_exact_cos = 0.75118`. Standalone on Clean 50/25/25 `NEG(36)`: **`0.1528`** (vs `0.512` `0.1155`, `Mol2Spec-v1` `0.0799`, `Mol2Spec-v2` `0.1306` — 5/6 Rank-1 and 1/6 Rank-2 = 0.917 MRR on recalled Negative molecules!), running in **4.8s** on RTX 3060 with zero DGL/ms-pred dependencies.
- Integrated into `Phase H11` (`scripts/phase_h11_overlay.py`, `nguynhucng/casmi26-h11-0515-neg-glacier`) on `0.515` base: Clean 50/25/25 E2E smoke jumped `+0.00265` over H10 (`C2 +0.01057`), full Zero-Regression `0.65780 (+0.01825)` with `NEG(36) = 0.1389 (H=9)`.

## Watch out
- Avoid `sqrt(h_sq - h_mean^2)` in BF16 (explodes to NaN); use FP32 `h_diff = h_mean - h_root` (physically represents neutral loss complement) + explicit float attention bias in `F.scaled_dot_product_attention`.
- Initialize `sub_head.bias` and `nl_head.bias` to `-2.5` (sparse peak prior) and use 500-step linear warmup (`lr=5e-4`), otherwise 7-layer Transformer collapses to flat `loss=0.694`.
- Always `df = df.reset_index(drop=True)` inside `_score_df_with_neg_glacier` when scoring sliced DataFrames like `top_out_df`.
