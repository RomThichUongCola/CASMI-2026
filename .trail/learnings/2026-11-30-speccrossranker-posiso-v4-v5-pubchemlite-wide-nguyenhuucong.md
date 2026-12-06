---
title: SpecCrossRanker PosIso v4/v5 + PubChemLite Wide Recall + 8-Op Pure-C3 De Novo (Phase H2/H3)
author: Nguyenhuucong
date: 2026-11-30
branch: main
id: l-3ecf47d7
scope: repo
status: active
src: agent
---

## Decided
- Trained positional-isomer specialist rerankers on real experimental NP/MassBank/GNPS/MoNA spectra (excluding enveda-180, strictly excluding all 7,185 eval keys):
  - `SpecCrossRanker-v4-PosIso` (12k mols, 5ep, `nguynhucng/casmi26-speccrossranker-v4-posiso-ckpt`): 16-way pos-iso Top-1 jumped 28.4% -> 70.9% (MRR@16 0.475 -> 0.815). Zero-shot `v4_cos` alone hit 0.32224 on 400-mol val, beating the entire 0.512 pipeline (0.30851)!
  - `SpecCrossRanker-v5-PosIso-25k` (25k mols, 6ep, ester/amide flip + double-bond migration + 2-hop negatives, `nguynhucng/casmi26-speccrossranker-v5-posiso-ckpt`): 16-way pos-iso Top-1 hit 77.0% (MRR@16 0.8577).
  - `SpecCrossRanker-v6-GlobalCos-NP` (25k mols, 4ep, glob-weight=1.5, `nguynhucng/casmi26-speccrossranker-v6-globcos-ckpt`): MRR@16 0.8308.
- Class 2 & Union >25 (strict 5-fold GroupKFold OOF, 100% NO_PPM_NO_DESC, gate `mol_lib_max < 0.65` preserving 100% of Class 1 at 0.97083):
  - Baseline 0.512: Overall=0.30851 | C1=0.97083 | C2=0.24138 (H25=45.5%) | C3=0.22684 (H25=42.5%) | LB50=0.60247.
  - Phase H2 (Union >25 + v4 + v5 + 5-fold Pairwise-LR): Overall=0.38519 (+0.0767) | C2=0.30524 (H25=49.0%=98/98) | C3=0.33872 | LB50=0.64640. Submitted as ref 59173117.
  - Phase H3 (+ PubChemLite ±15 ppm wide mass-window recall over 385,760 curated structures in 23s + clean missingness flags): Overall=0.39726 (+0.0888) | C2=0.33050 (+0.0891, H25=52.0%) | C3=0.33731 (+0.1105, H25=45.0%) | LB50=0.65237 (+0.0499), bootstrap P(gain>0)=1.0000 (83 wins / 17 losses).
- True Class 3 (92 Pure-C3 mols missing from 0.512 Top-25, baseline 0/92 = 0.00000):
  - 8-op exact-formula evolutionary graph search (adding 2-opt bond rewiring, ester/amide flip, ring-open/close) + v4/v5/v3+QED hit pool=18/92 (19.6%), Top-25=13/92 (14.1%, 2.6x vs v3_hard), MRR@25=0.04336 (+44% vs 5-op v3_hard).
  - Safe tail injection (slots 18..25 only when novel isomer beats retrieved tail) verified zero C1/C2 risk (92/98 C2 hits and 71/71 C3 hits are already in Top-15).

## Tried and ruled out
- Single-threaded Pure-C3 8-op featurization in Phase H2 took 935s on 339 mols; parallelizing with ProcessPoolExecutor in Phase H3 cut total 400-mol runtime from 1037s to 231.6s (4.5x faster).
- Calling `kaggle kernels output` on 0.512-derived kernels downloads hundreds of files in `ice_site/` and times out/502s; rely on strict commit-mode exception raising (`not _rerun`) instead.
- Adding 93 collinear features to GBDTs on 170 positive C2/C3 training groups overfit vs scale-invariant Pairwise-LR + Pointwise-LR on ~40 core features.

## Watch out
- Always wrap `net.pair_head.score_query_candidates(...)` in `with torch.inference_mode():` + `.detach()` before `.cpu().numpy()`.
- Never use `pgrep -f 'posiso_v5'` inside a watcher bash command containing that string — use `pgrep -f '^python -u'` or check PID directly.
- Always remove `"id_no"` from copied `kernel-metadata.json` before `kaggle kernels push` to avoid 403 SaveKernel.
