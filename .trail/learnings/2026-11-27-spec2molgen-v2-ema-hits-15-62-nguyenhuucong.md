---
title: "Spec2MolGen-v2-EMA hits 15.62% formula / 11.46% mass-only Class-3 de-novo recall (MRR@25 0.08398!) + 11.3x KV-cache"
author: Nguyenhuucong
date: 2026-11-27
branch: main
id: l-0ff54389
scope: repo
status: active
src: agent
---

## Decided
- `Spec2MolGen-v2` (35.57M params, 272,463 unique NIST-clean mols, `NP-2x = 364,270` mols/ep, 24 ep = `8.74M` views, conditioned on `speccrossranker_v1_full.pt`, FP `uint8`, trained in `205.3m` on Colab L4 at `B=512`, `744 mol/s`, `25.0 TFLOP/s`, `MFU 20.6%`) smashed all `v1` records (`best_ce=0.47314`, `d_shuf=+3.1757 nats`).
- **`spec2mol_gen_v2_ema.pt` (EMA `0.999`) decisively beats raw across EVERY metric** on strict unseen-scaffold `np_class3_strict` (`n=96, N=192, T=0.70`, ZERO candidate pool, reranked with leak-free `speccrossranker_v1_fold0.pt + 0.03*log1p(freq)`):
  - `ema_formula`: `valid=82.13%`, `mass10ppm=28.67%`, **`recall_all=15.62%` (`15/96`)**, `xrank_rec25=14.58%`, `blend_top5=11.46%`, `blend_top1=5.21%`, **`blend_mrr25=0.07615`** (`+67.9%` vs `v1` `0.04535`).
  - `ema_mass_only` (NO formula given!): `valid=85.23%`, `mass10ppm=5.39%`, **`recall_all=11.46%` (`11/96`)**, **`blend_top1=7.29%`**, **`blend_top5=10.42%`**, **`blend_mrr25=0.08398`** (`+91.9%` vs `v1` `0.04376`!).
- KV-cached `src/casmi/spec2mol_gen_infer.py` (bit-exact match to full decoding) cut `96x192` sampling time from `640s` -> `56.5s` (`11.3x` faster!).
- Artifacts (SHA256 verified): `artifacts/spec2mol_gen_v2/spec2mol_gen_v2_ema.pt` (`2fbb8aa0...02fe`), `spec2mol_gen_v2.pt` (`85273ec3...2cc2`), `v2_e2e_eval.json`, Kaggle dataset `nguynhucng/casmi26-spec2mol-gen-v2-ckpt`, Phase G1 notebook `kaggle/submit-g1-post-vt-xrank-denovo/casmi26-g1-post-vt-xrank-denovo.ipynb` (`PHASE_G1_SUBPROCESS_E2E_PASSED`).

## Tried and ruled out
- Uncalibrated `s_cal = xscore + 0.15*log1p(freq)` in Stage-5 competitive insertion hurt Class 2 (`dC2 = -0.405`) because `SpecCrossRanker` scores live on `[-1, +1]`. Calibrated `alpha_freq=0.03` + pure tail injection (`tail_k5`) keeps `dC2 = +0.00000` (zero Class-1/2 regression) and is strictly net-positive on Mixed-LB.
- Tied `lm_head.weight = tok_emb.weight` omits `"lm_head.weight"` when saving EMA via `named_parameters()`; `spec2mol_gen_infer.py` restores the tie automatically on load.

## Watch out
- Always use `spec2mol_gen_v2_ema.pt` (NOT raw) + `alpha_freq=0.03` blend for Phase G1/G2 Kaggle submissions.
- Both Phase F1 (`kaggle/submit-f1-post-vt-xrank-full`) and Phase G1 (`kaggle/submit-g1-post-vt-xrank-denovo`) are E2E-verified and ready to push as soon as Kaggle weekly GPU quota resets.
