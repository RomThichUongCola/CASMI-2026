---
title: "Phase G Spec2MolGen-v1 breaks 0.000 Class-3 de-novo curse: 10.42% formula / 8.33% mass-only Recall@25"
author: Nguyenhuucong
date: 2026-11-27
branch: main
id: l-81f4c878
scope: repo
status: active
src: agent
---

## Decided
- `Spec2MolGen-v1` (35.60M 8-layer Pre-LN Causal+Cross-Attn Decoder conditioned on 36 rich tokens from frozen leak-free `SpecCrossRanker-v1-fold0`: 16 Perceiver fragment slots + 16 predicted Morgan-r2 4096-d FP chunks + `z_spec` + `elem/DBE` + `formula` + `mass`, trained 24 epochs on 119,675 NIST-clean train mols x 4 randomized SMILES on Colab TPU `V5E1`) is our first working Class-3 de-novo generator.
- Passed all 4/4 strict conditioning gates on unseen-scaffold `np_class3_strict`: `ce_cond=0.5299` vs `ce_uncond=9.9450` (`-9.415 nats`), `d_shuf=+2.8968 nats` (14.5x the `+0.20` gate), `valid_rate=80.0%-82.9%`, `mass10ppm_rate=23.62%` (formula) / `4.06%` (mass-only).
- Real E2E de-novo eval (`n=96`, `N=192`, `T=0.70`, ZERO candidate pool, strict unseen Murcko scaffolds):
  - `formula` mode: `recall@25 = 10.42%` (`10/96`), `mean_uniq_mass10ppm = 36.84`, `SpecCrossRanker-v1` reranked `MRR@25 = 0.04535` (`top1 = 3.12%`, `top5 = 5.21%`, `+18.0%` over sampling-frequency `0.03844`).
  - `mass_only` mode (NO formula given, ONLY MS2 spectrum + precursor mass): `recall@25 = 8.33%` (`8/96`), `mean_uniq_mass10ppm = 6.11`, sampling-frequency `MRR@25 = 0.04376` (`top1 = 3.12%`) vs pure `xrank` `0.03238` (`top5 = 5.21%`).
- Artifact & backup: `artifacts/spec2mol_gen_v1/spec2mol_gen_v1.pt` (SHA256 `dcbac6175da97689ce33679dbd1820e885e0c71a60f5844e36ba8dc179b99cf0`), `artifacts/spec2mol_gen_v1/c3_e2e_eval.json`, Kaggle dataset `nguynhucng/casmi26-spec2mol-gen-v1-ckpt`.

## Tried and ruled out
- Earlier length-1 linear binned-spectrum memory (8M/32M) generators collapsed to `0.000` recall because the decoder ignored the single weak conditioning token. Replacing with 36 pre-extracted multi-scale tokens (fragments + predicted FP + formula/elem/mass) + 4x randomized SMILES solved conditioning collapse completely.
- `B=384` on TPU `V5E1` (15.75 GiB HBM) OOMed by 9 MB; `B=256` (`646 mol/s`, `21.70 TFLOP/s`, `MFU 11.0%`, `185s/ep`) + periodic `loss_acc.item()` every 25 steps + static-shape `scatter` sampling ran 24/24 epochs cleanly in 97.5m with 99.9% XLA cache hit rate.

## Watch out
- In `mass_only` mode, sampling frequency (`freq_mrr25 = 0.04376`) outperformed pure `xrank` (`0.03238`) because only ~6.1 exact-mass candidates survive and generator posterior probability is a strong prior. In production Class-3 injection, always rank de-novo candidates with a calibrated blend of `log_freq / gen_logprob + SpecCrossRanker-v1-full` (and predict Top-K candidate formulas first to unlock the `23.62%` `mass10ppm_rate` / `10.42%` recall regime!).
- Scale next to `Spec2MolGen-v2` (`100% refit_full` ~420K mols, 48 epochs, conditioned on `SpecCrossRanker-v1-full`) to push Class-3 de-novo recall toward `15-20%+` before wiring Class-3 tail injection into Stage 5.
