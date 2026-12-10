---
title: "Pillar 2 (GLACIER-ft + ICEBERG-ft FP32) and Pillar 3 (H21 FPNet@50) OOF CV breakthroughs"
author: Nguyenhuucong
date: 2026-12-07
branch: main
id: l-7954b2b0
scope: repo
status: active
src: agent
touches:
  - ".python-version"
  - artifacts/submit_loop5.log
  - artifacts/submit_loop5.out
  - artifacts/submit_targets.txt
  - artifacts/submitted.txt
  - artifacts/timer10.log
  - kaggle/phase-h18-crosspol/notebook.ipynb
---

## Decided
- Fine-tuned GLACIER (`finetune_glacier_infonce.py`) and ICEBERG `IntenGNN` (`finetune_iceberg_infonce.py`) head-only with Same-Formula InfoNCE (tau=0.05) + sqrt_cos across ALL 6 positive adducts in pure FP32 (5 folds each, averaged into `glacier_h20_soup5_inten_fp32.pt` and `iceberg_h20_soup5_inten_fp32.pt`).
- Built and Quick-Saved (`--no-run`) `nguynhucng/casmi26-h20c-0531-stacker` (v1) and `nguynhucng/casmi26-h20d-0531-pillar2` (v1) on the `0.531` base (`sanpier/casmi26-lb-0-531-neural-rank-1-swap`).
- Verified H21 (`FPNet@50` candidate injection) with the 3-family Pillar 2 verifier (`GLACIER-ft soup5 + ICEBERG-ft soup5 + 5-fold Contrastive FIORA`): `r2 rv=3 d=0.05 inj=1` achieved `inj=14, H:L=4:1, incr_rw=+0.00534 [C1=+0.00000, C2=+0.01000, C3=+0.01030]` on top of H20d (`total rw=+0.03053`).

## Tried and ruled out
- Per-polarity OOF stacker (`Pos/Dual/Neg`) slightly underperformed global `LogisticRegression(C=0.05)` (`rw=+0.02367` vs `+0.02385`) due to smaller sample size on dual/neg.
- `GLACIER-ft` tree pre-caching with `n_queries=30000` OOM-killed inside `vast1` cgroup (`105.7 GiB` limit) and `wave_size=50000` filled `/dev/shm` (`27 GiB`); fixed via `wave_size=5000` and `n_queries=15000, n_decoys=3`.

## Watch out
- Never double-count `GL_ZS` and `GL_ft` (or `ICE_ZS` and `ICE_ft`) as separate family votes in `ConsSwap`; use `max(z_zs, z_ft) >= 1.0` per family.
- `gl_runner._CANON` is only populated by `gl_runner.smiles_ok(smi)`, not `gl_runner.canon(smi)`.
