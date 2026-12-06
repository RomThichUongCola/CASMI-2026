---
title: "SpecCrossRanker-v1-full (100% refit_full on L4) completed: raw beats ema, post25_full hits 0.70813 / Top1 0.600 / Top5 0.867 on unseen Bench A"
author: Nguyenhuucong
date: 2026-11-27
branch: main
id: l-eba18c1d
scope: repo
status: active
src: agent
---

## Decided
- Trained `SpecCrossRanker-v1-full` (`100% refit_full`, 0% Class-1 blind spot, 420,300 mols / 1,648,191 spectra, 100% NIST-clean) for 16 epochs on **Colab GPU `L4`** (`B=512, G=32x16, 136.3m, loss=0.7139, g_top1=0.926`).
- Backed up & SHA256-verified locally in `artifacts/speccrossranker_v1_full/` (`nguynhucng/casmi26-speccrossranker-v1-full-ckpt`); stopped `casmi-l4` and cancelled Colab cron.
- 100% leak-free Bench A (45 unseen MSnLib molecules) comparison (`base_v1_v80 = 0.61529, top1=0.511, top5=0.733`):
  - `speccrossranker_v1_full.pt` (raw): `post25_full mrr25=0.70813 (+0.09284), top1=0.60000 (+0.0222 vs fold0), top5=0.86667 (+0.0444 vs fold0)` | `post25_lock1 mrr25=0.64837 (+0.03308), top5=0.84444`.
  - `speccrossranker_v1_full_ema.pt` (EMA): `post25_full mrr25=0.69719, top1=0.57778` (weaker than raw).
- Selected `speccrossranker_v1_full.pt` (raw) for **Phase F1 (`scripts/build_phase_f_post_vt_rerank.py` -> `kaggle/submit-f1-post-vt-xrank-full`)**.

## Watch out
- Always keep Class-1 rank-1 lock (`lock_top1=True` for `library_max >= 0.78`) in Stage-5 Post-VT reranking to guarantee 0% Top-1 regression on exact library hits while still capturing `+0.033` MRR@25 on ranks 2..25.
