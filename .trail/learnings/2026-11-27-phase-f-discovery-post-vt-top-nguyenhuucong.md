---
title: "Phase F discovery: Post-VT Top-25 SpecCrossRanker RRF reranker beats Stage-4 E1 by +0.0102 (+0.0873 vs base)"
author: Nguyenhuucong
date: 2026-11-27
branch: main
id: l-e47e65f3
scope: repo
status: active
src: agent
---

## Decided
- Benchmarked Post-Pipeline Top-25 reranking (`scripts/bench_phase_f_post_rerank.py` using `src/casmi/speccrossranker.py` / `src/casmi/speccrossranker_infer.py` -> `artifacts/phase_a/phase_f_post_rerank_bench.json`) where `SpecCrossRankerV1` scores ONLY the final Top-25 candidates returned by `0.50*v1+0.50*v80` and fuses via RRF (`k=3.0, w_x=1.5`).
- Leak-free Bench A (MSnLib unseen) / Bench B (NP Class 2) / Bench C (NP Class 3) MRR@25:
  - `base_v1_v80`: A=0.61529, B=0.66205, C=0.66793, Mean=0.64842
  - `stage4_e1_30_30_40` (`scripts/build_phase_e_suite.py`): A=0.72021, B=0.72179, C=0.73469, Mean=0.72556 (+0.07714)
  - `post25_rrf_k3_w1.5_full25`: A=0.70959, B=0.73287, C=0.76469, Mean=0.73572 (+0.08730 vs base, +0.01016 vs Stage-4 E1; +0.03000 on Bench C!)
  - `post25_rrf_k3_w2.0_lock1` (Rank 1 locked): A=0.66461, B=0.69283, C=0.70175, Mean=0.68640 (+0.03798 even with zero change to rank 1!)
- Phase F submission plan: keep the `0.509` pipeline + Exact VT 100% intact, then run Stage-5 Post-VT Top-25 RRF Reranker using `SpecCrossRanker-v1-full` (`refit_full=True`) with `lock_top1=True` when `library_max >= 0.78` and `lock_top1=False` when `library_max < 0.78`. Takes <30s on Kaggle T4 (only 25 candidates/mol) and touches zero upstream calibrations.

## Tried and ruled out
- Pure `SpecCrossRanker` replacement of Top-25 (`post25_pure_xrank_full25`: Mean=0.70876) is weaker than RRF fusion (`0.73572`) because `v1+v80` rank prior preserves strong global consensus.

## Watch out
- Always pair Post-VT reranking with `refit_full=True` `SpecCrossRanker-v1-full` (0% Class-1 blind spot) and lock rank 1 for high `library_max >= 0.78` queries.
