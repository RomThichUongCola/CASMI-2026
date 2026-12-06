---
title: "Spec2MolGen-v2-EMA log P_gen 3-way RRF: +0.026 BenchA / +0.011 C1_lock1, -0.027 on unseen C3"
author: Nguyenhuucong
date: 2026-11-28
branch: main
id: l-d990529a
scope: repo
status: active
src: agent
---

## Decided
- Validated `score_smiles_logprob` in `src/casmi/spec2mol_gen_infer.py` (`scripts/bench_logprob_and_c3_gate.py`, `scripts/bench_g2_3way_rrf_3class.py`) for Stage-5 (`scripts/build_phase_g1_stage5_denovo.py`):
  - Bench A (`n=45` unseen MSnLib): `+0.02617` vs F1 (`0.69993 -> 0.72610`, Top-1 `57.78% -> 64.44%`).
  - `C1_5fold_lock1` (`n=63`, Rank 1 locked): `+0.01117` vs F1 (`0.50609 -> 0.51726`, Top-5 `84.13% -> 85.71%`).
  - `C3_strict_scaffold` (`n=84`, unseen Murcko scaffolds): `-0.02670` vs F1 (`0.77302 -> 0.74632`).
- **Rule**: Autoregressive SMILES LM prior favors familiar scaffolds and penalizes unseen scaffolds. Apply `w_g=0.40..0.50` `score_smiles_logprob` 3-way RRF ONLY on Class-1 (`library_max >= 0.78`, `lock_top1=True`), NEVER on Class 2/3 retrieval!

## Watch out
- Always check unseen-scaffold `C3_strict` alongside Bench A (`n=45`) before changing Stage-5 Class 2/3 reranking weights.
