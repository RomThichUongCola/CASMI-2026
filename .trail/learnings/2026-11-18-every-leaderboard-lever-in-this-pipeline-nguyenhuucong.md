---
title: "Every leaderboard lever in this pipeline's measured space is null; stop pushing tail and rank-1 experiments"
author: Nguyenhuucong
date: 2026-11-18
branch: main
cost: { minutes: 31, tokens: 1045987 }
id: l-6317fefe
scope: repo
status: active
src: agent
touches:
  - scripts/build_c3stack_variant.py
  - docs/lb-diagnosis-2026-11-18.md
---

## Decided

Stop spending leaderboard slots on tail mechanisms and rank-1 rerankers for this pipeline; keep the
0.492 submission and treat the +0.02 to the 0.505-0.514 cluster as out of reach for this lineage.

Two submissions on 2026-11-18 settled the last open question. A four-layer tail stack (Class-2
honest mass prior, Class-2 union/GLACIER, Class-3 runtime expanded vocabulary, sodium salt tail) on
the 0.492 base scored 0.479. Dropping only the Class-3 runtime layer scored exactly 0.492. So the
whole −0.013 was the Class-3 runtime channel, and the three Class-2 tail layers are neutral at the
0.008 resolution. The 18M candidate pool was already submitted and null (0.487 = base).

## Tried and ruled out

Every mechanism family in this repo now has an LB number: Class-3 insertion at rank 1 (−0.150), rank
2 with a formula gate (−0.008), rank 5 (0.000), in a tail stack (−0.013); global rerank (−0.031);
raw engine ordering (−0.116); learned rank-1 ranker (−0.020); conditional tiebreak (−0.001); 18M
pool coverage (0.000); honest mass prior (0.000). Nothing exceeds +0.004, and the resolution is
0.008. The tail has a theoretical ceiling near +0.003 here because 66.75% of holdout molecules are
already at rank 1, so only already-wrong molecules can move.

## Watch out

Kaggle's scoring queue, not our compute, is the binding constraint right now: submissions took 5.5 h
and 3.9 h while the fast commit itself is 180 s when the Class-3 runtime layer is removed. Plan
submission experiments by wall-clock, not by the 5-per-day allowance.

In the code: scripts/build_c3stack_variant.py takes --layers so a stack subset is one flag;
kaggle/submit-c3stack-492 and kaggle/submit-c2tail-492 are the two scored variants. Full write-up in
docs/lb-diagnosis-2026-11-18.md.
