---
title: "Phase C LB Results: C1=0.509, C3=0.507, C2=0.506 (Exact VT beats VT neural overlay)"
author: Nguyenhuucong
date: 2026-11-26
branch: main
id: l-f3aaa489
scope: repo
status: active
src: agent
---

## Decided
- Keep Exact VT for VT-matched rows (do NOT blend `sgn2`/`sgn3` into VT, which hurt LB by `-0.003`: C1 `0.509` vs C2 `0.506`).
- Pure-cosine `SpecGraphNet-v2` + `SpecGraphNet-v3` in Stage 4 (`0.20*v1 + 0.20*v80 + 0.35*sgn2_cos + 0.25*sgn3_cos`) lifted Stage 4 LB by `+0.020` over Phase B2 (`0.489` -> `0.509`).

## Observed LB Scores
- Phase C1 (`58938608`, Exact VT + Stage4 4-scorer): `0.509`
- Phase C3 (`58940292`, Ozertuu B1 + Stage4 4-scorer + VT neural overlay): `0.507`
- Phase C2 (`58937658`, VT neural overlay + Stage4 4-scorer): `0.506`
- Phase B2 (`58915687`, baseline 3-scorer): `0.489`
