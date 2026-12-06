---
title: Phase B2 Stage 4 x1full 0.50 blend drops to 0.489 (sub 58915687)
author: Nguyenhuucong
date: 2026-11-26
branch: main
id: l-da694f94
scope: repo
status: active
src: agent
---

## Tried and ruled out
- Kaggle submission `58915687` (`scripts/build_phase_b2_stage4_x1full.py`, 0.509 base + Stage 4 Core `0.25*v1 + 0.25*v80 + 0.50*x1full` + x1full outsiders) scored `0.489` (`SubmissionStatus.COMPLETE`), `-0.020` below `0.509`.
- `x1full` at `0.50` weight in Stage 4 + outsiders degrades LB; do NOT use `x1full` as Stage 4 core/outsider scorer.

## Decided
- Phase B complete (`58915673 = 0.509`, `58915687 = 0.489`). Next major lever is Phase C (`SpecGraphNet-v3`, currently at Epoch 32/40 on `casmi-l4`).
