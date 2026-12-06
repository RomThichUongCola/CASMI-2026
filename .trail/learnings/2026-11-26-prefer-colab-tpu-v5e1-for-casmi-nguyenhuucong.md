---
title: Prefer Colab TPU V5E1 for CASMI-2026 model training
author: Nguyenhuucong
date: 2026-11-26
branch: main
id: l-1947b94e
scope: repo
status: active
src: agent
---

## Decided
- Prioritize Colab TPU `V5E1` (`colab new -s casmi-tpu --tpu V5E1`) for future model training runs (e.g., `scripts/train_specgraphnet_v3_tpu.py`), with fallback to `--tpu V6E1` or Colab GPU `L4` (`colab new -s casmi-l4 --gpu L4`), and fall back to free Kaggle CPU/GPU if Colab is unavailable.
- Recorded in `AGENTS.md`: do not allocate other/heavier Colab GPUs (e.g., A100) unless asked, and never touch `ntl-gpu`.

## Watch out
- Always set a `< 10m` `schedule` timer whenever a Colab TPU session is active, and cancel it immediately after `colab stop -s casmi-tpu`.
