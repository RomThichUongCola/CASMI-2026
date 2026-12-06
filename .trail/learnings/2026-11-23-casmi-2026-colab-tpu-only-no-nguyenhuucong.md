---
title: "CASMI-2026: Colab TPU only, no Colab GPU"
author: Nguyenhuucong
date: 2026-11-23
branch: main
id: l-f0e3ee4b
scope: repo
status: active
src: agent
---

## Decided
In CASMI-2026 (`scripts/train_specgraphnet_tpu.py`, `scripts/train_specgraphnet_v2_colab.py`), NEVER allocate or use Colab GPU (`--gpu`). Only Colab TPU (`--tpu V6E1` / `--tpu V5E1`) or free Kaggle CPU/GPU is permitted.

## Watch out
Always pass `-s casmi-tpu` explicitly and never touch the user's unrelated `ntl-gpu` session.
