---
title: "CASMI-2026 accelerator policy: strictly Colab GPU L4 and TPU V5E1 only"
author: Nguyenhuucong
date: 2026-11-27
branch: main
id: l-95680936
scope: repo
status: active
replaces: l-f0e3ee4b
src: agent
---

## Decided
- In CASMI-2026, training and pre-flight speed/MFU benchmarking are strictly restricted to **Colab GPU `L4`** (`--gpu L4`) and **Colab TPU `V5E1`** (`--tpu V5E1`).
- Before any long training run, benchmark and optimize throughput & MFU specifically for `L4` (`AdamW(fused=True)`, `torch.compile`, BF16) and/or `TPU V5E1` (`AdamW(foreach=True)`, `FP32LayerNorm`, static buckets `L=32/64/128`), and run on whichever of those two fits best.

## Tried and ruled out
- Do NOT allocate or benchmark any other Colab accelerator (`V6E1`, `A100`, `H100`, `T4`, etc.) in this project.
- Never train models on Kaggle (Kaggle is strictly for competition inference/submission notebooks and lightweight CPU cache prep).

## Watch out
- Always set a `< 10m` schedule timer whenever a Colab `L4` or `V5E1` session is active, cancel it immediately after `colab stop`, and never touch unrelated sessions (`ntl-gpu`, `ntl-qwen-tpu`).
