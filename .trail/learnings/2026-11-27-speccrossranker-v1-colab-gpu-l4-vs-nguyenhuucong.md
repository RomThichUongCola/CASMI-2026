---
title: "SpecCrossRanker-v1 Colab GPU L4 vs TPU V5E1 benchmark: L4 B=512 hits 826 mol/s (20.1% MFU), beating V5E1 752 mol/s"
author: Nguyenhuucong
date: 2026-11-27
branch: main
id: l-c5201aba
scope: repo
status: active
src: agent
---

## Decided
- Benchmarked `SpecCrossRankerV1` (`src/casmi/speccrossranker.py`, `scripts/train_speccrossranker_tpu.py`) head-to-head on **Colab GPU `L4`** vs **Colab TPU `V5E1`**:
  - **TPU `V5E1`** (`B=256, G=16x16, L=32/64/128, AdamW(foreach=True)`): `752 mol/s | 22.8 TFLOP/s | MFU=11.6% | 7.09m/ep` (`B=320+` OOM on 15.75 GiB HBM).
  - **GPU `L4` before opt** (`B=512, G=32x16, torch.compile, BF16, AdamW(fused=True)`): `772 mol/s | 22.70 TFLOP/s | MFU=18.8% | 6.90m/ep`.
  - **GPU `L4` after 4 bandwidth optimizations**: **`826 mol/s | 24.26 TFLOP/s | MFU=20.1% | 6.46m/ep`** (98.6% of pure-GPU synthetic roofline `838 mol/s` on L4's 300 GB/s GDDR6 bus; identical loss `2.3897`).
- The 4 zero-risk CUDA optimizations applied (`100%` TPU-safe & parity-verified):
  1. Replaced `[B, 1953, 80]` one-hot matmul (`160 MB/step`) with `F.embedding(pair_triu_u8.to(torch.long).clamp(0, 79), w80)` on non-TPU devices in `SpecCrossRankerV1._graph_forward_tokens`.
  2. Added `expand_atom_feat_v1_torch` in `src/casmi/specmolgnn.py` to skip building unused `[B, 63, 63]` `bond_mat`/`spd_mat` in `CompiledBucketedCrossRankerStep`.
  3. Removed redundant double `np.array(...)` copies in `gather_batch_crossranker`.
  4. Updated EMA every 4 steps (`ema_d ** 4`) instead of every step (75% less EMA HBM traffic).
- Winner for `SpecCrossRanker-v1-full` (`refit_full=True`): **Colab GPU `L4` at `B=512 (G=32x16)`**.

## Tried and ruled out
- `B=640` on Colab L4 (`22.03 GiB` VRAM) OOMs during backward Triton autotune (`21.93 / 22.03 GiB`). `B=512` (`~19.1 GiB`) is the optimal fit.
- `torch.compile(mode="reduce-overhead")` matched `mode="default"` (`836` vs `838 mol/s`) because L4 is memory-bandwidth roofline bound (~85 FLOP/Byte vs L4 ridge point 403 FLOP/Byte), not launch-bound.

## Watch out
- Always set L4 dense BF16 peak to `121.0 TFLOP/s` (not `57.5` T4 fallback).
- Never run >20s commands synchronously inside `colab exec` (websocket can drop); launch via `nohup ... > log 2>&1 &` and inspect logs on the `<10m` cron.
