---
title: "TPU V5E1 AdamW foreach=True gives +63% throughput & 27.5x fewer XLA calls"
author: Nguyenhuucong
date: 2026-11-27
branch: main
id: l-b66f6cc5
scope: repo
status: active
src: agent
---

## Decided
- On Colab TPU (`PrivateUse1` / `torch_tpu`), always pass `foreach=True` to `torch.optim.AdamW` (default `foreach=None` falls back to single-tensor Python loops!).
- Verified on `SpecCrossRanker-v1` (287 parameters, `B=256 G=16x16`): `foreach=True` lifted throughput from `462 -> 752 mol/s` (`+63%`, `14.0 -> 22.8 TFLOP/s`, `MFU 7.1% -> 11.6%`) and cut XLA cache requests `27.5x` (`38,648 -> 1,406`, compilations `456 -> 96`) with bit-for-bit identical loss (`2.3710`).
- For `PairCrossInteractionHead`, project `q_proj`/`c_proj` once on `[B]` (not `[G*K*K]`) and contract `mean_p(softmax(A)) @ ch_base` to avoid 16x activation memory.

## Watch out
- `B=320` and `B=384` exceed TPU V5E1 `15.75 GiB` HBM for dual-backbone `SpecCrossRanker-v1`; `B=256` (`G=16x16`) is the HBM-optimal batch size.
