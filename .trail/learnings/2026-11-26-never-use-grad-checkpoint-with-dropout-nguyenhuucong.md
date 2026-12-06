---
title: "Never use grad_checkpoint with dropout>0 on TPU (preserve_rng_state=False)"
author: Nguyenhuucong
date: 2026-11-26
branch: main
id: l-4487fcbc
scope: repo
status: active
src: agent
---

## Decided
- Added an explicit runtime guard in `src/casmi/specgraphnet_v3.py` (`encode_spectra` and `_encode_peak_bucket`) raising `RuntimeError` if `grad_checkpoint=True` on `device.type == "tpu"` when `blk.dropout > 0.0`.
- For `SpecGraphNet-v3.5` on Colab TPU `V5E1`, use `--batch-size 256 --lr 6e-4` with `grad_checkpoint=False` instead of `B=384 --grad-checkpoint`.

## Watch out
- `torch.utils.checkpoint(..., preserve_rng_state=False)` (required on TPU PrivateUse1) with `PreLNBlock` (`dropout=0.1`) uses different dropout masks in forward vs backward recomputation across 6 peak blocks (18 mismatched masks/step), corrupting gradients and causing `SpecGraphNet-v3.5` to plateau at `0.4362` (`r2_tan=0.289`) vs `0.4815` (`r2_tan=0.314`) without checkpointing.
