---
title: "Colab V5E1/L4 Speed & MFU Optimization + SpecGraphNet-v3.5 Recipe"
author: Nguyenhuucong
date: 2026-11-26
branch: main
id: l-c1369402
scope: repo
status: active
src: agent
---

## Decided
- Updated `AGENTS.md`: always run a 10–30 step pre-flight speed/MFU benchmark before long training runs and enable `--kaggle-backup-ds` on Colab runs `> 1h`.
- Proven speed stack (`src/casmi/specgraphnet_v3.py`, `scripts/train_specgraphnet_v3_tpu.py`):
  - `trim_peaks_to_127` (`L=129 -> L=128`) + 3-bucket power-of-2 static packing (`L=32/64/128`) + `torch.compile` + `FP32LayerNorm` (TPU-only) + SDPA `dropout_p=0.0` + RAM preload + async pinned prefetch + fused AdamW + foreach EMA.
  - On Colab `L4` (`57.5 TF/s` measured dense BF16 peak): `540 -> 1,004 mol/s` (`43.4%` MFU, `B=512`).
  - On Colab TPU `V5E1` (`15.75 GB` HBM): dense `466 mol/s` -> 3-bucket `1,185 mol/s` at `B=256 ckpt=False` (`B=512` hit `16.91G` HBM OOM).
- `SpecGraphNet-v3.5` fixes (`hard_margin=0.0`, `1.0*r2 + 0.3*r3 + 0.2*elem`, CE-aware sampling `50/30/20 -> 60/35/5`, `formula_frac=0.25`): beat `v3` by `+0.0785` at Ep 8 (`0.4264` vs `0.3479`) and beat `v3` Ep 40 final (`0.4341`) by `+0.0474` at Ep 20 (`0.4815`: `ema_c2=0.4497, ema_c3=0.5133`).
