---
title: "DreaMS Cross-Mass Metric Adapter + CopyEdit-v3 Huong C: 6/37 (16.2%) Non-Oracle Pure De-Novo C3 Recovery"
author: Nguyenhuucong
date: 2026-12-02
branch: main
id: l-8e3a2f2b
scope: repo
status: active
src: agent
---

## Decided
- **`DreaMS Cross-Mass Metric Adapter`** (`scripts/train_c3_dreams_crossmass_adapter.py`, Residual MLP `1024->1024->1024`, ~2.6M params, ~8 MB, trained 12 ep in 36s on 250,392 pooled `(mol, mode)` embeddings from `Enveda180_DreaMS`, 0% leak):
  - Improved Top-20 on 37 missed pure de-novo C3 mols from `mean_max_Tan 0.284 (6/37 >=0.55, 8/37 >=0.50)` -> **`0.310 (7/37 >=0.55, 10/37 >=0.50)`** (`Top-50: 0.307 -> 0.329, 8/37 >=0.55, 11/37 >=0.50`).
  - Pulled brand-new high-ΔMass analogs that raw DreaMS missed: `valclean_c3_0307` (`adp_r9`, `Tan=0.58`, `dm=+71.0`) and `valclean_c3_0310` (`adp_r3`, `Tan=0.51`, `dm=+55.1`).
- **`CopyEdit-v3` Decoding Fix (Huong C)**: Using `T=1.15` for `|dMass| < 0.05` (anti-Copy-Collapse for isomers), `T=0.95` for cross-mass, `n_samples=256`, and keeping `F2` across full Top-20 analogs **tripled** 100% Non-Oracle E2E recovery from `2/37 (5.4%)` -> **`6/37 (16.2%)`** unique missed pure de-novo C3 molecules (`0302`, `0307`, `0310`, `0311`, `0313`, `0318`) — lifting pure de-novo C3 Recall from `25/62 (40.3%)` -> **`31/62 (50.0%)` (+9.7%)**.
- Checkpoint saved at `/workspace/c2c3_dev/ckpts/c3_dreams_adapter/best.pt` on Vast.ai `63457578`.
