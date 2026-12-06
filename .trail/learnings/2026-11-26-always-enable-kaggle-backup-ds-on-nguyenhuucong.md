---
title: Always enable --kaggle-backup-ds on Colab runs over 1h
author: Nguyenhuucong
date: 2026-11-26
branch: main
id: l-72458acb
scope: repo
status: active
src: agent
---

## Watch out
- `casmi-tpu` (`V5E1`) dropped with `404/401` after `2h 38m` at Epoch 32/36 of `SpecGraphNet-v3.5` (which had already reached `ema_c2=0.4585, ema_c3=0.4957`, avg `0.4815` at Ep 20).
- Always pass `--kaggle-backup-ds <slug> --backup-min-epoch 12` in `scripts/train_specgraphnet_v3_tpu.py` (`_backup_ckpt_to_kaggle`) so every new best checkpoint is immediately synced to a private Kaggle Dataset mid-run.
