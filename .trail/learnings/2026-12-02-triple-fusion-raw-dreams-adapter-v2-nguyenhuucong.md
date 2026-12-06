---
title: "Triple-Fusion (Raw DreaMS + Adapter v2 + Exact 0.02 Da Modified Cosine) + CopyEdit-v3: Top-5 5/37, Top-20 6/37"
author: Nguyenhuucong
date: 2026-12-02
branch: main
id: l-3d58098a
scope: repo
status: active
src: agent
---

## Decided
- **`Triple-Fusion` Cross-Mass Analog Retriever** (`scripts/train_c3_dreams_crossmass_adapter_v2.py`):
  1. `Raw Enveda180_DreaMS` (same `ion_mode` + `|ΔMass| <= 120 Da`, mean-pooled query spectra: Top-5 `4/37 -> 5/37`)
  2. `DreaMS Cross-Mass Adapter v2` (2-Block Pre-Norm Residual MLP `1024->1536->1024`, ~6.3M params, trained 12 ep in ~70s with 50% real single-CE / 50% mean-pooled CE-invariant augmentation + Top-4 hard analogs, 0% leak)
  3. **Exact `0.02 Da` Modified Cosine (GNPS Shifted-Peak Matching)** reranking Top-200 (`w_modcos = 0.30..1.00`): doubled Top-5 `>=0.55` from `3/37 -> 6/37` (`mean_max_Tan 0.238 -> 0.262`).
- **Single-Run 100% Non-Oracle E2E (`Triple-Fusion + CopyEdit-v3 Huong C`)** on 37 missed pure de-novo C3 molecules:
  - **Top-5 (F1/F2): `5/37 (13.5%)`** — `0302` (#1), `0318` (#1), `0310` (#2), `0311` (#4), `0313` (#4)! (**5×** the `1/37` Top-5 baseline!)
  - **Top-20 (F1/F2): `6/37 (16.2%)`** — adds `0307` (#14), lifting Clean-Val pure de-novo C3 Recall `25/62 (40.3%) -> 31/62 (50.0%)`.
- Kaggle deployment budget: Top-5 × Top-2 Formula = only `10` CopyEdit-v3 calls/mol (~3s/mol on GPU, ~5–8 min total when triggered on low-confidence queries, 100% class-blind). Checkpoint: `/workspace/c2c3_dev/ckpts/c3_dreams_adapter_v2/best.pt` on Vast.ai `63457578`.
