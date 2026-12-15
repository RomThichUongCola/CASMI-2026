# Enveda CASMI 2026 — 257th Place (Silver Medal) Solution

**Final Standing:** **#257 / ~7,250+ teams (Top ~3.5%, Silver Medal)**  
**Best Submission (`H25b`):** Public LB **`0.535`** → Private LB **`0.385`** (**`+0.015` Private LB** over the public `0.532` baseline at `0.370`)  
**Second Submission (`H25a`):** Public LB **`0.533`** → Private LB **`0.384`** (**`+0.014` Private LB** over `0.532`)

> Full reproducible write-up, local CV methodology, ablation tables, and credits: **[docs/WRITEUP-CASMI26-257th-Silver.md](docs/WRITEUP-CASMI26-257th-Silver.md)**

![Public vs Private LB Progression](docs/figures/fig1_public_vs_private_progression.png)

## Architecture Overview

![H25a / H25b End-to-End 3-Stage Architecture](docs/figures/fig2_architecture_diagram.png)

Our final pipeline replaces overfit OOF stackers with **scale-invariant Hybrid Z-RRF (`0.75 * z + 0.25 * RRF_k4`, zero learned weights)** across **5 orthogonal forward-MS2 physics families** (all trained/fine-tuned strictly on `train.parquet`, zero NIST), combined with `UNLOCK W = 3.0`, `neon17_12arch_fdb`, `H21b` Rank-2 Rescue, and a strict 3-family unanimous Positive Rank-1 swap (`d = 0.12 / 0.08 / 0.08, cap = 20`).

## Key Files

| Path | Description |
| :--- | :--- |
| `docs/WRITEUP-CASMI26-257th-Silver.md` | Full Silver Medal write-up (local CV, architecture, ablations, reproduction, credits) |
| `scripts/build_h25a_notebook.py` | Reproducible builder for final `H25a` (`0.384` Priv) & `H25b` (`0.385` Priv) Kaggle notebooks |
| `scripts/build_h23_notebooks.py` | Builder for `H23a–H23f` ablation notebooks (`H23f`: `0.533` Pub / `0.373` Priv) |
| `scripts/build_h24a_notebook.py` | Builder for `H24a` cross-paradigm `Pos-GLACIER` ablation |
| `scripts/generate_writeup_figures.py` | Generates all 3 publication figures in `docs/figures/` |
| `experiments/glacier/finetune_glacier_infonce.py` | 5-fold FP32 Same-Formula InfoNCE fine-tuning for `GLACIER-ft` soup |
| `experiments/iceberg/finetune_iceberg_infonce.py` | 5-fold FP32 Same-Formula InfoNCE fine-tuning for `ICEBERG-ft` soup |
| `experiments/h20_stacker/finetune_h20_contrastive_head.py` | 5-fold Pos+Neg contrastive fine-tuning for `FIORA-PosNeg` soup |
| `scripts/train_pos_glacier_v2_physfix.py`, `scripts/train_pos_glacier_v3_ext.py` | From-scratch timsTOF-native `Pos-GLACIER` training |
| `src/casmi/neg_glacier.py` | From-scratch `0.01 Da` subgraph GNN (`Neg-GLACIER` 4-model ensemble) |
| `kaggle/phase-h25b-0535-w3-neon17-h23f/` | Final best submission notebook (`0.535` Pub / `0.385` Priv) |
| `kaggle/phase-h25a-0535-w3-neon17-p2/` | Second final submission notebook (`0.533` Pub / `0.384` Priv) |
| `tests/test_h23_notebooks.py` | Structural, SHA-256, and base-parity unit tests |

## Quick Reproduction

```bash
# 1. Install dependencies
uv sync

# 2. Build H25a & H25b notebooks
PYTHONPATH=scripts uv run python scripts/build_h25a_notebook.py

# 3. Verify integrity & tests
uv run python -m unittest -v tests/test_h23_notebooks.py
uv run ruff check scripts/build_h24a_notebook.py scripts/build_h25a_notebook.py scripts/generate_writeup_figures.py
```

See [docs/WRITEUP-CASMI26-257th-Silver.md](docs/WRITEUP-CASMI26-257th-Silver.md) for full training commands, all 34 attached Kaggle datasets, and complete acknowledgments.
