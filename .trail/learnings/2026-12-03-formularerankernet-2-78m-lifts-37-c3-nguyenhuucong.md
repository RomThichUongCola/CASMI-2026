---
title: "FormulaRerankerNet (2.78M) lifts 37-C3 Formula Top-2 from 73.0% (27/37) to 83.8% (31/37, -40% formula errors)"
author: Nguyenhuucong
date: 2026-12-03
branch: main
id: l-f63778f6
scope: repo
status: active
src: agent
---

## Decided
- **`FormulaRerankerNet`** (`scripts/train_c3_formula_reranker.py`, `2.78M` params, `11 MB`, trained 10 ep in 7 min on `120,000` Pos+Neg mols with K=24 Senior-rule candidate formulas within `±15 ppm`, 0% leak):
  - On the 37 missed pure de-novo Class 3 molecules (where `Base Top-5` got `Top-1 = 24/37 = 64.9%`, `Top-2 = 27/37 = 73.0%`):
    - **Standalone `FormulaRerankerNet`**: `Top-1 = 27/37 (73.0%, +8.1% vs Base!)`, `Top-2 = 29/37 (78.4%, 96.7% of 30/37 Senior-Enum ceiling!)`.
    - **`Blend(Base Top-1 + FormulaReranker Top-1)`**: **`Top-2 = 31/37 (83.8%, +10.8% vs Base Top-2!)`** — cuts Class 3 formula misses by **40% (`10 → 6`)**!
- Uploaded to Kaggle: `nguynhucng/casmi26-c3-formula-reranker-ckpt` (`11 MB`).
