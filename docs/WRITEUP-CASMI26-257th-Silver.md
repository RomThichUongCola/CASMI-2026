# 257th Place (Silver): 5-Family Forward-MS2 Fusion + Guarded Rank-1 Swap

> **Subtitle:** Replacing overfit OOF stackers with Hybrid Z-RRF across 5 custom forward-MS2 families + UNLOCK W=3.0 & unanimous Pos R1 swap (+0.015 Priv)

**Final Standing:** **#257 / ~7,250+ teams (Top ~3.5%, Silver Medal)**  
**Best Submission (`H25b`, ref `59871279`):** Public LB **`0.535`** → Private LB **`0.385`** (**`+0.015` Private LB** over the public `0.532` baseline at `0.370`)  
**Second Final Submission (`H25a`, ref `59868120`):** Public LB **`0.533`** → Private LB **`0.384`** (**`+0.014` Private LB** over `0.532`)

---

## 1. Key Insights & Why Our Late-Stage Generalization Held Up in the Shakeup

The 69% Private LB brought a massive `~0.15` shift across the board (Public `0.532` fork cluster dropped to **`0.370` Private**). Three engineering decisions separated our final submissions (`0.385 / 0.384` Private) from the public fork cluster:

1. **Removing Learned OOF Stackers / Meta-Rerankers (Zero-Overfit Fusion):**  
   Our earlier OOF LogisticRegression (`H20d`) and 5-fold LightGBM Meta-Reranker (`H22`) scored `+0.030` on our local 400-molecule split but crashed to `0.500–0.502` Public (`0.361–0.369` Private) due to external-library leakage and polarity/citation distribution shift. Replacing all learned stackers with **scale-invariant Hybrid Z-RRF (`0.75 * z + 0.25 * RRF_k4`, zero learned weights)** across **5 independent physics-based forward-MS2 families** immediately eliminated the regression and added **`+0.024` Private LB** (`0.361 → 0.385`).
2. **Giving Forward-MS2 Physics Real Authority (`w_r2 = 0.35`) + `UNLOCK W = 3.0`:**  
   Public stacks relied heavily on PubChem popularity priors and locked Rank-1 on positive-mode Class-2 molecules (`KEEP1`). Combining `cosmorin`/`khangtruong`'s `UNLOCK W = 3.0` rule with `neon17` and raising our 5-family forward-MS2 weight to **`w_r2 = 0.35`** delivered consistent gains on both Public and Private LB (`+0.003` Private on top of `0.532`, and **`+0.014` to `+0.015` Private** when combined with `W = 3.0`).
3. **Strict 3-Family Unanimous Positive Rank-1 Swap (`d = 0.12 / 0.08 / 0.08`):**  
   Touching Positive Rank-1 with loose margins (`H23e`, `H24a`) hurt both Public (`0.531`) and Private (`0.370–0.372`). Tightening the swap gate so **all 3 fine-tuned forward-MS2 families (`FIORA-5f`, `GLACIER-ft`, `ICEBERG-ft`)** must unanimously prefer a same-formula challenger over a weak leader (`FI_leader < 0.35`, `GL_leader < 0.60`, `d_fi >= 0.12`, `d_gl >= 0.08`, `d_ic >= 0.08`, `cap = 20`, swap-only) produced a repeatable lift on **both** bases (`0.370 → 0.373` on `0.532`, and `0.384 → 0.385` on `0.535 W3`).

---

## 2. Local CV Strategy & The CASMI-2026 Leakage Paradox

A central lesson of CASMI 2026 is that **naive full-pipeline local CV is severely misleading** due to a structural paradox in `train.parquet` (`2.54M` spectra / `275,810` unique `InChIKey-14` across 11 `ingest_lib` sources):

- **The timsTOF vs. External-Library Paradox:** Every `timsTOF` spectrum in `train.parquet` originates from `enveda-180`, which overlaps heavily with public spectral mounts (`extlib-gnps-full`, `massbankharmonized`) and PubChem popularity priors. Simply masking `train.parquet` to simulate the test set produces inflated offline scores (e.g., `0.887` offline for a `0.514` LB pipeline) and fake Class-3 hits. Conversely, non-mounted sources (`riken`, `pluskal`, `spectraverse`, `msdial`) are leak-free for Class-2/3 (`22,656` C2 keys in COCONUT ∪ PubChemLite; `40,147` C3 keys outside both) but are QTOF/Orbitrap spectra with much lower peak density (median `9–47` peaks vs. `138` for timsTOF and `230` for test) and shifted adduct distributions (`riken` is `36% [M+Na]+` vs. `1.8%` on test).
- **Why Learned OOF Stackers Failed:** Fitting supervised stackers (`H20d` LogisticRegression, `H22` 5-fold LightGBM) on a 400-molecule reranking split (`327 Pos / 73 Neg`) exploited library-leakage and citation-prior correlations that did not exist on the hidden test set — gaining **`+0.030` offline** while crashing **`-0.030` Public / `-0.009` Private**.

To make reliable engineering decisions despite this shift, we split validation into **two strict layers**:

1. **Layer 1 — Model-Level Key-Disjoint 5-Fold CV (`crc32(inchikey14) % 5`, Zero NIST):**  
   Used exclusively to train, compare, and accept/reject **individual forward-MS2 architectures** on strictly unseen `InChIKey-14` molecules (no external library lookups, no PubChem popularity priors):
   - **327-Pos / 73-Neg Same-Formula Reranking Benchmark (C1/C2/C3):** Measured standalone reranking MRR of every fine-tuned model vs. zero-shot (`GLACIER-ft` Soup5: `C1=0.521, C2=0.466`; `ICEBERG-ft` Soup5: `C1=0.476, C2=0.419`; `FIORA-PosNeg` 5f Soup: `C2=0.472, C3=0.471`, **`+0.047` C2** over zero-shot).
   - **timsTOF-Native Unseen `InChIKey-14` Benchmarks:** Used for our from-scratch `0.01 Da` subgraph GNNs (`Pos-GLACIER` 2-model: `0.5237` unseen timsTOF MRR; `Neg-GLACIER` 4-model: `0.5660` unseen timsTOF Neg MRR).
   - **Clean Rejection Gate:** This layer cleanly rejected `DreaMS-GINE v4` (`C2=0.161`, never submitted), full-backbone `FIORA` (`corr=0.9974` with head-only soup), and full-backbone 3-fold `GLACIER` (`C2=0.462` vs. `0.466` head-only 5-fold soup) without burning a single Kaggle submission.
2. **Layer 2 — Leak-Aware Pipeline Fusion & Guarded Swap Verification:**  
   Because pipeline-level stacker weights cannot be safely learned on leaked OOF tables, we enforced **zero learned fusion weights** (`Hybrid Z-RRF = 0.75 * z + 0.25 * RRF_k4`), **non-mounted sanity checks** (`2,538` timsTOF × non-mounted pairs for Class-1 lock checks; canary check verifying Class-1 `delta = 0.000` when `library_max >= 0.80`), **High-Precision Hit:Loss (`H:L`) Ratios** (`H21b` Rank-2 rescue verified at `H:L = 4:1`, `C1 = +0.000, C2 = +0.010, C3 = +0.010`), and **incremental Public LB ablations** (`H23b → H23f → H25a → H25b`). Every single physics-only gain validated this way transferred monotonically to the 69% Private LB (`0.370 → 0.371 → 0.373 → 0.384 → 0.385`).

---

## 3. Full Pipeline Architecture (`H25a` / `H25b`)

![H25a / H25b End-to-End 3-Stage Architecture](figures/fig2_architecture_diagram.png)

```
Competition test.parquet (Pos + Neg, all 10+ adducts)
  │
  ├─► Stage 1: Base Retrieval + Library Match + Analog/VT + e160 + UNLOCK W=3.0 + STRAT + c2a
  │            (byte-exact cosmorin 0.535 W3 stack; protects weak_group & lib_max >= 0.825)
  │
  ├─► Stage 2: neon17_12arch_fdb (12-architecture R2-25 KEEP1 fusion, lib_max < 0.80)
  │
  └─► Stage 3: Our 5-Family Physics-Heavy Overlay (H25a / H25b, Fail-Closed)
        ├── Class-1 & APEX Lock: library_max >= 0.80 or apex_hit -> untouched
        ├── All-10-Adduct FPNet@100 PubChem Recall Expansion ([-3.5, +5.0] ppm, tautomer-IK14 dedup)
        ├── 5 Orthogonal Forward-MS2 Families (all fine-tuned/trained strictly on train.parquet):
        │     1. GLACIER-ft 5-fold Soup (FP32, Same-Formula InfoNCE, 6 Pos adducts)
        │     2. ICEBERG-ft 5-fold Soup (FP32, Same-Formula InfoNCE, 6 Pos adducts)
        │     3. FIORA-PosNeg 5-fold Contrastive Soup (zero-NIST FIORA-OS-v1, Pos + Neg)
        │     4. Pos-GLACIER 2-model timsTOF-native (v2-contrastive + v3-ext, 0% MSG, 0% NIST)
        │     5. Neg-GLACIER 4-model Ensemble (v1..v4, 0.01 Da exact-mass subgraph GNN, all Neg adducts)
        ├── R2-25 KEEP1 Fusion: -log(1 + rank) + 0.35 * mean_Hybrid_ZRRF (same-formula slots 1..24 only)
        ├── H21b Rank-2 Rescue: insert outside PubChem cand at Rank-2 if >=2 families beat top[1:3] by >=0.05
        └── [H25b only] Strict 3-Family Unanimous Pos R1 Swap (cap=20, swap-only, d=0.12/0.08/0.08)
```

### Summary of Our 5 Custom-Trained / Fine-Tuned Physics Models

| Family | Architecture & Pretraining | Fine-Tuning / Training Recipe (100% `train.parquet`, Zero NIST) | Adducts Covered | Offline Unseen Benchmark |
|---|---|---|---|---|
| **1. `GLACIER-ft` Soup5** | GLACIER (`ms-pred`, 15.1M) | 5-fold head-only (`inten_encoder/decoder/output_map`), pure FP32, `0.5*(1-sqrt_cos) + 0.5*InfoNCE(tau=0.05)`, EMA 0.999, weight-averaged soup | 6 Pos (`[M+H]+`, `Na`, `K`, `NH4`, `-H2O`, `-2H2O`) | `C1=0.521, C2=0.466` (327 Pos mols) |
| **2. `ICEBERG-ft` Soup5** | ICEBERG `IntenGNN` | 5-fold head-only, pure FP32, Same-Formula InfoNCE (`tau=0.05`), weight-averaged soup | 6 Pos | `C1=0.476, C2=0.419` (327 Pos mols) |
| **3. `FIORA-PosNeg` 5f Soup** | `FIORA-OS-v1` (`MSnLib v7`, zero-NIST) | 5-fold contrastive head fine-tune on 50k Pos + 30k Neg queries (`n_decoys=5`, `tau=0.05`, 0.02 Da sqrt-cos), weight-averaged into 1 fast soup | `[M+H]+`, `[M-H]-` | `C2=0.472, C3=0.471` (`+0.047` C2 vs ZS) |
| **4. `Pos-GLACIER` 2-model** | Custom 0.01 Da 1/2-bond subgraph GNN | Trained **100% from scratch** on `train.parquet` timsTOF (`v2-contrastive` + `v3-ext`, 0% MassSpecGym, 0% NIST) | All Pos adducts | `0.5237` timsTOF unseen MRR |
| **5. `Neg-GLACIER` 4-model** | Custom 0.01 Da 1/2-bond subgraph GNN (4.08M) | Trained **100% from scratch** on 113k Neg `train.parquet` mols (`v1/v2/v3/v4` weights `0.20/0.25/0.35/0.20`), `spectral_entropy_sim` (0.01 Da / 20 ppm) | All Neg adducts (`[M-H]-`, `HCOO`, `CH3COO`, `-H2O`, `Cl`) | `0.5660` timsTOF Neg MRR |

---

## 4. Complete Public vs. Private LB Ablation Table

![Public vs Private LB Progression](figures/fig1_public_vs_private_progression.png)

Every row below is an actual scored Kaggle submission:

| Variant | Ref | Key Change | Public LB | **Private LB** | Δ Private vs `0.532` |
|---|---|---|---:|---:|---:|
| `H20d` v3 | `59701267` | OOF linear stacker + unguarded ConsSwap on `0.531` | `0.500` | `0.361` | `-0.009` |
| `H22` v4 | `59646918` | 5-fold LGBM Meta-Reranker (overwrote R1–25 from `pre_npx`) | `0.502` | `0.369` | `-0.001` |
| Public `0.532` Repro | `59656483` | `cosmorin` 0.532 (`0.531` + `neon17_12arch_fdb`) | `0.532` | `0.370` | `0.000` |
| `H23e` v2 | `59845052` | `0.532` + `w_r2=0.20` + loose Pos swap `d=(0.10,0.05,0.05)` | `0.531` | `0.370` | `0.000` |
| `H23b` v2 | `59817469` | `0.532` + Pillar-2 R2–25 (`w=0.20`) + `H21b` Rank-2 Rescue (`r1_moved=0`) | `0.532` | `0.371` | `+0.001` |
| `H23c` v2 | `59819674` | `0.532` + FIORA proxy + Neg/Dual swap + `w_r2=0.25` + `H21b` | `0.531` | `0.371` | `+0.001` |
| `H23d` v2 | `59819643` | `H23c` + 3-Family Pos swap (`d=0.10/0.05/0.05`) | `0.532` | `0.372` | `+0.002` |
| `H24a` v2 | `59847506` | `0.532` + 5-Fam (`+Pos-GLACIER`) + Tier-2 loose 7-model swap | `0.531` | `0.372` | `+0.002` |
| `H23f` v2 | `59845094` | `0.532` + **Physics-Heavy `w_r2=0.35`** + **strict Pos swap `d=(0.12,0.08,0.08)`** | `0.533` | `0.373` | `+0.003` |
| **`H25a` v3 (Slot 2)** | **`59868120`** | **`0.535` W3 + `neon17` + 5-Fam `w_r2=0.35` `KEEP1` (`r1_moved=0`) + `H21b`** | `0.533` | **`0.384`** | **`+0.014`** |
| **`H25b` v2 (Slot 1)** | **`59871279`** | **`H25a` + strict 3-Family Pos swap (`d=0.12/0.08/0.08, cap=20`)** | **`0.535`** | **`0.385`** | **`+0.015`** |

---

## 5. What Did NOT Work (and Why We Dropped Them)

![Model Benchmarks and Private LB Waterfall](figures/fig3_model_benchmarks_and_ablation.png)

- **Learned OOF Stackers (`LogisticRegression` / `LightGBM`):** Fit on a 400-molecule split with external-library leakage and shifted polarity ratios → looked `+0.030` offline but lost `-0.030` Public / `-0.009` Private.
- **`DreaMS-GINE` Bi-Encoder (`v1`–`v4`, trained on all 275k `train.parquet` compounds with 3× NP upweighting + unfrozen top-3 DreaMS layers):** Compressing MS/MS spectra into a single 1024-d vector lost `0.01 Da` peak alignment; standalone `C2 MRR = 0.161` vs `0.466–0.472` for forward-MS2 models. Dropped before submission.
- **Full-Backbone `FIORA` & Full-Backbone `GLACIER` (3-fold soup):** Full-backbone FIORA had `corr = 0.9974` with the 5-fold head-only soup; full-backbone GLACIER 3-fold soup (`C1=0.520, C2=0.462`) tied head-only 5-fold soup (`C1=0.521, C2=0.466`). Kept the proven 5-fold soups.
- **Class-3 De Novo Generation (`Spec2MolGen`, `MARLIN`, `Edit-Selector`):** Closed after forensic audits showed encoder collapse and gallery parent recall of only `1/62` at Tanimoto `>= 0.60`.

---

## 6. Exact Reproduction Guide

### 6.1 Environment & Repository Setup
```bash
git clone https://github.com/RomThichUongCola/CASMI-2026.git
cd CASMI-2026
# Python 3.12+ managed via uv
uv sync
```

### 6.2 Training Scripts (All 5 Custom Physics Families)
All checkpoints were trained strictly on competition `train.parquet` (key-disjoint 5-fold via `crc32(inchikey14) % 5`, zero NIST):

1. **`GLACIER-ft` 5-fold soup (`glacier_h20_soup5_inten_fp32.pt`):**
   ```bash
   uv run python experiments/glacier/finetune_glacier_infonce.py --fold 0..4 --n-queries 15000 --n-decoys 3
   ```
2. **`ICEBERG-ft` 5-fold soup (`iceberg_h20_soup5_inten_fp32.pt`):**
   ```bash
   uv run python experiments/iceberg/finetune_iceberg_infonce.py --fold 0..4 --n-queries 15000 --n-decoys 3
   ```
3. **`FIORA-PosNeg` 5-fold contrastive heads (`fiora_h20_f0..f4_contrastive_fp16.pt`):**
   ```bash
   uv run python experiments/h20_stacker/finetune_h20_contrastive_head.py --fold 0..4 --n-pos 50000 --n-neg 30000 --n-decoys 5
   ```
4. **`Pos-GLACIER` (`pos_glacier_v2_contrastive_ema.pt`, `pos_glacier_v3_ext_ema.pt`):**
   ```bash
   uv run python scripts/train_pos_glacier_v2_physfix.py
   uv run python scripts/train_pos_glacier_v3_ext.py
   ```
5. **`Neg-GLACIER` 4-model ensemble (`neg_glacier_v1..v4_ema.pt`):**  
   Trained with `src/casmi/neg_glacier.py` (`NegGLACIERNet`, 0.01 Da exact-mass 1/2-bond subgraph GNN).

### 6.3 Building & Verifying the Final Submission Notebooks (`H25a` & `H25b`)
1. Pull the two verified public base notebooks (`cosmorin/how-to-reach-0-535-in-casmi26-w3-rule-full-code` and `cosmorin/how-to-reach-silver-casmi26-0-532-reproduction`) and build `H25a` & `H25b`:
   ```bash
   PYTHONPATH=scripts uv run python scripts/build_h25a_notebook.py
   ```
   This generates:
   - `kaggle/phase-h25a-0535-w3-neon17-p2/` (`46 cells`, `34 datasets`, `972,966 bytes < 1 MB`)
   - `kaggle/phase-h25b-0535-w3-neon17-h23f/` (`46 cells`, `34 datasets`, `972,911 bytes < 1 MB`)
2. Run static & structural verification (byte-exact base parity, SHA-256 integrity, AST & `ruff --select F,E9` undefined-name/import audit):
   ```bash
   uv run python -m unittest -v tests/test_h23_notebooks.py
   uv run ruff check scripts/build_h24a_notebook.py scripts/build_h25a_notebook.py
   ```
3. Push & run on **Kaggle GPU T4 (Internet OFF)**:
   ```bash
   kaggle kernels push -p kaggle/phase-h25b-0535-w3-neon17-h23f -t 14400
   kaggle kernels push -p kaggle/phase-h25a-0535-w3-neon17-p2 -t 14400
   ```
   - **Commit Smoke Check (~20–25 min on 12 visible molecules):** Runs a live 4-molecule CUDA self-test verifying all 5 physics families load and score on GPU (`[H25b-DRYRUN] PASS`) while leaving `submission.csv` byte-identical to the base.
   - **Hidden Test Rerun (400 molecules):** Runs end-to-end inside Kaggle's 9h T4 limit with fail-closed error handling and atomic CSV writes.

### 6.4 Attached Kaggle Datasets (34 Datasets + 1 Competition + 1 Kernel Source)
- **Competition:** `enveda-CASMI26-molecule-id-mass-spectra`
- **Public 0.535 + `neon17` base (24 datasets + 1 kernel):** Exact inputs of `cosmorin/how-to-reach-0-535-in-casmi26-w3-rule-full-code` + `cosmorin/casmi26-neon-3neural-scorers` + `popwenman/casmi26-scorer-train-v80`
- **Our 10 overlay datasets:**
  - `ahmedberatozer/casmi26-fiora-os-v1`
  - `ahmedberatozer/casmi26-pubchem-tier`
  - `nguynhucng/casmi26-fiora-h20-5fold` *(contains `fiora_h20_f0..f4_contrastive_fp16.pt`, `glacier_h20_soup5_inten_fp32.pt`, `iceberg_h20_soup5_inten_fp32.pt`)*
  - `nguynhucng/casmi26-h2-posiso-runtime`
  - `nguynhucng/casmi26-neg-glacier-v1-ckpt`, `-v2-ext-ckpt`, `-v3-entropy-ckpt`, `-v4-physfix-ckpt`
  - `nguynhucng/casmi26-pos-glacier-v2-contrastive-ckpt`, `-v3-ext-ckpt`

---

## 7. Credits & Acknowledgments

We gratefully acknowledge the competition organizers (**Enveda** / **David Healey** & **Marie Killian**) and all community notebook & dataset authors whose open work formed Stage 1–2 of this pipeline:

- **Khang Truong** (`khangtruong-ui`) — original **`UNLOCK W = 3.0`** rank-1 consensus rule (`enveda-casmi-2026` Phase 8/9).
- **cosmorin** (`cosmorin`) — independent `0.535` W3 reproduction notebook (*`how-to-reach-0-535-in-casmi26-w3-rule-full-code`*), `0.532` reproduction (*`how-to-reach-silver-casmi26-0-532-reproduction`*), and the 8 self-trained neural scorers (`casmi26-neon-3neural-scorers` / `neon17_12arch_fdb`).
- **Saner Turhaner** (`sanpier`) & **Ozer Tuu** (`ozertuu`) — `0.531` Neural Rank-1 Swap on ICE-blind lists (*`casmi26-lb-0-531-neural-rank-1-swap`*) and spectrum model v1.
- **Mr. Liang** (`jnliang`) — `e160` 6-model KEEP1 isomer fusion + STRAT (*`casmi-e160-0524-strat-keep1-6p-h1n1`*) and forward-fragmentation scorers (`V7 CrossPhys`, `V7-xinst`, `V9`, `V10`, `V11`).
- **Yunlong** (`yunlong`) — `TOP_NEIGHBOURS = 12` analog channel setting (*`casmi26-v111-v524-nb12`*).
- **José Pedro Solano** (`josepedrosolano`) — base `V66AG` pipeline and analog channel (*`casmi26-v66ag`*), plus **dennis6886** for the public reproduction.
- **Mizero Lucky Gall** (`mizeroluckygall`) & **banany338** (`banany338`) — readable `0.532` explainers and ablation notes (*`casmi26-twelve-model-rank-2-25-fusion`*, *`casmi26-0-532-explained-small-experiments`*).
- **Ahmed Berat Özer** (`ahmedberatozer`) — open packaging of `FIORA-OS-v1`, `GLACIER`, `ICEBERG`, and `casmi26-pubchem-tier`.
- **Dmitrii Gluzdov** (`dmitriigluzdov`) — `casmi26-fold-safe-fpnet`, natural-product knowledge table, and PubChem popularity prior.
- **Ishan Karnick** (`ishankarnick`) — virtual tier (`vt0`, `vtlp`, `vtpid`), weak-group stratification, and `casmi-scorer-x1full`.
- **Upstream dataset & scorer contributors:** **popwenman** (`casmi26-scorer-train-v80`), **bgunshui** (`casmi26-scorer-v2-model`), **Samar Talwar** (`casmi-2026-spectral-library-massbankharmonized`), **taeyangg4** (`casmi26-extlib-gnps-full`, `casmi26-fr3to25-clean`), **Koushik Rudra** (`koushikrudra`), **Shalu Kumari** (`shalukumari456`), and **Aditya Raj** (`adityaraj0612`).
