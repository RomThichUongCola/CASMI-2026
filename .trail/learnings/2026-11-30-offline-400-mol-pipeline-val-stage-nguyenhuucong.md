---
title: "Offline 400-mol pipeline val, stage cache, SpecCrossRanker-v3-Hard, and C2/C3 diagnostics"
author: Nguyenhuucong
date: 2026-11-30
branch: main
cost: { minutes: 36, tokens: 6621 }
id: l-0050ebdd
scope: repo
status: active
src: agent
---

## Decided
- Built and ran the full >10-cell `0.512` pipeline on a 100% zero-leak **400-mol offline validation set** (`nguynhucng/casmi26-offline-pipeline-val`: 40 C1 [10%] + 200 C2 [50%] + 160 C3 [40%]).
- Saved all 14 stage-boundary CSVs + `frozen_candidate_evidence.parquet` + `vt_lists.json` + `offline_val_metrics.json` in `artifacts/offline_pipeline_val/stage_cache_0512/` strictly for **offline validation** (competition submissions always run the full pipeline end-to-end).
- Trained `SpecCrossRanker-v3-Hard` (6 epochs on RTX 4080, `bs=96, gs=32`, warm-started from `v2_np_ema`, excluding all 3,110 zero-leak keys) and uploaded to `nguynhucng/casmi26-speccrossranker-v3-hard-ckpt`.
- Measured on Vast instance 63341987 (RTX 4060 Ti 8 GB, 34 SMs, 3.105 GHz max, 0.0522 USD/h,
  torch 2.5.1+cu124): bf16 matmul 8192^3 reaches **44.3-46.7 TFLOP/s**, and one full
  Spec2MolGen-v3 training step (35.6M params, d_model 512, 8 layers, batch 128-192, seq 48,
  fp32 AdamW + bf16 autocast) runs at **15.0-16.4 TFLOP/s = 34-36% of that measured ceiling**,
  i.e. 1550-1700 molecules/s or 73-80K tokens/s, 2.1-2.8 GB VRAM.
- Throughput is compute-bound and flat: 73.1K tok/s at seq 48 versus 73.6K tok/s at seq 96, so
  step cost per token holds from SMILES length 48 to 96.
- At 0.0522 USD/h this card costs **0.00347 USD per TFLOP-hour against 0.00630** for the
  4070 Ti SUPER that trained v3 on 2026-11-29 (33.14 TFLOP/s at 0.2089 USD/h). The 4060 Ti is
  1.8x cheaper per unit of model work and 2.2x slower in wall clock, the right trade for an
  18-epoch run that took 57 minutes on the bigger card.
- NEVER overwrite 0.512 Rank 1-3 or touch molecules promoted by Stage-7 ExtLib2 (`submission_pre_apex_extlib.csv` top-1 != post-ExtLib top-1).
- Any new candidate source (PubChemLite ±15ppm wide recall, Pure-C3 8-op de novo) MUST be strictly additive/gated (preserving 0.512 Rank 1-3 and locking both `library_max >= 0.65` AND ExtLib2-promoted molecules), following the exact `0.512` Cell 52 `VT_RULE` pattern (`fill=[3, 8]`, `kmax=1`).

## Tried and ruled out / Key numbers
- Kaggle LB updates: `Phase G5` (`59139047`) = `0.509`; `Phase H1` (`59140031`, `0.512` + High-Prec C3 Gate) = `0.511` (`-0.001`).
- Offline 400-mol `0.512` baseline (`submission.csv`): `Overall=0.31101`, `C1=0.97083`, `C2=0.24138` (`Hit@25=45.5%`), `C3=0.23309` (`Hit@25=43.1%`). Before VT (`submission_before_vt.csv`): `Overall=0.31538`, `C1=0.98750`, `C2=0.24413`, `C3=0.23642`.
- Per-stage wall-time on RTX 4080 + 128 CPU (~84m cold): `Engine 2` `828s`, `PubChem` `1000s` (4 workers), `Engine 1` `468s`, `GLACIER+ICEBERG+N1` `1158s` (`--bs 32`, CPU-starved), `Fusion/Audit/W40` `555s`, `Neural v80+v1` `~355s`, `N-1c` `178s`, `FR 3-25` `56.5s`, `APRIOR` `86.3s`, `UNIQ` `26.3s`, `NPX` `136s`, `NPF` `99.5s`, `VT` `371.6s`.
- Why rank-locked reranking looked flat: `library_max >= 0.85` separates C1 (`40/40 = 100%`) from C2 (`2/200`) and C3 (`6/160`). Locking Top-2/3 discards most MRR; unlocking Rank 1 (`lock_c23=0, w_x=1.00`) strictly when `library_max < 0.85` jumped `0.31101 -> 0.34604` (`C1=0.97083`, `C2=0.27323`, `C3=0.28086`), and `0.35280` on `submission_before_vt.csv` (`C1=0.98750`, `C2=0.27426`, `C3=0.29231`).
- Missing C2/C3 recall diagnostic (109 C2 + 91 C3 absent from Top-25): `Spec2MolGen-v3` (64 samples) + `NPScaffoldEditor` rescued `1/109` C2 and `7/91` C3 (`6` gen, `1` edit).

## Watch out
- Do not extrapolate 90%-C2/C3 offline gain blindly to LB without strict C1 gating (`library_max < 0.65` + margin) since LB has ~50% C1.
- Vast.ai `63289545` (RTX 4080) was destroyed; ultra-cheap `63332755` (RTX 3060, `$0.059/hr`, Vietnam) is currently active.
- detect_nvidia_caps has no 4060 Ti entry, so peak_tflops falls back to **100.0** and the MFU
  line the trainer prints is meaningless on this card. Use the measured GEMM ceiling instead.
- The same peak table mixes vendor **dense and 2:4-sparse** numbers: 4090 = 330 and 4070 Ti
  SUPER = 176 are sparse peaks, L4 = 121 and A100/H100 are dense. Consumer-card MFU from that
  table is 2x too low by construction.
- flash-attn is not installed in that image, so the flash_attn_2_varlen_packed mode the v3 run
  used is unavailable; the numbers above are the SDPA path.

In the code: scripts/bench_mfu_vast.py (new, reads no data, scores with the trainer compute_active_flops),
src/casmi/nvidia_kernels.py (_GPU_BF16_PEAK_TFLOPS), artifacts/bench_mfu_4060ti_2026-11-30.json.
- Offline val OOF gains from replacing `0.512` Rank 1-3 with Orbitrap-trained models DO NOT transfer to 100% Bruker timsTOF LB. Only additive insertion (Ranks 4-25) with strict Class-1 + ExtLib2 lock is safe.

## Tried and ruled out
- **torch.compile does not work on the pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime image**:
  inductor raises BackendCompilerFailed, Failed to find C compiler. The compiled_bucket_sdpa
  branch of the trainer therefore cannot run there; either install build-essential or pass
  --no-compile, which falls through to compute_loss_packed and its trimmed-SDPA fallback.
- Batch 256 at seq 96 OOMs on 8 GB and falls back to 128; 128-192 at seq 48-96 is the usable
  range, peaking around 2.8 GB.
- Phase H2 (ref 59173117) scored **0.433 LB (-0.079 vs 0.512)** despite +0.077 5-fold OOF on our 400-mol offline val (0.3085 -> 0.3852).
- Two exact causes:
  1. `mol_lib_max < 0.65` in `frozen_candidate_evidence.parquet` ONLY reflects Stage-1 `train.parquet`, NOT Stage-7 `ExtLib2` (GNPS/MassBank harmonized). Phase H2 therefore overwrote all Stage-7 ExtLib2 Class-1 promotions!
  2. Our 400-mol offline val C2/C3 spectra are Orbitrap/QTOF (same domain as `v4`/`v5` training), whereas the real CASMI-2026 test set is 100% Bruker timsTOF. Giving `v4+v5` 4x more weight than `sub_rr` (`0.512`) demolished `0.512`'s timsTOF-calibrated Rank 1-3.
