---
title: "NVIDIA FlashAttention-2 readiness, train chemical shift, and NPScaffoldEditor + frag_rescore zero-leak benchmark"
author: Nguyenhuucong
date: 2026-11-28
branch: main
id: l-0751aa83
scope: repo
status: active
src: agent
---

## Decided
- Built NVIDIA Ampere/Ada (`sm_80+`) kernel suite in `src/casmi/nvidia_kernels.py` + unpadded Varlen FlashAttention-2 packing in `src/casmi/spec2mol_gen.py` (`compute_loss_packed`, removing ~74.1% `<pad>` waste measured on `train.parquet`) and `src/casmi/speccrossranker.py` / `src/casmi/specgraphnet_v3.py`. Parity tests confirmed exact equivalence (`Spec2MolGen` `loss_diff=0.00e+00`, `grad_diff=1.19e-07`; `SpecCrossRanker` `diff <= 3.58e-07`).
- Built `scripts/train_spec2mol_gen_v3_nvidia.py` and `scripts/train_speccrossranker_v2_nvidia.py` with non-dimer adduct prioritization, synthetic `enveda-180` capping/downweighting (`e180` has `O=2.40, N=3.29, 33.7% Hal, 27.0% S, 28.6% dimers` vs `enveda-np-examples` `O=5.80, N=1.10, 5.2% Hal, 3.6% S, 3.57 rings`), and symmetric `timsTOF` grass-peak noise augmentation (`augment_peaks_timstof_np`).
- Built `src/casmi/np_scaffold_editor.py` (O(1) delta-mass NP biosynthetic transforms + MMPA swaps over 285K zero-leak LOTUS/COCONUT/GNPS scaffolds) + `frag_rescore` physical bond-cleavage scoring.
- Fixed validation sampling order across `v3` scripts: unsorted `head()` picked `enveda180_novel` with weird in-source fragment adducts (`[M-H4O2+H]+`), so always prioritize physiological NP adducts (`msnlib`, `massbank_open_nov`).

## Tried and ruled out
- Phase G2 (`59046740`) scored `0.507` (-0.002 vs `0.509`) from blindly inserting 4 `Spec2MolGen-v2-EMA` candidates at Ranks 4..7 without `Spec2MolGen-v3` or score-gating against Class 2 Ranks 4..10.

## Watch out
- Hybrid `Spec2MolGen-v2-EMA + NPScaffoldEditor + frag_rescore` on 100% zero-leak 60-query NP val (`artifacts/true_zero_leak_c3_val/hybrid_editor_frag_eval.json`) jumped:
  - `formula`: recall `0.150 -> 0.1667`, MRR@25 `0.07352 -> 0.09083` (`+frag_rescore`: **`0.09917`**).
  - `mass_only`: recall `0.0667 -> 0.1000`, MRR@25 `0.04722 -> 0.08056` (+70.6% relative!).
