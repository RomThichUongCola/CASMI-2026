---
title: "Phase F1 (0.347) and G1 (0.347) LB crash root cause: Stage-5 w_x=1.5 unlocked Rank-1 wiped out APEX/E180X/NPX/UNIQ/VT"
author: Nguyenhuucong
date: 2026-11-28
branch: main
id: l-905f73d2
scope: repo
status: active
src: agent
---

## Decided
- Phase F1 (`59030532`, Stage-5 Post-VT `SpecCrossRanker-v1-full` `w_x=1.5, k=3.0, lock_top1=False` on `library_max < 0.78`) scored **`0.347`** (`-0.162` vs `0.509`).
- Phase G1 (`59030534`, F1 + `Spec2MolGen-v2-EMA` tail injection ranks 21..25) scored **`0.347`** (identical to F1 -> de-novo tail caused `0.000` regression!).
- Forensic audit verified `speccrossranker_infer.py` is 100% bit-exact to training (`MAX_DIFF=0.0`, `ProcessPoolExecutor` `0/100` diffs) and `speccrossranker_v1_full.pt` scores **`0.7730` MRR@25 (`Top1=0.6400`)** on real `timsTOF` (`enveda-np-examples`)!
- **Exact Root Cause**: In `0.509`, `66.75%+` of molecules are already at Rank 1 via 14 stacked post-Stage-4 overlays (APEX external spectral libraries, Mass-Rank-1, Physical MetFrag, NNET, APRIOR, UNIQ, NPX, E180X synthetic-library demotion, VT). Running Stage-5 AFTER all 14 layers with `w_x=1.5 > w_base=1.0` and `lock_top1=False` on `library_max < 0.78` overwrote Rank 1 on ~75% of molecules — destroying APEX external matches and promoting memorized `enveda-180` synthetics back over E180X/NPX natural products!

## Tried and ruled out
- NEVER run a heavy (`w_x >= 1.0`) `lock_top1=False` neural reranker AFTER Cells 14-25 (APEX/NPX/E180X/UNIQ/VT).
- NEVER benchmark a Stage-5 reranker only against `v1+v80` (`0.468`) — `0.509` has +0.041 of orthogonal non-neural layers (APEX, E180X, NPX, UNIQ, VT) that Stage-5 must NEVER undo!

## Watch out
- To improve `0.509` cleanly:
  1. Either inject `SpecCrossRanker-v1-full` (`100% refit_full`, 0% Class-1 blind spot) gently (`15%-25%`) into **Stage-4 Cell 9** BEFORE all 14 downstream layers (unlike E1 which used `fold0` at 40%!),
  2. Or if running at Stage 5, **STRICTLY lock Rank 1 (`lock_top1=True`) AND respect E180X (never promote `enveda-180` synthetics)** with gentle `w_x=0.30-0.40` on ranks `2..25`, plus `VT`-style Rank `2..6` de-novo insertion (`Spec2MolGen-v2-EMA`) strictly on non-APEX, non-C1 low-confidence Class-3 queries!
