---
title: "APRIOR 2.0 & Core 0.505 / UNIQ offline audit"
author: Nguyenhuucong
date: 2026-11-24
branch: main
id: l-2d6ae59c
scope: repo
status: active
src: agent
---

## Decided
- `APRIOR 2.0` (`scripts/build_aprior2_stack.py`): expand `_AP_OBS` from 4 to 6 adducts (`[M+H]+`, `[M-H]-`, `[M+CH2O2-H]-`, `[M+Na]+`, `[M+NH4]+`, `[M-H2O+H]+`), use sparse `float32` `feat_v2` (2048 Morgan count + 167 MACCS + 22 SMARTS + 19 descriptors) + native `lgb.train`, train `[M+H]+` and `[M+CH2O2-H]-` on `enveda-180 + other_both` (`0.8126` vs `0.6446`, `0.8979` vs `0.8649` held-out AUC on `250 enveda-np-examples`), and `[M+NH4]+` / `[M-H2O+H]+` on `has_pos`-conditioned NP libraries (`0.8550` and `0.8389` AUC).
- Move `UNIQ` (Cell 40) verbatim AFTER `E180X` (Cell 44) so Tier-A synthetic demotions and `NPX` Rank-1 swaps occur before `UNIQ` resolves duplicate Rank-1 leaders.
- `UNIQ` + `SpecGraphNet-v2` (`blend05 = z(zcos) + 0.5*z(fptan)` with `gap`, `delta >= 0.1`) achieved `1.0` owner accuracy (`16/16`, `+0.09091` mean RR gain) on 22 Fold-0 isomer collision pairs (`artifacts/uniq_v2/core_0505_audit.json`).

## Tried and ruled out
- Training `[M+Na]+` on non-`enveda-180` libraries (`0.5499` vs `0.5932` on `enveda-np-examples`) or `[M-H]-` on mixed libraries (worse logloss due to negative-mode base-rate mismatch): keep `enveda-180` for `[M-H]-` (`0.8390`) and `[M+Na]+` (`0.5932`).
- Symmetric `w_neg=1.0` on Fold-0 `3-spectra/mol` subsampling hurt `APRIOR 1.0` (`0.44359` vs `0.44482`), whereas 6-adduct `APRIOR 2.0` + `w_neg <= 0.3` beat both base and `APRIOR 1.0` on Fold-0 (`0.44548–0.44570`) and improved `sub3_mean` `pair_win` (`0.50115–0.50391` vs `0.49691`) and `pure_mrr25` (`0.20288` vs `0.19274`) on `enveda-np-examples`.

## Watch out
- `N-1c` (Cell 25) only reads `[M+H]+` and `[M-H]-`, skipping `6.4%` (`16/250`) of `enveda-np-examples` and `9.33%` (`28/300`) of Fold-0.
- Never push/submit `APRIOR 2.0` before `58844213` (`NPX 2.0 + E180X 1.2`) finishes scoring so `--base {npx2,0505}` is chosen cleanly.
