---
title: "Phase H5 & H6 on clean 50/25/25: SpecCrossRanker-v7-timsTOF-RealIso + GLACIER/ICEBERG on Top-12 outsiders"
author: Nguyenhuucong
date: 2026-12-01
branch: main
id: l-727bff21
scope: repo
status: active
src: agent
---

## Decided
- Trained `SpecCrossRanker-v7-timsTOF-RealIso` (`28,000` mols: 65% real Bruker `timsTOF` + 35% Orbitrap/QTOF, 10 hard REAL same-formula isomers + 5 positional isomers per mol, strictly excluding all 400 clean 50/25/25 val keys). Uploaded to `nguynhucng/casmi26-speccrossranker-v7-timstof-ckpt`.
- Built **Phase H6** (`phase_h6_overlay.py` + `phase_h6_top12_model_bundle.pkl`): locks Stage-1 (`mol_lib_max >= 0.85`) + Stage-7 `ExtLib2` (`pre_apex_extlib[0] != pre_aprior[0]`), scores Top-25 + Outsiders with `SpecCrossRanker-(v4, v6, v7)`, runs `GLACIER` + `ICEBERG` forward-MS2 simulation on Top-12 `v7`-ranked outsiders (`~86s` reusing `/kaggle/working/ice_site`), reranks with 3-model ensemble (`0.40*PLR + 0.40*HGB + 0.20*5-seed MLP`), and injects Pure-C3 `v7`-guided tail in Ranks 24..25.
- Clean 50/25/25 5-fold OOF progression: `0.512 = 0.63955 (C1=0.92049, C2=0.38562, C3=0.33159)` -> `Phase H5 = 0.66831 (C1=0.92633, C2=0.43876, C3=0.38185)` -> `Phase H6 = 0.67295 (C1=0.92883, C2=0.45505, C3=0.37908)`.

## Watch out
- Previous `v4/v5/v6` models excluded all 1.15M `enveda-180` timsTOF spectra and only trained on synthetic 1-hop edits; including real `timsTOF` + real same-formula isomers in `v7` jumped standalone zero-shot C3 by `+0.034` to `+0.045` (`0.31211`).
- Scoring Top-12 `v7`-ranked outsiders with `GLACIER` + `ICEBERG` is critical so recovered outsiders compete for Ranks 1..5 instead of being trapped at Ranks 20..25.
