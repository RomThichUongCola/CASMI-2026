---
title: "Phase D1 (0.487) & Phase D2 (0.483) LB results — monotonic drop with Stage 4 Cell 9 replacement"
author: Nguyenhuucong
date: 2026-11-27
branch: main
id: l-7a4eec14
scope: repo
status: active
src: agent
---

## Tried and ruled out
- Phase D1 (`58971865`, Exact VT + Stage 4 `20v1+20v80+35sgn2+25sgn35`): `0.487` (`-0.022` vs `0.509`).
- Phase D2 (`58971872`, Exact VT + Stage 4 `20v1+15v80+30sgn2+20sgn35+15SpecMolGNNv1`): `0.483` (`-0.026` vs `0.509`).
- Pattern across ALL 4 Stage 4 submissions on the exact same `0.509` notebook:
  - `58872756` / `58938608` (`50v1 + 50v80`, untouched Cell 9): `0.509`
  - `58915687` (`25v1 + 25v80 + 50x1full`): `0.489` (`-0.020`)
  - `58971865` (`20v1 + 20v80 + 35sgn2 + 25sgn35`): `0.487` (`-0.022`)
  - `58971872` (`20v1 + 15v80 + 30sgn2 + 20sgn35 + 15gnn`): `0.483` (`-0.026`)
- Diagnostic kernel `nguynhucng/casmi26-diag-d1-smoke` (`COMMIT_MODE='smoke'`) is currently running on Kaggle T4 to inspect exact Cell 9–25 behavior before any Phase E submission.
