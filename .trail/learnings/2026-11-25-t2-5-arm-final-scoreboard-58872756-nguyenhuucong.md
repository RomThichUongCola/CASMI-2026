---
title: "T2 5-arm final scoreboard: 58872756=0.509 NIST-clean best; 58885339=0.505"
author: Nguyenhuucong
date: 2026-11-25
branch: main
id: l-d10dd5ae
scope: repo
status: active
src: agent
---

## Decided
- Complete 5-arm Tầng 2 LB results (`scripts/build_0509_nistclean.py`, `scripts/build_0509_vt_sgnv2_npf.py`, `scripts/build_t2_suite.py`):
  - `58872756`: **`0.509`** (`0.509` NIST-clean baseline — new verified NIST-clean frontier!)
  - `58873496`: **`0.505`** (`0.509` + `NPF` + `VT c1=1.25` + `SGN-v2` with `0.5*fp`)
  - `58878683`: **`0.505`** (`0.509` + `NPF` + `VT Deep4 K=90, NK=80, fill=[2,10], c1=1.25, SGN-v2 w=0.30`)
  - `58878700`: **`0.389`** (`PoolScale` `tz` `_sd = max(_tf) - _mu` bug)
  - `58885339`: **`0.505`** (`Ozertuu` + `NPF` + `E180X 1.1` + 4-scorer `VT c1=1.25, fill=[2,10], SGN-v2 w=0.25`)

## Tried and ruled out
- Bundling `NPF` + `c1=1.25` + `SGN-v2` (with weak `0.5*fp` head) consistently dropped `0.509 -> 0.505` across `58873496`, `58878683`, and `58885339`.
