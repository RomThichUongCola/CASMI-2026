---
title: Submission 58844213 (NPX 2.0 + E180X 1.2) = 0.505
author: Nguyenhuucong
date: 2026-11-24
branch: main
id: l-a594880e
scope: repo
status: active
src: agent
---

## Decided
- `58844213` (`NPX 2.0 + E180X 1.2` on top of `0.505` NIST-clean) scored **`0.505`** (`SubmissionStatus.COMPLETE`, tied with `58783963` `0.505` NIST-clean).
- Use clean `0.505` NIST-clean (`--base 0505`) as the base for `APRIOR 2.0 + post-E180X UNIQ` (`nguynhucng/casmi26-0505-aprior2`).

## Tried and ruled out
- `NPX 2.0` (`50k/class`, `2048+MACCS+19`, 2-seed) + `E180X 1.2` (`+134,776` `np_superpool_v1` NP-Core keys) improved offline NP-likeness AUC & reduced false negatives 7x-18x, but yielded `0.505` (net `0.000` on public LB over `NPX 1.0 + E180X 1.1`).
