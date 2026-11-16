---
title: "The edit-selector branch is closed: no feature ranks the edit candidates, and two instrument faults made it look otherwise"
author: Nguyenhuucong
date: 2026-11-16
branch: main
cost: { minutes: 38, tokens: 178237 }
id: l-dc575c6a
scope: repo
status: active
src: agent
touches:
  - CLAUDE.md
  - artifacts/c3_edit_selector_seed0.json
  - artifacts/c3_edit_selector_seed1.json
  - artifacts/c3_edit_selector_seed2.json
  - artifacts/submitted.txt
  - docs/c3-edit-selector-result.md
  - docs/c3-edit-selector.md
  - scripts/c3_formula_constraint.py
  - scripts/eval_c3_edit_selector.py
  - scripts/eval_c3_sampler_coverage.py
---

## Decided

Close the Class-3 edit-selector branch, and do not build an LTR selector over
score/support/steps/mass-error/Tanimoto-to-parent. The falsification check that
`docs/c3-edit-selector.md` pre-registered passes (median 17-28 candidates per
hit, only 1 hit with a single candidate), but the gate that mattered -- same
sign on seeds 1 and 2 -- no feature clears. The decided artefact is
`docs/c3-edit-selector-result.md`.

## Tried and ruled out

Ranking the stored per-query candidate lists by anything other than the current
edit score. Delta MRR@25 seed0/seed1/seed2: support +0.012/-0.011/-0.016, mass
error -0.016/-0.004/-0.013, Tanimoto to parent -0.018/-0.004/-0.022, steps
0/0/0 (a no-op, not a measurement), MetFrag-lite spectral score on protonated
spectra +0.021/+0.002/-0.038. Also ruled out `casmi.frag_rescore` as the scorer
for a future attempt: it separates isomers within one formula, has no carrier
for dimer adducts, and the edit lists span formulae.

## Watch out

Two faults made the branch look different from what it is.

`fragment_levels` calls an `njit(cache=True)` kernel. Running `python
scripts/x.py` with the REPOSITORY ROOT off `sys.path` makes numba unable to
reload the cached module, so it returns None for every candidate, every score
becomes None, the sort is a no-op, and the selector prints `delta = 0.0000`.
That reads as "no effect" and is actually a dead instrument. The first run of
this session produced exactly that number.

`scripts/build_timstof_holdout_keys.py` slices `[:192]` off a key-sorted
parquet, so every timsTOF query key starts with AAA while the gallery is
uniform A-Z. Sorting candidates lexicographically promotes the truth to rank 1
in 38/41 hits and lifts MRR 0.0968 -> 0.2057 against a 0.2135 ceiling. Any
selector keyed on InChIKey order wins falsely on this split. The rates are
still fine because the key is a hash; the selection experiments are not.

In the code: `src/casmi/frag_rescore.py`, `scripts/eval_c3_edit_selector.py`,
`scripts/build_timstof_holdout_keys.py`, `artifacts/c3_edit_selector_seed{0,1,2}.json`
