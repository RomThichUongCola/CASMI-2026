---
title: "The public 0.510 trainret overlay is dead code, and its rule loses MRR anyway"
author: Nguyenhuucong
date: 2026-11-17
branch: main
cost: { minutes: 35, tokens: 250790 }
id: l-8e8cf2a8
scope: repo
status: active
src: agent
touches:
  - docs/c3-edit-labels.md
  - scripts/build_c3_edit_dataset.py
  - scripts/build_c3_edit_labels.py
  - scripts/compact_c3_edit_dataset.py
  - scripts/eval_c3_edit_head.py
  - scripts/eval_c3_edit_head_blend.py
  - scripts/train_c3_edit_head.py
  - docs/frontier-diff-2026-11-17.md
  - scripts/build_trainret_store.py
  - scripts/calibrate_trainret.py
---

## Decided

Do not build the train-spectrum retrieval overlay that docs/frontier-diff-2026-11-17.md named as
the one missing layer. Both halves of that document's conclusion are refuted.

First, the public notebook's cell cannot run. In gloriachen0816/casmi26-0510-trainret, line 123 of
cell 26 puts `def _insert(smis, new, idx):` on the same physical line as a trailing comment, so the
function is never defined. The orphaned body (lines 124-130) is absorbed into the enclosing
`for r in te.itertuples(index=False)` loop, confirmed by AST: that loop's body statement line
numbers are [109, 110, 124, 126, 127, 128, 129, 130]. Line 124 loads `new`, which is never assigned
anywhere in the function, so the query-collection loop raises NameError on the first test row;
lines 180, 183 and 186 also call the undefined `_insert`. The cell's own try/except catches it,
prints a traceback and leaves submission.csv untouched. The layer contributes zero to the 0.510
score, so the 0.492 vs 0.510 gap has no explanation in this diff.

Second, the rule is negative even if it ran. Applied verbatim (top 3 structures by cosine, at least
6 shared peaks, dedup by SMILES string, cap 25) to the 400-molecule holdout with the real recorded
ranks, MRR falls 0.8054 to 0.7285, delta -0.0769, 95% CI [-0.098, -0.058]: 0 molecules improve and
65 get worse. Restricting queries to precursor <= 500 Da, which drops the dimer rows the hidden test
does not have, leaves -0.0050, still 0 better and 7 worse. Of the 137 molecules with headroom the
rule rescues none; of the 263 already correct at rank 1 it breaks 37. 359 of 575 interventions are
no-ops because the retrieved structure is already in the candidate list.

The pre-registered gate fails at every threshold: precision among fires is 0.897 [0.890, 0.904] at
cosine 0.97, peaks at 0.944 near 0.995, and is 0.939 at 0.9999. It never reaches 0.95.

## Tried and ruled out

Tautomer and stereochemistry are not why the misses happen: rescoring identity with the
competition's own metric key (strip stereo, canonicalise tautomer) flips zero labels out of 400.
Byte-identical binned peak lists are not it either: only 7 of 400 best hits share the exact bin
array. The real cause is that the wrong class generates the highest cosines. Precision falls as
cosine rises, 0.900 then 0.692 then 0.633 across the bands starting at 0.80, 0.90 and 0.97 on the
PART subset whose reference is kept; genuine re-measurements of the same compound scatter at
0.85-0.95 because measurement variance is real, while a different structure at the same precursor
can sit above 0.97. A higher threshold therefore selects harder for the error class, and no sweep
over cosine can fix a mechanism of that shape.

## Watch out

Using `f"{tau:.2f}"` as a JSON dict key silently collides: 0.995, 0.999 and 0.9999 all format to
"0.99" or "1.00" and overwrite each other, so a threshold table can lose the row you care about
with no error raised. Use `{tau:g}`.

A holdout built from train.parquet leaks this rule outright: the truth's own spectrum is in the
reference set and cosine reads 1.0. The honest protocol excludes exactly the query row but keeps
the molecule's other spectra, which is what the PART group already does. In that holdout 30.5% of
PART molecules have rows == n_query, meaning every row was dropped as a query and no reference
remains, so those molecules behave like Class 2 and depress the group's measured precision.

In the code: scripts/build_trainret_store.py, scripts/calibrate_trainret.py,
scripts/sim_trainret_holdout.py, scripts/replay_trainret_holdout.py and
scripts/audit_trainret_identity.py, with outputs under artifacts/c3_trainret_store/,
artifacts/c3_trainret_calibration.json, artifacts/c3_trainret_replay.json and
artifacts/c3_trainret_replay_mono.json. Full write-up in
docs/trainret-calibration-2026-11-17.md.
