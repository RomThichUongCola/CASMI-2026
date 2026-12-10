# Class-3 msBuddy formula partition

Run date: 2026-11-12.

## Hypothesis

The base Class-3 list already contains a useful candidate set, but its order is
not optimized for the predicted molecular formula. A stable top-5 formula
partition should move formula-supported candidates forward without dropping or
duplicating any structure. The rule must use precursor m/z, declared adduct and
MS/MS peaks only; it must not read truth formula, evaluator neutral mass or
hidden keys.

## Formula evidence

`data/raw/test.parquet` contains 1,213 spectra for 400 molecules, all declaring
`timsTOF`. I ran msBuddy `1.0.0` with:

- `qtof` instrument profile;
- candidate tolerance `5 ppm`;
- MS/MS tolerance `10 ppm`;
- halogen candidates enabled;
- batch size `64`.

The resulting per-spectrum file has 1,213 rows and the per-molecule top-5
aggregation has 1,993 rows across all 400 molecules. The aggregation ranks
formulas by reciprocal rank across spectra, with support count and best rank as
deterministic tie-breakers.

## Offline evidence

The existing proxy evaluator is the only labeled comparison for this rule:

| Rule | Recall@25 | Top-1 | MRR@25 |
|---|---:|---:|---:|
| Base order | `5/31` | `1/31` | `0.057943` |
| Stable top-5 partition | `5/31` | `2/31` | `0.099707` |

Paired delta `+0.041764`, 95% CI `[+0.001235, +0.098423]`; four queries improve
and none worsen. On the timsTOF seed 0/1 generated lists and MassBank A/B
splits, the same rule does not change recall. The candidate set is preserved.

The external timsTOF mixed-list artifact is neutral in the measured seed 0/1
runs because the formula evidence overlaps few post-generation candidates.
This is therefore a reranker after the real candidate pipeline, not a
replacement for the candidate generator. The visible test has more overlap
(8,565 matching candidate rows), so the end-to-end smoke must validate the
ordering and contract before any submission.

## Test artifact

On the saved 400-molecule test candidate report, the qtof formula partition
matches candidate formulas in 392 molecules and reorders 135 of 400 mixed
candidate lists. No candidate is removed, added or duplicated; the exact
candidate multiset is unchanged.

Artifacts:

- `artifacts/msbuddy_formula/test_qtof_5ppm_halogen/per_query.csv`
  (`4627fd7ad0253d0efe491b22214d0bd937d6c49b83df870d538d16ba8bfbf9c3`)
- `artifacts/c3_test_formula_partition/formula_partition.parquet`
  (`60327efeeb6c07b47f41687a53b7366e59f43096af9bf06453d25427fc6f9b05`)
- Kaggle dataset: `nguynhucng/casmi26-c3-formula-partition`

The runtime overlay is `kaggle/overlays/c3_formula_partition.py`; its unit
tests cover stable reordering, top-k filtering, missing formula rows, invalid
candidates and candidate-length preservation.

Kaggle kernel version 3 completed on the full 400-row smoke after the audit
was hardened:

```json
{
  "status": "applied",
  "source": "/kaggle/input/datasets/nguynhucng/casmi26-c3-formula-partition/formula_partition.parquet",
  "top_k": 5,
  "rows": 400,
  "changed": 362,
  "top1_changed": 192,
  "candidate_multiset_unchanged": true,
  "control_sha256": "02ea4b6aaf99338d225ce3f2a34bda419fe8e0eafb1ba40f095f9f8008abccad",
  "submission_sha256": "76dcd3e3475f9dca86bfef0fab8ccf4842c5f014e900c3a2c92a18f98c9f446d",
  "status_counts": {
    "unchanged": 38,
    "changed": 362
  }
}
```

The kernel converted the final notebook successfully with no overlay exception.
The control hash is the live post-DreaMS submission; the final hash differs
because the overlay reordered rows. The runtime audit independently checked
that every candidate multiset was preserved. This is still a format and
runtime smoke, not a public leaderboard score.

## Decision

Keep this branch as a clean candidate reranker. Do not submit it until the
end-to-end kernel audit confirms unchanged row counts, unchanged candidate
arrays and no exception. It should not be combined with a different
reordering rule until the interaction is measured.
