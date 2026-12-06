# Class-3 DreaMS channel overlay

Run date: 2026-11-12.

Status: offline gate passed; full-test channel generation was still running when
this note was first written.

Update after the full-test run:

- 400 visible test molecules were processed;
- the fused channel contains 6,295 unique candidate rows across 386
  non-empty molecules, median 17 candidates per molecule;
- 14 molecules have no channel candidate after the mass/fusion checks;
- the rebuilt manifest has zero missing masses, invalid candidates, or
  candidates outside the 10 ppm window.

## Rejected branch: component-aware formula matching

The proposed component-aware formula rule was tested against the actual
candidate inventory before changing runtime code.

- The frozen Class-3 candidate pool contains no multi-component structures.
- Existing sodium-salt rescue already adds the three proxy sodium salts.
- The remaining multi-component proxy cases have no target structure in the
  current candidate pool, so formula matching cannot create recall.

Decision: do not integrate component-aware formula matching as a standalone
reranker.

## Measured channel

The DreaMS base encoder and the key-disjoint adapted encoder are fused by RRF:

- base weight: `0.5`;
- rank constant: `2.0`;
- top-25 generated candidates only;
- no formula or evaluator mass in candidate generation;
- candidates checked against query-derived neutral mass at `10 ppm`.

The raw channel reproduced the recorded split metrics:

| Split | Coverage | MRR |
|---|---:|---:|
| timsTOF seed 0 | `31/192` | `0.089497` |
| timsTOF seed 1 | `13/192` | `0.041505` |
| timsTOF seed 2 | `21/192` | `0.061287` |

## Overlay against the deployed base candidate list

The deployable comparison starts from the saved base Class-3 report and fuses
it with the precomputed DreaMS channel. Over 543 unique query keys:

| Rule | MRR delta | 95% CI | New hits | Lost hits |
|---|---:|---|---:|---:|
| no prefix protection | `+0.005285` | `[+0.002198, +0.009156]` | `9` | `0` |
| protect existing rank 1 | `+0.003444` | `[+0.001350, +0.006120]` | `9` | `0` |

The no-protection arm moved the true answer from rank 2 to rank 1 on two
holdout queries and lost no existing top-1 hit. Runtime integration still gates
the overlay to weak-library rows (`library_max < 0.9`) and validates every new
candidate by mass.

A post-hoc fusion sweep over the 543 keys found a higher value at
`base_weight=0.3`, `rank_constant=0.5` (`+0.005913`, CI
`[+0.002580, +0.009969]`). It was not promoted: the value was selected on the
same keys and the independent 31-case proxy had no exact candidate coverage
for this channel, so it provides no validation. Keep the pre-registered
`0.5 / 2.0` setting unless a new key-disjoint evaluation supports changing it.

Artifacts:

- `artifacts/c3_dreams_channel_overlay_p0/report.json`
- `artifacts/c3_dreams_channel_overlay_p1/report.json`
- `artifacts/c3_dreams_channel_seed{0,1,2}/channel.parquet`

## Runtime smoke

Full query embedding on the 400 visible test molecules:

- spectra: `1,213`;
- neutral-mass spread: maximum `0.00185 Da`;
- wall time: about `87 s` on CPU;
- peak RSS: `2.42 GiB`.

Candidate generation on eight test molecules:

| Encoder | Wall time | Peak RSS |
|---|---:|---:|
| DreaMS base | `128.5 s` | `6.79 GiB` |
| DreaMS adapter | `125.6 s` | `7.10 GiB` |

Both branches stayed below the 8 GiB process cap. GPU memory was not used in
these smoke runs because another process already occupied most of the RTX 3060.

## Full-test deployment artifact

The private Kaggle dataset is
`nguynhucng/casmi26-c3-dreams-channel`. It contains
`c3_dreams_channel.parquet`, `manifest.json`, and the README. The local copy
has SHA-256:

```text
e257598d6b79e4c7c36007a0c2099b6db5078983e078de23649c72cadc237ded
```

The first remote builder omitted `mass_audit` because the instance was running
an older builder. The dataset was rebuilt locally from the two original reports
with the current builder. The mass audit is clean:

```json
{
  "candidates": 6295,
  "missing_query_mass": 0,
  "invalid_candidates": 0,
  "mass_violations": 0
}
```

The runtime overlay was also corrected before the Kaggle smoke. The frozen
pipeline exports `BASE` only inside its subprocess, so the original overlay
would have skipped every row. The overlay now reads the live notebook's
`LIB_MAX`, then falls back to the feature parquet files, and validates each
channel candidate's metric key as well as its neutral mass.

On the full visible smoke submission, the overlay preserved 400 unique rows and
1-25 candidates per row. It changed 375 placeholder rows, gated 12 rows at
`library_max >= 0.9`, and left 13 rows without a channel. This is a format smoke
only: the visible commit has mostly placeholder candidates and cannot establish
a leaderboard gain.

The end-to-end Kaggle kernel was pushed as version 1:

```text
https://www.kaggle.com/code/nguynhucng/casmi26-fork-c3dreams-487
```

The smoke completed with:

```json
{
  "status": "applied",
  "rows": 400,
  "changed": 375,
  "top1_changed": 175,
  "status_counts": {
    "changed": 375,
    "library_gate": 12,
    "no_channel": 13
  },
  "library_source": "LIB_MAX",
  "submission_sha256": "02ea4b6aaf99338d225ce3f2a34bda419fe8e0eafb1ba40f095f9f8008abccad"
}
```

The 175 top-1 changes are on the 388 placeholder rows created by the visible
smoke path, not evidence about the hidden scoring lists. The audit reported no
exception, fallback, identity rejection, or mass rejection, and every output
row stayed within the 1-25 candidate contract.

Submission `58268746` was sent from this kernel version. Its status is pending;
treat it as an unscored experiment until the leaderboard returns a score.

## Deployment files

- overlay: `kaggle/overlays/c3_dreams_channel.py`
- notebook variant: `kaggle/fork-c3dreams-487/`
- channel builder: `scripts/build_c3_dreams_channel.py`
- test-query embedding builder: `scripts/build_c3_test_query_table.py`
- overlay evaluator: `scripts/eval_c3_dreams_channel_overlay.py`

No submission was sent from this branch without an end-to-end notebook smoke.
