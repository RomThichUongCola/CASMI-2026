# Class-3 runtime expanded channel

Run date: 2026-11-12.

## Why the precomputed channel cannot be the final path

The official data page states that the visible `test.parquet` is replaced by
the hidden test during the Code Competition rerun. A channel keyed by visible
`molecule_id` values therefore has no matching rows on the hidden run. Treat
submission `58268746` as an unscored structural experiment, not evidence for
the precomputed DreaMS channel.

The final path must compute the query embeddings and candidates from the live
`test.parquet`, using only visible test columns. It must not recover truth keys
or truth neutral masses.

## Runtime implementation

The runtime channel performs four stages:

1. collapse the live test spectra to one query per molecule and compute adapted
   DreaMS embeddings on CPU;
2. retrieve parents from the packaged 270,028-key competition-train gallery;
3. apply the expanded gallery-only MMPA vocabulary, spectral reranking, and the
   10 ppm precursor/adduct-derived neutral-mass gate;
4. fuse generated candidates into the existing weak-library tail, protecting
   the current rank 1 and revalidating candidate identity and mass with the
   active RDKit build.

The package is:

```text
nguynhucng/casmi26-c3-runtime-expanded-v1
```

It contains the DreaMS encoder, the 120k-key residual adapter, 498,562
gallery spectra with aligned float16 embeddings, the union-excluded MMPA
vocabulary, and the exact runtime code. The marker manifest SHA-256 is
`a12128eea9c290b64d628afac76110e537c6ef6b536bc859e3e04232ca7e28e6`.

The Kaggle uploader stores top-level directories as `assets.tar` and
`package.tar`; the overlay extracts them safely into `/kaggle/working` before
running.

## Measurements

The expanded vocabulary improves exact generated coverage on all three
key-disjoint timsTOF splits:

| Split | Original | Expanded |
|---|---:|---:|
| seed 0 | `31/192` | `41/192` |
| seed 1 | `13/192` | `19/192` |
| seed 2 | `21/192` | `32/192` |

The paired occurrence-level MRR delta is `+0.017845` with a 95% bootstrap CI
of `[+0.005741, +0.031125]`. Full details are in
`docs/timstof-expanded-vocabulary.md`.

The packaged full-gallery runtime path was rerun on the Vast instance with two
live test molecules. It completed with the exact runtime arguments and produced
44 generated candidates per query, zero parent-key leaks, and valid
precursor/adduct-derived masses.

## Deployment gate

Do not submit this branch until:

- the new dataset is visible under `/kaggle/input`;
- a visible full smoke writes `c3_runtime_expanded_audit.json` with
  `status=applied`;
- every row retains 1-25 unique metric identities;
- the child process peak RSS stays below 8 GiB;
- the submission ledger and daily quota are checked immediately before use.
