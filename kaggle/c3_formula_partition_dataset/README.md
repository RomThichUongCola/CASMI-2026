# CASMI26 Class-3 msBuddy formula partition

This dataset contains a precomputed top-5 molecular-formula partition for the
400 visible CASMI26 test molecules. It is derived from the declared precursor
m/z, adduct and MS/MS peaks only, using msBuddy's qtof profile because all 1,213
visible test spectra declare `timsTOF`. It does not contain labels, neutral mass
from the evaluator, or candidate truth keys.

Files:

- `formula_partition.parquet`: one row per `molecule_id` and formula rank;
- `manifest.json`: hashes and generation checks.

The runtime overlay must treat this only as a stable reordering signal: all
candidate structures remain in the submission and no candidate is dropped.
