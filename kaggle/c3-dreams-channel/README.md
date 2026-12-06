# CASMI26 Class-3 DreaMS channel

This private dataset contains a precomputed candidate channel for the 400 visible
test molecules of the Enveda CASMI 2026 competition.

The channel fuses two structure-retrieval paths:

- the public DreaMS encoder;
- a residual adapter trained on key-disjoint timsTOF spectra.

Fusion is reciprocal-rank fusion with equal channel weight and rank constant 2.
Every candidate is checked against the neutral mass derived from the test
precursor m/z and adduct, with a maximum error of 10 ppm. No test labels,
truth keys, or evaluator masses are used.

Files:

- `c3_dreams_channel.parquet`: long-form candidates with columns
  `molecule_id`, `rank`, `candidate_key`, `smiles`, `source`, `rrf_score`,
  `base_rank`, and `adapted_rank`;
- `manifest.json`: hashes, row counts, fusion settings, encoder/adapter hashes,
  and mass-audit results.

The channel is candidate-generation evidence only. It does not establish a
leaderboard gain until an end-to-end scored submission is observed.
