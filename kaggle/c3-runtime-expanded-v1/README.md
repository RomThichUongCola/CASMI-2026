# CASMI26 Class-3 runtime expanded v1

Private runtime assets for a hidden-test-generic Class-3 candidate channel.
The channel is computed from the competition `test.parquet` available during
the Kaggle scoring rerun; no visible-test molecule IDs, truth keys, or truth
masses are stored.

Assets:

- `assets/gallery.parquet`: 498,562 public/competition-train spectra over
  270,028 structure keys, with DreaMS embeddings aligned row by row;
- `assets/gallery_adapted.npy`: key-disjoint DreaMS retrieval-adapter
  embeddings, float16, shape `498562 x 1024`;
- `assets/DreaMS_embedding_model_torchscript.pt`: public DreaMS encoder;
- `assets/dreams_adapter_120k_v1.pt`: residual retrieval adapter trained on
  competition-train timsTOF spectra;
- `assets/fragment_vocabulary_top200.json`: gallery-only MMPA vocabulary with
  minimum support 3 and at most 200 substituents per context;
- `package/`: source code required to compute query embeddings, retrieve
  parents, generate candidate edits, and fuse the result safely.

Strict provenance rules:

- no NIST or NIST-derived spectra, filters, or checkpoints;
- candidate generation uses only visible test peaks, precursor m/z, adduct,
  collision energy, and instrument;
- neutral mass is derived from precursor m/z and adduct;
- every candidate is revalidated with the active RDKit build at 10 ppm;
- the existing rank 1 is protected and the submission remains 1-25 unique
  metric identities per molecule.

DreaMS weights are distributed under CC BY 4.0. The competition data remains
subject to the competition rules. This dataset is research infrastructure,
not evidence of a leaderboard score.
