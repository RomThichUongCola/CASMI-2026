# CASMI26 Class-3 sodium salt candidates

This compact candidate pool contains 1,145 single-sodium structures selected
from the public COCONUT November 2026 candidate dataset. It exists to cover a
specific Class-3 failure mode: sodium salts can have the correct precursor mass
yet be absent from formula-conditioned generated lists.

Source dataset:
COCONUT CSV snapshot `2026-11` (738,793 source structures).

Filters:

- exactly one sodium atom in the molecular formula;
- supplied and formula-derived exact masses agree within 2 ppm;
- standardized by tautomer-normalized InChIKey14;
- output is sorted by exact mass and candidate key.

The COCONUT download page declares CC0 1.0. Individual source collections can
carry separate terms, so retain the manifest and upstream attribution.

`salt_candidates_manifest.json` records the source checksum, row count, filter,
and output checksum. Runtime use is tail-only and capped at 2 ppm and two
candidates per query.
