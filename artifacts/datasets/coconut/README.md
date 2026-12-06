# COCONUT October 2026 — CASMI26 v14 structure keys

A reusable structure catalogue derived from the **full October 2026 natural-products CSV** of COCONUT (not the lite CSV or the active/inactive SQL dump). It contains 723,896 unique source SMILES representing 466,617 distinct CASMI26 v14 keys. This is an independently prepared derivative, not an official competition release or a guarantee of hidden-test coverage.

## Source and license

- Official release and license declaration: https://coconut.naturalproducts.net/download
- Source archive: https://coconut.s3.uni-jena.de/prod/downloads/2026-10/coconut_csv-10-2026.zip
- The source states: “COCONUT data is released under the Creative Commons CC0 license”.
- CC0 1.0 legal text: https://creativecommons.org/publicdomain/zero/1.0/legalcode
- COCONUT 2.0 reference: https://doi.org/10.1093/nar/gkae1063

The COCONUT download page declares CC0-1.0. No competition training spectra, test labels, model weights or prediction code are included.

## Provenance caveat

COCONUT aggregates multiple upstream databases. Although its download page declares CC0, the maintainers [remind users to consider upstream licensing terms](https://github.com/Steinbeck-Lab/coconut/issues/767), including potentially restrictive terms. This prepared dataset retains only COCONUT identifiers and source SMILES, plus derived structure keys, exact masses and fingerprints; it does not retain the full per-record upstream provenance metadata. Users should consult the original COCONUT release and independently assess provenance and applicable terms for their intended use. The CC0 label reports COCONUT's release declaration and is not a guarantee of compatibility with every upstream source or intended use.

## Used in

Used in the candidate-coverage discussion in [Why spectral cosine needs a reference](https://www.kaggle.com/code/yangkuangou/why-spectral-cosine-needs-a-reference), an educational CASMI26 Notebook; the tutorial's measured baseline uses official training structures.

## Processing and counts

All 738,794 source rows were scanned with RDKit **2026.03.3**. Parse the source `canonical_smiles`; retain single-component structures with zero total formal charge and a finite positive monoisotopic exact mass. Zero total charge can include internal charge separation; no salt-fragment selection or neutralization was applied. Deduplicate identical source SMILES while preserving their first source identifier. For the key, remove stereochemistry, canonicalize tautomers with RDKit's default `TautomerEnumerator`, compute the InChIKey and keep its first 14 characters, in the CASMI26 v14 order.

| Outcome | Source rows |
|---|---:|
| Retained unique SMILES | 723,896 |
| Multiple components excluded | 4,247 |
| Nonzero total formal charge excluded | 10,647 |
| Invalid SMILES excluded | 4 |
| Duplicate retained SMILES removed | 0 |
| Other exclusions | 0 |
| Total source rows | 738,794 |

Retained SMILES collapse to **466,617 distinct v14 keys**; multiple SMILES can share a key after stereochemistry removal and tautomer normalization. The 257,279 excess aliases are retained rows, not additional exclusions. The source ID identifies the original COCONUT record. Molecular formula is not included because it was not retained in this prepared catalogue.

## Files and schema

- `coconut_casmi26_keys.parquet`: 723,896 rows. Columns: `source_id` (COCONUT identifier), `smiles` (source SMILES), `official_key14` (CASMI26 v14 key), `exact_mass` (monoisotopic neutral mass in Da, computed from the original parsed SMILES), `fp_index` (zero-based row in the fingerprint file).
- `morgan_r2_2048.packbits`: 723,896 × 256 bytes, 185,317,376 bytes total. Morgan radius 2, 2,048 bits, RDKit default generator settings, computed from the original SMILES before key normalization. NumPy `packbits(bitorder='little')`; no header. Use `fp_index`, not a deduplicated key-table row number, for alignment.
- `README.md`: this documentation.

## Usage

```python
from pathlib import Path
import numpy as np
import pandas as pd

root = Path('/kaggle/input/coconut-2026-10-casmi26-keys')
catalogue = pd.read_parquet(root / 'coconut_casmi26_keys.parquet')
packed = np.memmap(root / 'morgan_r2_2048.packbits', dtype=np.uint8,
                   mode='r', shape=(len(catalogue), 256))
row = catalogue.iloc[0]
fingerprint = np.unpackbits(packed[int(row.fp_index)], bitorder='little')
assert fingerprint.shape == (2048,)
print(row[['source_id', 'smiles', 'official_key14', 'exact_mass']])

# A simple neutral-mass window; convert observed ion m/z using its adduct first.
neutral_mass = 300.0
candidates = catalogue[
    (catalogue.exact_mass - neutral_mass).abs() <= neutral_mass * 25e-6
]
print(len(candidates), 'SMILES aliases;',
      candidates.official_key14.nunique(), 'normalized keys')
```

Source identity and mass conventions matter: a v14 key groups normalized identities, while mass and fingerprints describe the retained source SMILES. A structure absent from this release cannot be recovered by reordering its rows. Independently assess catalogue coverage for your application.
