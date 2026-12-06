Derived subset of `rishavae/casmi-2026-candidate-database` (version 4), published here because
Kaggle rejects code-competition submissions whose notebook attaches a multi-version dataset
without a pinned version.

- Columns kept: `smiles`, `exact_mass` only.
- Filtered to exact_mass in [50, 800] Da; 17,401,220 of 17,595,828 rows retained.
- File names and the `pubchem/` directory are unchanged so an existing
  `**/pubchem/*pure*.parquet` glob works as-is.
- Upstream content is COCONUT natural products plus PubChem, both public; upstream dataset lists
  CC0 1.0 for its COCONUT component. Attribution: rishavae/casmi-2026-candidate-database.
