Derived subset of `rishavae/casmi-2026-candidate-database` (version 4). Published as a
single-version dataset because Kaggle rejects code-competition submissions whose notebook
attaches a multi-version dataset without a pinned version, and `kaggle kernels push` cannot pin.

Columns: `smiles`, `exact_mass` only. Filtered to exact_mass in [50, 800] Da, 17,401,220 of
17,595,828 rows. Files sit at the dataset root (the CLI skips subdirectories by default), so a
`**/*pure*shard*.parquet` glob finds them.

Upstream content is COCONUT natural products plus PubChem, both public. Attribution:
rishavae/casmi-2026-candidate-database.
