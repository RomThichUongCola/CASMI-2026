import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.build_c3_salt_pool import (
    build_salt_pool,
    load_coconut_csv,
    write_salt_pool,
)
from src.casmi.chem import monoisotopic_mass


class BuildC3SaltPoolTest(unittest.TestCase):
    def test_csv_loader_filters_to_sodium_rows_and_normalizes_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "coconut.csv"
            path.write_text(
                "identifier,canonical_smiles,molecular_formula,"
                "exact_molecular_weight\n"
                "CNP1,[Na+].CC[O-],C2H5NaO,68.023858\n"
                "CNP2,CCO,C2H6O,46.041865\n",
                encoding="utf-8",
            )

            frame = load_coconut_csv(path, chunksize=1)

        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.loc[0, "coconut_id"], "CNP1")
        self.assertEqual(frame.loc[0, "smiles"], "[Na+].CC[O-]")
        self.assertEqual(frame.loc[0, "formula"], "C2H5NaO")
        self.assertAlmostEqual(frame.loc[0, "exact_mass"], 68.023858)
        self.assertEqual(frame.loc[0, "source"], "coconut_2026")

    def test_keeps_only_valid_single_sodium_formulas(self):
        source = pd.DataFrame(
            [
                {
                    "key": "AAA",
                    "smiles": "[Na+].CC[O-]",
                    "formula": "C2H5NaO",
                    "exact_mass": monoisotopic_mass("C2H5NaO"),
                    "n_entries": 1,
                    "coconut_id": "CNP1",
                    "source": "coconut_2021",
                },
                {
                    "key": "BBB",
                    "smiles": "CC(=O)[O-].[Na+].[Na+]",
                    "formula": "C2H3Na2O2",
                    "exact_mass": monoisotopic_mass("C2H3Na2O2"),
                    "n_entries": 1,
                    "coconut_id": "CNP2",
                    "source": "coconut_2021",
                },
                {
                    "key": "CCC",
                    "smiles": "CC(=O)[O-].[K+]",
                    "formula": "C2H3KO2",
                    "exact_mass": monoisotopic_mass("C2H3KO2"),
                    "n_entries": 1,
                    "coconut_id": "CNP3",
                    "source": "coconut_2021",
                },
            ]
        )

        result, audit = build_salt_pool(source)

        self.assertEqual(result["formula"].tolist(), ["C2H5NaO"])
        self.assertEqual(audit["input_rows"], 3)
        self.assertEqual(audit["output_rows"], 1)
        self.assertEqual(audit["rejected_sodium_count"], 2)

    def test_rejects_bad_mass_and_missing_smiles(self):
        source = pd.DataFrame(
            [
                {
                    "key": "BADMASS",
                    "smiles": "[Na+].CC[O-]",
                    "formula": "C2H5NaO",
                    "exact_mass": monoisotopic_mass("C2H5NaO") + 0.1,
                    "n_entries": 1,
                    "coconut_id": "CNP1",
                    "source": "coconut_2021",
                },
                {
                    "key": "NOSMILES",
                    "smiles": "",
                    "formula": "C2H5NaO",
                    "exact_mass": monoisotopic_mass("C2H5NaO"),
                    "n_entries": 1,
                    "coconut_id": "CNP2",
                    "source": "coconut_2021",
                },
            ]
        )

        result, audit = build_salt_pool(source)

        self.assertTrue(result.empty)
        self.assertEqual(audit["rejected_invalid"], 1)
        self.assertEqual(audit["rejected_mass"], 1)

    def test_deduplicates_standardized_connectivity(self):
        source = pd.DataFrame(
            [
                {
                    "key": "KETO",
                    "smiles": "CC(=O)C.[Na+]",
                    "formula": "C3H6NaO",
                    "exact_mass": monoisotopic_mass("C3H6NaO"),
                    "n_entries": 1,
                    "coconut_id": "CNP1",
                    "source": "coconut_2021",
                },
                {
                    "key": "ENOL",
                    "smiles": "CC(O)=C.[Na+]",
                    "formula": "C3H6NaO",
                    "exact_mass": monoisotopic_mass("C3H6NaO"),
                    "n_entries": 1,
                    "coconut_id": "CNP2",
                    "source": "coconut_2021",
                },
            ]
        )

        result, audit = build_salt_pool(source)

        self.assertEqual(len(result), 1)
        self.assertEqual(audit["deduplicated"], 1)

    def test_writer_persists_parquet_and_manifest(self):
        frame, audit = build_salt_pool(
            pd.DataFrame(
                [
                    {
                        "key": "AAA",
                        "smiles": "[Na+].CC[O-]",
                        "formula": "C2H5NaO",
                        "exact_mass": monoisotopic_mass("C2H5NaO"),
                        "n_entries": 1,
                        "coconut_id": "CNP1",
                        "source": "coconut_2021",
                    }
                ]
            )
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_salt_pool(
                frame,
                root,
                audit=audit,
                source_sha256="abc123",
                source_path=Path("coconut.parquet"),
            )
            self.assertTrue((root / "salt_candidates.parquet").is_file())
            manifest = json.loads(
                (root / "salt_candidates_manifest.json").read_text()
            )
            self.assertEqual(manifest["rows"], 1)
            self.assertEqual(manifest["source_sha256"], "abc123")
            self.assertEqual(manifest["license"], "CC0 1.0")


if __name__ == "__main__":
    unittest.main()
