import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from scripts.build_c3_formula_partition import (
    aggregate_formula_candidates,
    main,
)


class BuildC3FormulaPartitionTest(unittest.TestCase):
    def test_aggregate_ranks_formulas_across_spectra_per_molecule(self):
        per_query = pd.DataFrame(
            {
                "source_key": ["M1", "M1", "M1", "M2"],
                "formula_candidates": [
                    "C6H6O;C7H8O",
                    "C7H8O;C6H6O;C8H10",
                    "C8H10",
                    "C9H12",
                ],
            }
        )

        result = aggregate_formula_candidates(per_query, top_k=2)
        first = result[result["molecule_id"] == "M1"].reset_index(drop=True)
        second = result[result["molecule_id"] == "M2"].reset_index(drop=True)

        self.assertEqual(first["formula"].tolist(), ["C6H6O", "C7H8O"])
        self.assertEqual(first["formula_rank"].tolist(), [1, 2])
        self.assertEqual(first["support_count"].tolist(), [2, 2])
        self.assertTrue(
            first["score"].tolist()
            == sorted(first["score"].tolist(), reverse=True)
        )
        self.assertEqual(second["formula"].tolist(), ["C9H12"])

    def test_aggregate_rejects_invalid_top_k(self):
        per_query = pd.DataFrame(
            {
                "source_key": ["M1"],
                "formula_candidates": ["C6H6O"],
            }
        )

        with self.assertRaises(ValueError):
            aggregate_formula_candidates(per_query, top_k=0)

    def test_cli_manifest_records_source_and_partition_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "per_query.csv"
            pd.DataFrame(
                {
                    "source_key": ["M1"],
                    "formula_candidates": ["C6H6O"],
                }
            ).to_csv(source, index=False)
            output = root / "out"
            argv = [
                "build_c3_formula_partition.py",
                "--per-query",
                str(source),
                "--out",
                str(output),
                "--top-k",
                "5",
            ]
            with mock.patch.object(sys, "argv", argv):
                main()

            manifest = json.loads(
                (output / "manifest.json").read_text(encoding="utf-8")
            )
            partition = output / "formula_partition.parquet"
            expected_source = hashlib.sha256(source.read_bytes()).hexdigest()
            expected_partition = hashlib.sha256(partition.read_bytes()).hexdigest()

            self.assertEqual(
                manifest["files"]["source"]["sha256"],
                expected_source,
            )
            self.assertEqual(
                manifest["files"]["partition"]["sha256"],
                expected_partition,
            )


if __name__ == "__main__":
    unittest.main()
