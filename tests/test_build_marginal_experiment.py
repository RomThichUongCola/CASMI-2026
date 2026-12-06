import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.build_marginal_experiment import (
    build_marginal_datasets,
    external_key_split,
)
from scripts.prepare_gen_train import SCHEMA


def _row(key: str, source: str) -> dict:
    return {
        "key": key,
        "smiles": "CCO",
        "precursor_mz": 47.05,
        "neutral_mass": 46.0419,
        "adduct": "[M+H]+",
        "collision_energy_ev": 20.0,
        "instrument": "timsTOF",
        "source": source,
        "mz": [30.0, 45.0],
        "intensity": [0.5, 1.0],
    }


class ExternalKeySplitTest(unittest.TestCase):
    def test_split_is_deterministic_and_disjoint(self):
        keys = [f"KEY{index:011d}" for index in range(20)]

        train, holdout = external_key_split(keys, seed=7, holdout_fraction=0.2)
        repeat_train, repeat_holdout = external_key_split(
            reversed(keys),
            seed=7,
            holdout_fraction=0.2,
        )

        self.assertEqual(train, repeat_train)
        self.assertEqual(holdout, repeat_holdout)
        self.assertEqual(len(holdout), 4)
        self.assertFalse(set(train) & set(holdout))
        self.assertEqual(set(train) | set(holdout), set(keys))


class MarginalDatasetBuildTest(unittest.TestCase):
    def test_holdout_keys_never_enter_either_training_file(self):
        baseline_rows = [_row(f"BASE{index:010d}", "baseline") for index in range(4)]
        external_rows = [
            _row(f"EXTRA{index:09d}", "enveda-180-public-novel")
            for index in range(20)
        ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline_path = root / "baseline.parquet"
            external_path = root / "external.parquet"
            out_dir = root / "out"
            pq.write_table(
                pa.Table.from_pylist(baseline_rows, schema=SCHEMA),
                baseline_path,
            )
            pq.write_table(
                pa.Table.from_pylist(external_rows, schema=SCHEMA),
                external_path,
            )

            manifest = build_marginal_datasets(
                baseline_path,
                external_path,
                out_dir,
                seed=7,
                holdout_fraction=0.2,
                max_eval_rows=3,
            )
            baseline = pq.read_table(out_dir / "baseline.parquet")
            combined = pq.read_table(out_dir / "baseline_plus_external.parquet")
            external_train = pq.read_table(out_dir / "external_train.parquet")
            holdout = pq.read_table(out_dir / "enveda_holdout_proxy.parquet")
            written_manifest = json.loads((out_dir / "manifest.json").read_text())

        holdout_keys = {row["key14"] for row in holdout.to_pylist()}
        self.assertEqual(set(manifest["holdout_eval_keys"]), holdout_keys)
        self.assertTrue(holdout_keys <= set(manifest["holdout_keys"]))
        self.assertFalse(holdout_keys & set(baseline["key"].to_pylist()))
        self.assertFalse(holdout_keys & set(combined["key"].to_pylist()))
        self.assertFalse(holdout_keys & set(external_train["key"].to_pylist()))
        self.assertEqual(combined.num_rows, baseline.num_rows + external_train.num_rows)
        self.assertEqual(holdout.num_rows, 3)
        self.assertEqual(written_manifest["holdout_eval_rows"], 3)


if __name__ == "__main__":
    unittest.main()
