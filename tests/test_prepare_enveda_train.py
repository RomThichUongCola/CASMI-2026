import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.prepare_enveda_train import (
    enveda_row_to_record,
    load_exclude_keys,
    prepare_enveda,
)


def _row(**overrides):
    values = {
        "inchikey": "ABCDEFGHIJKLMN-UHFFFAOYSA-N",
        "smiles": "Oc1cc(O)cc2ccccc12",
        "formula": "C15H10O4",
        "adduct": "[M+H]+",
        "pepmass": "255.065",
        "collision_energies": "[20, 40]",
        "instrument": "Q-TOF",
        "ionmode": "ESI positive",
        "num_peaks": 3,
        "mzs": ["100.0", "50.0", "150.0"],
        "intensities": ["0.5", "1.0", "0.005"],
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class EnvedaRecordTest(unittest.TestCase):
    def test_builds_generator_row_with_competition_instrument_policy(self):
        record = enveda_row_to_record(
            _row(),
            max_peaks=10,
            min_peaks=2,
            intensity_floor=0.01,
            instrument_policy="timsTOF",
            exclude_keys=set(),
        )

        self.assertEqual(record["key"], "ABCDEFGHIJKLMN")
        self.assertEqual(record["source"], "enveda-180-public-novel")
        self.assertEqual(record["instrument"], "timsTOF")
        self.assertEqual(record["adduct"], "[M+H]+")
        self.assertAlmostEqual(record["neutral_mass"], 254.0579088, places=6)
        self.assertEqual(record["collision_energy_ev"], 30.0)
        self.assertEqual(record["mz"], [50.0, 100.0])
        self.assertEqual(record["intensity"], [1.0, 0.5])

    def test_source_policy_preserves_normalized_qtof(self):
        record = enveda_row_to_record(
            _row(),
            max_peaks=10,
            min_peaks=2,
            intensity_floor=0.01,
            instrument_policy="source",
            exclude_keys=set(),
        )

        self.assertEqual(record["instrument"], "QTOF")

    def test_rejects_excluded_key_and_sparse_spectrum(self):
        self.assertIsNone(
            enveda_row_to_record(
                _row(),
                max_peaks=10,
                min_peaks=2,
                intensity_floor=0.01,
                instrument_policy="timsTOF",
                exclude_keys={"ABCDEFGHIJKLMN"},
            )
        )
        self.assertIsNone(
            enveda_row_to_record(
                _row(num_peaks=1, mzs=["100.0"], intensities=["1.0"]),
                max_peaks=10,
                min_peaks=2,
                intensity_floor=0.01,
                instrument_policy="timsTOF",
                exclude_keys=set(),
            )
        )


class EnvedaPrepareTest(unittest.TestCase):
    def test_prepare_writes_only_non_excluded_rows(self):
        rows = [
            {
                "inchikey": "ABCDEFGHIJKLMN-UHFFFAOYSA-N",
                "smiles": "Oc1cc(O)cc2ccccc12",
                "formula": "C15H10O4",
                "adduct": "[M+H]+",
                "pepmass": "255.065",
                "collision_energies": "[20, 40]",
                "instrument": "Q-TOF",
                "ionmode": "ESI positive",
                "num_peaks": 2,
                "mzs": ["100.0", "50.0"],
                "intensities": ["0.5", "1.0"],
            },
            {
                "inchikey": "ZYXWVUTSRQPONM-UHFFFAOYSA-N",
                "smiles": "CCN",
                "formula": "C2H7N",
                "adduct": "[M+H]+",
                "pepmass": "46.0651",
                "collision_energies": "20",
                "instrument": "Q-TOF",
                "ionmode": "ESI positive",
                "num_peaks": 2,
                "mzs": ["30.0", "44.0"],
                "intensities": ["1.0", "0.5"],
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "enveda.parquet"
            output = root / "prepared.parquet"
            pq.write_table(pa.Table.from_pylist(rows), source)

            report = prepare_enveda(
                source,
                output,
                exclude_keys={"ABCDEFGHIJKLMN"},
                instrument_policy="timsTOF",
                max_peaks=10,
                min_peaks=2,
                intensity_floor=0.01,
                batch_size=1,
            )
            result = pd.read_parquet(output)

        self.assertEqual(report["rows"], 1)
        self.assertEqual(report["keys"], 1)
        self.assertEqual(result["key"].tolist(), ["ZYXWVUTSRQPONM"])
        self.assertEqual(result["instrument"].tolist(), ["timsTOF"])


class EnvedaExclusionTest(unittest.TestCase):
    def test_load_exclude_keys_accepts_both_key_column_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "train.parquet"
            second = root / "holdout.parquet"
            pd.DataFrame(
                {"inchikey14": ["ABCDEFGHIJKLMN", "ZYXWVUTSRQPONM"]}
            ).to_parquet(first, index=False)
            pd.DataFrame(
                {"key14": ["ZYXWVUTSRQPONM", "QRSTUVWXYZABCD"]}
            ).to_parquet(second, index=False)

            keys = load_exclude_keys([first, second])

        self.assertEqual(
            keys,
            {
                "ABCDEFGHIJKLMN",
                "ZYXWVUTSRQPONM",
                "QRSTUVWXYZABCD",
            },
        )


if __name__ == "__main__":
    unittest.main()
