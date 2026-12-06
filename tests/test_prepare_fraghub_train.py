import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa

from scripts.prepare_fraghub_train import (
    fraghub_row_to_record,
    parse_peak_list,
    prepare_fraghub,
    select_spectra_per_key,
)
from scripts.prepare_gen_train import SCHEMA


def _row(**overrides):
    values = {
        "FILENAME": "MassBankRIKEN.msp",
        "SPECTRUMID": "s1",
        "PREDICTED": "false",
        "MSLEVEL": "2",
        "PRECURSORMZ": "255.065",
        "EXACTMASS": "254.0579",
        "FORMULA": "C15H10O4",
        "PRECURSORTYPE": "[M+H]+",
        "INSTRUMENTTYPE": "LC-ESI-QTOF",
        "SMILES": "Oc1cc(O)cc2ccccc12",
        "INCHIKEY": "ABCDEFGHIJKLMN-UHFFFAOYSA-N",
        "COLLISIONENERGY": "[20, 40]",
        "PEAKS_LIST": "100.0 0.5; 50.0 1.0; 150.0 0.005",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class PeakListTest(unittest.TestCase):
    def test_parses_peak_pairs_and_sorts_by_mz(self):
        mz, intensity = parse_peak_list("100.0 0.5; 50.0 1.0; bad")
        self.assertEqual(mz.tolist(), [50.0, 100.0])
        self.assertEqual(intensity.tolist(), [1.0, 0.5])


class FragHubRecordTest(unittest.TestCase):
    def test_builds_generator_row_from_experimental_spectrum(self):
        record = fraghub_row_to_record(
            _row(),
            max_peaks=10,
            min_peaks=2,
            intensity_floor=0.01,
            exclude_keys=set(),
        )
        self.assertEqual(record["key"], "ABCDEFGHIJKLMN")
        self.assertEqual(record["source"], "MassBankRIKEN.msp")
        self.assertEqual(record["adduct"], "[M+H]+")
        self.assertEqual(record["instrument"], "QTOF")
        self.assertAlmostEqual(record["neutral_mass"], 254.0579088, places=6)
        self.assertEqual(record["mz"], [50.0, 100.0])
        self.assertEqual(record["intensity"], [1.0, 0.5])

    def test_rejects_predicted_or_excluded_spectrum(self):
        self.assertIsNone(
            fraghub_row_to_record(
                _row(PREDICTED="true"),
                max_peaks=10,
                min_peaks=2,
                intensity_floor=0.01,
                exclude_keys=set(),
            )
        )
        self.assertIsNone(
            fraghub_row_to_record(
                _row(),
                max_peaks=10,
                min_peaks=2,
                intensity_floor=0.01,
                exclude_keys={"ABCDEFGHIJKLMN"},
            )
        )


class FragHubPrepareTest(unittest.TestCase):
    def test_filters_rows_and_writes_generator_parquet(self):
        columns = [
            "FILENAME",
            "PREDICTED",
            "MSLEVEL",
            "PRECURSORMZ",
            "EXACTMASS",
            "FORMULA",
            "PRECURSORTYPE",
            "INSTRUMENTTYPE",
            "SMILES",
            "INCHIKEY",
            "COLLISIONENERGY",
            "PEAKS_LIST",
        ]
        rows = []
        for predicted in ("true", "false"):
            values = [
                "MassBankRIKEN.msp",
                predicted,
                "2",
                "255.065",
                "254.0579",
                "C15H10O4",
                "[M+H]+",
                "LC-ESI-QTOF",
                "Oc1cc(O)cc2ccccc12",
                "ABCDEFGHIJKLMN-UHFFFAOYSA-N",
                "[20, 40]",
                "100.0 0.5; 50.0 1.0",
            ]
            rows.append("\t".join(values))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "fraghub.tsv"
            output = root / "fraghub.parquet"
            source.write_text("\t".join(columns) + "\n" + "\n".join(rows) + "\n")

            report = prepare_fraghub(
                source,
                output,
                exclude_keys=set(),
                max_peaks=10,
                min_peaks=2,
                intensity_floor=0.01,
                chunk_size=1,
            )
            result = pd.read_parquet(output)

        self.assertEqual(report["rows"], 1)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["key"], "ABCDEFGHIJKLMN")


class KeySelectionTest(unittest.TestCase):
    def test_prefers_curated_source_and_caps_spectra_per_key(self):
        rows = [
            {
                "key": "AAAA",
                "smiles": "C",
                "precursor_mz": 100.0,
                "neutral_mass": 99.0,
                "adduct": "[M+H]+",
                "collision_energy_ev": 20.0,
                "instrument": "QTOF",
                "source": "Metaboanalyst_POS.csv",
                "mz": [50.0, 60.0, 70.0],
                "intensity": [1.0, 1.0, 1.0],
            },
            {
                "key": "AAAA",
                "smiles": "C",
                "precursor_mz": 100.0,
                "neutral_mass": 99.0,
                "adduct": "[M+H]+",
                "collision_energy_ev": 20.0,
                "instrument": "QTOF",
                "source": "MassBankRIKEN.msp",
                "mz": [50.0, 60.0],
                "intensity": [1.0, 1.0],
            },
            {
                "key": "BBBB",
                "smiles": "O",
                "precursor_mz": 120.0,
                "neutral_mass": 119.0,
                "adduct": "[M+H]+",
                "collision_energy_ev": 20.0,
                "instrument": "QTOF",
                "source": "ALL_GNPS.json",
                "mz": [50.0, 60.0, 70.0, 80.0],
                "intensity": [1.0, 1.0, 1.0, 1.0],
            },
        ]
        table = pa.Table.from_pylist(rows, schema=SCHEMA)

        selected = select_spectra_per_key(table, max_per_key=1)

        self.assertEqual(selected.num_rows, 2)
        result = selected.select(["key", "source"]).to_pydict()
        self.assertEqual(result["key"], ["AAAA", "BBBB"])
        self.assertEqual(result["source"], ["MassBankRIKEN.msp", "ALL_GNPS.json"])


if __name__ == "__main__":
    unittest.main()
