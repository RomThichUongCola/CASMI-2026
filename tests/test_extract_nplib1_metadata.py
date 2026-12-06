from __future__ import annotations

import io
import pickle
import unittest

import numpy as np

from scripts.extract_nplib1_metadata import (
    NplibMetadataUnpickler,
    metadata_row,
)


class MetadataRowTests(unittest.TestCase):
    def test_extracts_peak_shape_and_inchikey14(self) -> None:
        row = metadata_row(
            "CCMSLIB00000000001",
            {
                "Instrument": "Bruker Q-ToF",
                "Precursor": "[M+H]+",
                "Formula": "C10H16O2",
                "inchikey": "ABCDEF",
                "PrecursorMZ": "169.12",
                "NCE": None,
                "ms": np.asarray([[0.2, 50.0], [1.0, 100.0]]),
            },
        )
        self.assertEqual(row["inchikey14"], "ABCDEF")
        self.assertEqual(row["n_peaks"], 2)
        self.assertEqual(row["mz_min"], 50.0)
        self.assertEqual(row["mz_max"], 100.0)
        self.assertEqual(row["intensity_max"], 1.0)


class StreamingUnpicklerTests(unittest.TestCase):
    def test_emits_root_records_without_retaining_them(self) -> None:
        source = {
            "s1": {"Formula": "C2H6", "inchikey": "AAAA-BBBB-CCCC-D", "ms": []},
            "s2": {"Formula": "C3H8", "inchikey": "DDDD-EEEE-FFFF-G", "ms": []},
        }
        emitted: list[tuple[str, dict]] = []
        unpickler = NplibMetadataUnpickler(
            io.BytesIO(pickle.dumps(source, protocol=4)),
            lambda key, value: emitted.append((key, value)),
        )
        root = unpickler.load()
        self.assertEqual(root, {})
        self.assertEqual([key for key, _value in emitted], ["s1", "s2"])


if __name__ == "__main__":
    unittest.main()
