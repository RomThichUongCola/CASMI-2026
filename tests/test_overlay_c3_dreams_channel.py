import unittest

import numpy as np
import pandas as pd

from kaggle.overlays import c3_dreams_channel
from kaggle.overlays.c3_dreams_channel import (
    _apply_frame,
    _coerce_library_scores,
    _load_library_scores,
)


class C3DreamsChannelOverlayTest(unittest.TestCase):
    def test_weak_library_row_gets_channel_candidate(self):
        submission = pd.DataFrame(
            {
                "molecule_id": ["m1"],
                "smiles": ["CC"],
            }
        )
        channel = pd.DataFrame(
            {
                "molecule_id": ["m1"],
                "rank": [1],
                "candidate_key": ["LFQSCWFLJHTTHZ"],
                "smiles": ["CCO"],
            }
        )

        revised, rows = _apply_frame(
            submission,
            channel,
            {"m1": 46.041864812},
            {"m1": 0.2},
        )

        self.assertIn("CCO", revised.loc[0, "smiles"])
        self.assertEqual(rows[0]["status"], "changed")
        self.assertEqual(rows[0]["new_keys"], 1)

    def test_strong_library_row_is_unchanged(self):
        submission = pd.DataFrame(
            {
                "molecule_id": ["m1"],
                "smiles": ["CC"],
            }
        )
        channel = pd.DataFrame(
            {
                "molecule_id": ["m1"],
                "rank": [1],
                "candidate_key": ["LFQSCWFLJHTTHZ"],
                "smiles": ["CCO"],
            }
        )

        revised, rows = _apply_frame(
            submission,
            channel,
            {"m1": 46.041864812},
            {"m1": 0.95},
        )

        self.assertEqual(revised.loc[0, "smiles"], "CC")
        self.assertEqual(rows[0]["status"], "library_gate")

    def test_wrong_mass_candidate_is_rejected(self):
        submission = pd.DataFrame(
            {
                "molecule_id": ["m1"],
                "smiles": ["CC"],
            }
        )
        channel = pd.DataFrame(
            {
                "molecule_id": ["m1"],
                "rank": [1],
                "candidate_key": ["RZJRJXONCZWCBN"],
                "smiles": ["CCCCCCCCCCCCCCCCCC"],
            }
        )

        revised, rows = _apply_frame(
            submission,
            channel,
            {"m1": 46.041864812},
            {"m1": 0.1},
        )

        self.assertEqual(revised.loc[0, "smiles"], "CC")
        self.assertEqual(rows[0]["rejected_mass"], 1)

    def test_missing_base_is_a_noop(self):
        submission = pd.DataFrame(
            {
                "molecule_id": ["m1"],
                "smiles": ["CC"],
            }
        )
        channel = pd.DataFrame(
            {
                "molecule_id": ["m1"],
                "rank": [1],
                "candidate_key": ["LFQSCWFLJHTTHZ"],
                "smiles": ["CCO"],
            }
        )

        revised, rows = _apply_frame(
            submission,
            channel,
            {"m1": 46.041864812},
            {},
        )

        self.assertEqual(revised.loc[0, "smiles"], "CC")
        self.assertEqual(rows[0]["status"], "missing_base")

    def test_candidate_key_mismatch_is_rejected(self):
        submission = pd.DataFrame(
            {
                "molecule_id": ["m1"],
                "smiles": ["CC"],
            }
        )
        channel = pd.DataFrame(
            {
                "molecule_id": ["m1"],
                "rank": [1],
                "candidate_key": ["WRONGKEY000000"],
                "smiles": ["CCO"],
            }
        )

        revised, rows = _apply_frame(
            submission,
            channel,
            {"m1": 46.041864812},
            {"m1": 0.1},
        )

        self.assertEqual(revised.loc[0, "smiles"], "CC")
        self.assertEqual(rows[0]["rejected_identity"], 1)

    def test_library_scores_drop_nonfinite_values(self):
        scores = _coerce_library_scores(
            {
                "m1": 0.25,
                "m2": "bad",
                "m3": float("nan"),
            }
        )

        self.assertEqual(scores, {"m1": 0.25})

    def test_library_scores_use_notebook_lib_max(self):
        sentinel = object()
        previous = c3_dreams_channel.__dict__.get("LIB_MAX", sentinel)
        c3_dreams_channel.LIB_MAX = {"m1": "0.2", "m2": 0.4}
        try:
            scores, source = _load_library_scores()
        finally:
            if previous is sentinel:
                del c3_dreams_channel.LIB_MAX
            else:
                c3_dreams_channel.LIB_MAX = previous

        self.assertEqual(scores, {"m1": 0.2, "m2": 0.4})
        self.assertEqual(source, "LIB_MAX")


if __name__ == "__main__":
    unittest.main()
