import unittest

import pandas as pd

from scripts.build_c2_timstof_dev import (
    _hash_rank,
    order_policy,
    select_queries,
)


class HashRankTest(unittest.TestCase):
    def test_rank_is_deterministic_per_seed(self):
        keys = ["AAAABBBBCCCCDD", "ZZZZYYYYXXXXWW", "MMMMNNNNOOOOPP"]
        first = [_hash_rank(k, 7) for k in keys]
        second = [_hash_rank(k, 7) for k in keys]
        self.assertEqual(first, second)
        self.assertEqual(len(set(first)), 3)

    def test_rank_is_not_alphabetical(self):
        # the old timsTOF split's queries were all AAA... keys; a hash order
        # must not reproduce alphabetical order for a realistic key sample.
        keys = [f"{a}{a}{a}B{i:08d}" for i, a in enumerate("ACGT")]
        by_hash = sorted(keys, key=lambda k: _hash_rank(k, 7))
        self.assertNotEqual(by_hash, sorted(keys))


class OrderPolicyTest(unittest.TestCase):
    def _frame(self):
        return pd.DataFrame(
            {
                "candidate_key": ["truth", "close", "far", "libonly"],
                "abs_ppm": [2.0, 0.1, 5.0, 3.0],
                "library_cosine": [0.0, 0.0, 0.0, 0.9],
                "formula_match": [True, False, True, False],
            }
        )

    def test_truth_has_zero_cosine_so_library_sort_would_bury_it(self):
        # Class 2 definition: the answer has no reference spectrum. A cosine
        # descending sort therefore puts it last, which is why z_lib is a bad
        # baseline and is reported, not selected.
        ordered = order_policy(self._frame(), "z_lib")
        self.assertNotEqual(ordered[0], "truth")

    def test_ppm_policy_orders_by_mass_agreement(self):
        ordered = order_policy(self._frame(), "ppm")
        self.assertEqual(ordered, ["close", "truth", "libonly", "far"])

    def test_formula_policy_puts_formula_matches_first(self):
        ordered = order_policy(self._frame(), "formula_ppm")
        self.assertEqual(ordered[:2], ["truth", "far"])

    def test_unknown_policy_raises(self):
        with self.assertRaises(ValueError):
            order_policy(self._frame(), "nope")


class SelectQueriesTest(unittest.TestCase):
    def _frame(self):
        return pd.DataFrame(
            {
                "inchikey14": ["AAAA", "AAAA", "BBBB", "CCCC"],
                "instrument_type": ["timsTOF"] * 4,
                "adduct": ["[M+H]+"] * 4,
                "precursor_mz": [301.0, 301.0, 301.0, 301.0],
                "num_peaks": [10, 40, 20, 30],
                "molecular_formula": ["C10H20O2"] * 4,
            }
        )

    def test_excluded_keys_never_become_queries(self):
        picked = select_queries(
            self._frame(),
            excluded={"BBBB"},
            pool_keys={"AAAA", "BBBB", "CCCC"},
            max_queries=10,
            seed=7,
        )
        self.assertEqual(set(picked["inchikey14"]), {"AAAA", "CCCC"})

    def test_keys_outside_the_pool_are_dropped(self):
        picked = select_queries(
            self._frame(),
            excluded=set(),
            pool_keys={"AAAA"},
            max_queries=10,
            seed=7,
        )
        self.assertEqual(set(picked["inchikey14"]), {"AAAA"})

    def test_richest_spectrum_is_the_query(self):
        picked = select_queries(
            self._frame(),
            excluded=set(),
            pool_keys={"AAAA"},
            max_queries=10,
            seed=7,
        )
        self.assertEqual(int(picked.iloc[0]["num_peaks"]), 40)


if __name__ == "__main__":
    unittest.main()
