import unittest

import pandas as pd

from scripts.eval_c2_rank1_margin import apply_margin


class ApplyMarginTest(unittest.TestCase):
    def test_no_swap_when_challenger_does_not_clear_tau(self):
        base = ["leader", "b", "c"]
        fp = {"leader": 0.20, "b": 0.21, "c": 0.10}
        ordered, swapped = apply_margin(base, fp, tau=0.05, window=5)
        self.assertEqual(ordered, base)
        self.assertFalse(swapped)

    def test_swap_when_challenger_clears_tau(self):
        base = ["leader", "b", "c"]
        fp = {"leader": 0.20, "b": 0.30, "c": 0.10}
        ordered, swapped = apply_margin(base, fp, tau=0.05, window=5)
        self.assertEqual(ordered[0], "b")
        self.assertEqual(sorted(ordered), sorted(base))
        self.assertTrue(swapped)

    def test_window_limits_who_can_challenge(self):
        base = ["leader", "b", "c", "d"]
        fp = {"leader": 0.20, "b": 0.21, "c": 0.22, "d": 0.90}
        ordered, swapped = apply_margin(base, fp, tau=0.05, window=2)
        self.assertEqual(ordered, base)
        self.assertFalse(swapped)


if __name__ == "__main__":
    unittest.main()
