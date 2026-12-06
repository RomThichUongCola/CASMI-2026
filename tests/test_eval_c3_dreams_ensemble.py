import unittest

from scripts.eval_c3_dreams_ensemble import aggregate_pairs


class DreamsEnsembleTest(unittest.TestCase):
    def test_aggregate_averages_repeated_keys_across_splits(self):
        rows = {
            "seed0": [
                {"key": "shared", "rank_base": 2, "rank_union": 1},
                {"key": "only0", "rank_base": 3, "rank_union": 3},
            ],
            "seed1": [
                {"key": "shared", "rank_base": 2, "rank_union": 2},
                {"key": "only1", "rank_base": 1, "rank_union": 1},
            ],
        }

        result = aggregate_pairs(rows, n_boot=100, seed=0)

        self.assertEqual(result["unique_keys"], 3)
        self.assertEqual(result["appearances"], 4)
        self.assertGreater(result["paired"]["delta"], 0)
        self.assertEqual(result["keys_better"], 1)
        self.assertEqual(result["keys_worse"], 0)


if __name__ == "__main__":
    unittest.main()
