import unittest

from scripts.kaggle_mt_download import plan_ranges


class RangePlanTest(unittest.TestCase):
    def test_ranges_cover_remaining_bytes_once(self):
        self.assertEqual(
            plan_ranges(total=100, start=50, workers=4),
            [(50, 62), (63, 74), (75, 87), (88, 99)],
        )

    def test_complete_file_has_no_ranges(self):
        self.assertEqual(plan_ranges(total=100, start=100, workers=4), [])


if __name__ == "__main__":
    unittest.main()
