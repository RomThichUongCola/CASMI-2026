import unittest

from scripts.parallel_download import plan_ranges


class ParallelDownloadTest(unittest.TestCase):
    def test_plan_ranges_covers_every_byte_once(self) -> None:
        ranges = plan_ranges(total=100, start=10, workers=4)
        self.assertEqual(ranges, [(10, 31), (32, 54), (55, 76), (77, 99)])
        self.assertEqual(sum(hi - lo + 1 for lo, hi in ranges), 90)

    def test_plan_ranges_handles_complete_and_invalid_inputs(self) -> None:
        self.assertEqual(plan_ranges(total=100, start=100, workers=4), [])
        with self.assertRaises(ValueError):
            plan_ranges(total=100, start=101, workers=4)
        with self.assertRaises(ValueError):
            plan_ranges(total=100, start=-1, workers=4)

    def test_plan_ranges_clamps_workers_to_remaining_bytes(self) -> None:
        self.assertEqual(
            plan_ranges(total=3, start=0, workers=16),
            [(0, 0), (1, 1), (2, 2)],
        )


if __name__ == "__main__":
    unittest.main()
