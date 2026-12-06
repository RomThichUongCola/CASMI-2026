import unittest

from src.casmi.mass_prior import MassPriorConfig, apply_from_ppm


class MassPriorTest(unittest.TestCase):
    def test_moves_a_close_runner_up_only_after_a_bad_leader(self):
        candidates = ["bad", "good", "other"]
        ppm = [20.0, -1.0, 8.0]

        output, report = apply_from_ppm(
            candidates,
            ppm,
            library_max=0.2,
            config=MassPriorConfig(
                center_ppm=-1.5,
                free_ppm=3.0,
                leader_off_ppm=5.0,
            ),
        )

        self.assertEqual(output, ["good", "bad", "other"])
        self.assertTrue(report["leader_move"])
        self.assertEqual(report["swap_index"], 1)

    def test_strong_library_match_is_left_alone(self):
        candidates = ["bad", "good", "other"]
        ppm = [20.0, -1.0, 8.0]

        output, report = apply_from_ppm(
            candidates,
            ppm,
            library_max=0.95,
        )

        self.assertEqual(output, candidates)
        self.assertEqual(report["status"], "library_gate")

    def test_no_close_candidate_keeps_original_order(self):
        candidates = ["leader", "tail1", "tail2"]
        ppm = [20.0, 10.0, 9.0]

        output, report = apply_from_ppm(
            candidates,
            ppm,
            library_max=None,
            config=MassPriorConfig(free_ppm=3.0),
        )

        self.assertEqual(output, candidates)
        self.assertFalse(report["leader_move"])

    def test_source_support_can_reject_a_close_candidate(self):
        candidates = ["bad", "good", "other"]
        ppm = [20.0, -1.0, 8.0]

        output, report = apply_from_ppm(
            candidates,
            ppm,
            library_max=0.2,
            config=MassPriorConfig(
                center_ppm=-1.5,
                free_ppm=3.0,
                leader_off_ppm=5.0,
                search_ranks=3,
                min_sources=2,
            ),
            source_counts=[4, 1, 2],
        )

        self.assertEqual(output, candidates)
        self.assertFalse(report["leader_move"])

    def test_source_support_accepts_a_supported_candidate(self):
        candidates = ["bad", "good", "other"]
        ppm = [20.0, -1.0, 8.0]

        output, report = apply_from_ppm(
            candidates,
            ppm,
            library_max=0.2,
            config=MassPriorConfig(
                center_ppm=-1.5,
                free_ppm=3.0,
                leader_off_ppm=5.0,
                search_ranks=3,
                min_sources=2,
            ),
            source_counts=[4, 2, 1],
        )

        self.assertEqual(output, ["good", "bad", "other"])
        self.assertEqual(report["source_count"], 2)

    def test_short_list_is_a_noop(self):
        output, report = apply_from_ppm(["only"], [20.0], library_max=0.0)

        self.assertEqual(output, ["only"])
        self.assertEqual(report["status"], "too_short")


if __name__ == "__main__":
    unittest.main()
