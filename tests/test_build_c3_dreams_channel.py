import unittest

from scripts.build_c3_dreams_channel import (
    build_channel,
    merge_channel_candidates,
    verify_mass_window,
)


class BuildC3DreamsChannelTest(unittest.TestCase):
    def test_rrf_combines_base_and_adapted_ranks(self):
        base = {
            "rows": [
                {
                    "key": "Q1",
                    "generated_top25": [
                        {"key": "A", "smiles": "CC"},
                        {"key": "B", "smiles": "CCC"},
                    ],
                }
            ]
        }
        adapted = {
            "rows": [
                {
                    "key": "Q1",
                    "generated_top25": [
                        {"key": "B", "smiles": "CCC"},
                        {"key": "A", "smiles": "CC"},
                    ],
                }
            ]
        }

        frame, manifest = build_channel(base, adapted)

        self.assertEqual(
            frame.sort_values("rank")["candidate_key"].tolist(),
            ["A", "B"],
        )
        self.assertEqual(frame.loc[frame.candidate_key == "A", "base_rank"].item(), 1)
        self.assertEqual(
            frame.loc[frame.candidate_key == "A", "adapted_rank"].item(),
            2,
        )
        self.assertEqual(manifest["rows"], 2)
        self.assertTrue(manifest["checks"]["unique_molecule_candidate"])

    def test_duplicate_candidates_are_collapsed_and_contract_is_enforced(self):
        base_candidates = [
            {"key": f"K{index}", "smiles": f"C{'C' * index}"}
            for index in range(30)
        ]
        adapted_candidates = base_candidates[::-1]
        base = {"rows": [{"key": "Q", "generated_top25": base_candidates}]}
        adapted = {
            "rows": [{"key": "Q", "generated_top25": adapted_candidates}]
        }

        frame, manifest = build_channel(base, adapted)

        self.assertEqual(len(frame), 25)
        self.assertEqual(frame["candidate_key"].nunique(), 25)
        self.assertEqual(frame["rank"].min(), 1)
        self.assertEqual(frame["rank"].max(), 25)
        self.assertEqual(manifest["max_candidates"], 25)

    def test_query_key_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            build_channel(
                {"rows": [{"key": "Q1", "generated_top25": []}]},
                {"rows": [{"key": "Q2", "generated_top25": []}]},
            )

    def test_mass_window_uses_query_derived_neutral_mass(self):
        base = {
            "rows": [
                {
                    "key": "Q1",
                    "neutral_mass": 46.041864812,
                    "generated_top25": [
                        {"key": "ETHANOL", "smiles": "CCO"},
                    ],
                }
            ]
        }
        frame, _ = build_channel(base, base)

        audit = verify_mass_window(frame, base, base, ppm=10.0)

        self.assertEqual(audit["mass_violations"], 0)
        self.assertEqual(audit["invalid_candidates"], 0)

    def test_channel_merge_protects_leader_and_deduplicates(self):
        base = [
            {"key": "LEADER", "smiles": "CC"},
            {"key": "BASE2", "smiles": "CCC"},
        ]
        channel = [
            {"key": "NEW", "smiles": "CO"},
            {"key": "LEADER", "smiles": "CC"},
            {"key": "BASE2", "smiles": "CCC"},
        ]

        merged = merge_channel_candidates(
            base,
            channel,
            preserve_top=1,
        )

        self.assertEqual(merged[0]["key"], "LEADER")
        keys = [candidate["key"] for candidate in merged]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertIn("NEW", keys)


if __name__ == "__main__":
    unittest.main()
