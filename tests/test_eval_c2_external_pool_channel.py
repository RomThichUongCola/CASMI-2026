from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.eval_c2_external_pool_channel import (
    _library_maxima,
    apply_external_policy,
    formula_for_gate,
    formula_matches,
    formulas_for_gate,
    insert_after_leader,
    mass_matches_query,
    replace_tail_if_supported,
)


class MassMatchTests(unittest.TestCase):
    def test_matches_neutral_and_proton_variants(self) -> None:
        neutral = 300.0
        self.assertTrue(mass_matches_query(neutral, neutral, None, ppm=10))
        self.assertTrue(
            mass_matches_query(neutral + 1.007276466, neutral, None, ppm=10)
        )
        self.assertTrue(
            mass_matches_query(neutral - 1.007276466, neutral, None, ppm=10)
        )

    def test_rejects_candidate_outside_all_windows(self) -> None:
        self.assertFalse(mass_matches_query(302.0, 300.0, 301.007276466, ppm=10))

    def test_missing_optional_library_column_disables_gate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidates.parquet"
            pd.DataFrame(
                {
                    "query": ["c2p000", "c2p000"],
                    "identity": ["A", "B"],
                }
            ).to_parquet(path, index=False)
            self.assertEqual(_library_maxima(path), {})

    def test_formula_gate_requires_normalized_exact_match(self) -> None:
        self.assertTrue(formula_matches("C10H16O2", "C10H16O2"))
        self.assertTrue(formula_matches("C10 H16 O2", "C10H16O2"))
        self.assertFalse(formula_matches("C10H16O2", "C10H14O2"))
        self.assertFalse(formula_matches(None, "C10H16O2"))

    def test_formula_gate_can_use_deployable_leader_formula(self) -> None:
        meta = {"q": {"formula": "C10H16O2"}}
        baseline = [{"candidate_key": "leader", "formula": "C9H14O2"}]
        self.assertEqual(
            formula_for_gate(
                query_id="q",
                meta=meta,
                baseline=baseline,
                source="leader",
            ),
            "C9H14O2",
        )
        self.assertEqual(
            formula_for_gate(
                query_id="q",
                meta=meta,
                baseline=baseline,
                source="oracle",
            ),
            "C10H16O2",
        )

    def test_formula_gate_rejects_unknown_source(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown formula source"):
            formula_for_gate(
                query_id="q",
                meta={"q": {"formula": "C10H16O2"}},
                baseline=[],
                source="guess",
            )

    def test_formula_gate_can_union_leader_formulas(self) -> None:
        baseline = [
            {"candidate_key": "leader", "formula": "C9H14O2"},
            {"candidate_key": "second", "formula": "C10H16O2"},
            {"candidate_key": "duplicate", "formula": "C10 H16 O2"},
            {"candidate_key": "fourth", "formula": "C11H18O2"},
        ]
        self.assertEqual(
            formulas_for_gate(
                query_id="q",
                meta={"q": {"formula": "C12H20O2"}},
                baseline=baseline,
                source="leader",
                leader_top_k=2,
            ),
            ["C9H14O2", "C10H16O2"],
        )


class ExternalPolicyTests(unittest.TestCase):
    def test_no_external_rows_keeps_baseline_order(self) -> None:
        baseline = [{"candidate_key": "base", "fragment_score": 0.5}]
        row = {
            "baseline": baseline,
            "external": [],
            "top_external_score": -1.0,
            "base_max_score": 0.4,
        }
        self.assertEqual(apply_external_policy(row, margin=0.0, top_k=3), baseline)

    def test_external_candidates_are_inserted_after_protected_leader(self) -> None:
        baseline = [
            {"candidate_key": "leader"},
            {"candidate_key": "base2"},
        ]
        external = [
            {"candidate_key": "ext2", "fragment_score": 0.7},
            {"candidate_key": "ext1", "fragment_score": 0.9},
            {"candidate_key": "leader", "fragment_score": 1.0},
        ]
        row = {
            "baseline": baseline,
            "external": external,
            "top_external_score": 0.9,
            "base_max_score": 0.4,
        }
        output = apply_external_policy(row, margin=0.1, top_k=2)
        self.assertEqual(
            [candidate["candidate_key"] for candidate in output],
            ["leader", "ext1", "ext2", "base2"],
        )

    def test_weak_external_evidence_does_not_change_order(self) -> None:
        baseline = [{"candidate_key": "leader"}, {"candidate_key": "base2"}]
        row = {
            "baseline": baseline,
            "external": [{"candidate_key": "ext", "fragment_score": 0.45}],
            "top_external_score": 0.45,
            "base_max_score": 0.4,
        }
        self.assertEqual(apply_external_policy(row, margin=0.1, top_k=3), baseline)

    def test_insertion_deduplicates_and_respects_limit(self) -> None:
        baseline = [
            {"candidate_key": "leader"},
            *[{"candidate_key": f"base{i}"} for i in range(2, 26)],
        ]
        selected = [
            {"candidate_key": "leader"},
            {"candidate_key": "base2"},
            {"candidate_key": "ext1"},
            {"candidate_key": "ext2"},
        ]
        output = insert_after_leader(baseline, selected, limit=25)
        self.assertEqual(len(output), 25)
        self.assertEqual(
            [candidate["candidate_key"] for candidate in output[:4]],
            ["leader", "ext1", "ext2", "base2"],
        )
        self.assertEqual(len({candidate["candidate_key"] for candidate in output}), 25)

    def test_tail_replacement_requires_a_score_margin(self) -> None:
        baseline = [
            {"candidate_key": "leader", "fragment_score": 1.0},
            {"candidate_key": "last", "fragment_score": 0.4},
        ]
        weak = [{"candidate_key": "ext", "fragment_score": 0.45}]
        strong = [{"candidate_key": "ext", "fragment_score": 0.6}]
        self.assertEqual(
            replace_tail_if_supported(baseline, weak, margin=0.1),
            baseline,
        )
        self.assertEqual(
            [
                candidate["candidate_key"]
                for candidate in replace_tail_if_supported(baseline, strong, margin=0.1)
            ],
            ["leader", "ext"],
        )

    def test_tail_replacement_keeps_baseline_candidates_when_no_novel_candidate(
        self,
    ) -> None:
        baseline = [
            {"candidate_key": "leader", "fragment_score": 1.0},
            {"candidate_key": "last", "fragment_score": 0.2},
        ]
        selected = [{"candidate_key": "last", "fragment_score": 0.9}]
        self.assertEqual(
            replace_tail_if_supported(baseline, selected, margin=0.0),
            baseline,
        )


if __name__ == "__main__":
    unittest.main()
