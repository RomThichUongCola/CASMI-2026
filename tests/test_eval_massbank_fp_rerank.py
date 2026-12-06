import unittest

import pandas as pd

from scripts.eval_massbank_fp_rerank import (
    _validate_alignment,
    build_candidate_evidence,
)


class MassBankFingerprintRerankTest(unittest.TestCase):
    def test_build_candidate_evidence_preserves_order_and_deduplicates(self):
        rows = [
            {
                "key": "AAAAAAAAAAAAAA",
                "metric_key": "AAAAAAAAAAAAAA",
                "generated_top25": [
                    {"key": "FIRSTKEY000000", "smiles": "C", "score": 0.9},
                    {"key": "FIRSTKEY000000", "smiles": "C", "score": 0.8},
                    {"key": "SECONDKEY00000", "smiles": "CC", "score": 0.7},
                ],
            },
            {
                "key": "BBBBBBBBBBBBBB",
                "metric_key": "BBBBBBBBBBBBBB",
                "generated_top25": [],
            },
        ]

        evidence, truth = build_candidate_evidence(
            rows,
            candidate_field="generated_top25",
        )

        self.assertEqual(
            truth,
            {
                "mb000": "AAAAAAAAAAAAAA",
                "mb001": "BBBBBBBBBBBBBB",
            },
        )
        first = evidence.loc[evidence["molecule_id"].eq("mb000")]
        self.assertEqual(
            first["candidate_key"].tolist(),
            ["FIRSTKEY000000", "SECONDKEY00000"],
        )
        self.assertEqual(first["baseline_rank"].tolist(), [1, 2])

    def test_build_candidate_evidence_respects_candidate_limit(self):
        rows = [
            {
                "key": "AAAAAAAAAAAAAA",
                "generated_top25": [
                    {"key": "FIRSTKEY000000", "smiles": "C"},
                    {"key": "SECONDKEY00000", "smiles": "CC"},
                    {"key": "THIRDKEY000000", "smiles": "CCC"},
                ],
            }
        ]

        evidence, _ = build_candidate_evidence(
            rows,
            candidate_field="generated_top25",
            max_candidates=2,
        )

        self.assertEqual(
            evidence["candidate_key"].tolist(),
            ["FIRSTKEY000000", "SECONDKEY00000"],
        )

    def test_alignment_accepts_raw_query_key_with_distinct_metric_key(self):
        queries = pd.DataFrame({"key14": ["RAWKEY00000000"]})
        rows = [
            {
                "key": "RAWKEY00000000",
                "metric_key": "METRICKEY00000",
                "generated_top25": [],
            }
        ]

        _validate_alignment(queries, rows)


if __name__ == "__main__":
    unittest.main()
