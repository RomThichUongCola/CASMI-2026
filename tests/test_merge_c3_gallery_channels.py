import json
from pathlib import Path
import tempfile
import unittest

from scripts.merge_c3_gallery_channels import merge_reports


class GalleryChannelMergeTest(unittest.TestCase):
    def test_union_recovers_candidate_missing_from_base(self):
        base = {
            "rows": [
                {
                    "key": "Q1",
                    "metric_key": "T1",
                    "generated_top25": [
                        {"key": "A", "score": 0.9},
                        {"key": "B", "score": 0.8},
                    ],
                }
            ]
        }
        expanded = {
            "rows": [
                {
                    "key": "Q1",
                    "metric_key": "T1",
                    "generated_top25": [
                        {"key": "T1", "score": 0.7},
                    ],
                }
            ]
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            left = root / "left.json"
            right = root / "right.json"
            left.write_text(json.dumps(base), encoding="utf-8")
            right.write_text(json.dumps(expanded), encoding="utf-8")
            report, rows = merge_reports(left, right)

        self.assertEqual(report["base"]["covered"], 0)
        self.assertEqual(report["expanded"]["covered"], 1)
        self.assertEqual(report["union"]["covered"], 1)
        self.assertEqual(rows.loc[0, "rank_union"], 3)

    def test_union_keeps_highest_duplicate_score(self):
        base = {
            "rows": [
                {
                    "key": "Q1",
                    "metric_key": "T1",
                    "generated_top25": [{"key": "A", "score": 0.1}],
                }
            ]
        }
        expanded = {
            "rows": [
                {
                    "key": "Q1",
                    "metric_key": "T1",
                    "generated_top25": [
                        {"key": "A", "score": 0.9},
                        {"key": "T1", "score": 0.2},
                    ],
                }
            ]
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            left = root / "left.json"
            right = root / "right.json"
            left.write_text(json.dumps(base), encoding="utf-8")
            right.write_text(json.dumps(expanded), encoding="utf-8")
            report, rows = merge_reports(left, right)

        self.assertEqual(report["union"]["top1"], 0.0)
        self.assertEqual(rows.loc[0, "rank_union"], 2)

    def test_rrf_can_block_an_outside_candidate_at_rank_one(self):
        base = {
            "rows": [
                {
                    "key": "Q1",
                    "metric_key": "T1",
                    "generated_top25": [
                        {"key": "A", "score": 0.9},
                        {"key": "T1", "score": 0.1},
                    ],
                }
            ]
        }
        expanded = {
            "rows": [
                {
                    "key": "Q1",
                    "metric_key": "T1",
                    "generated_top25": [
                        {"key": "T1", "score": 10.0},
                        {"key": "A", "score": 9.0},
                    ],
                }
            ]
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            left = root / "left.json"
            right = root / "right.json"
            left.write_text(json.dumps(base), encoding="utf-8")
            right.write_text(json.dumps(expanded), encoding="utf-8")
            report, rows = merge_reports(
                left,
                right,
                fusion="rrf",
                base_weight=0.6,
                rank_constant=2.0,
            )

        self.assertEqual(report["union"]["top1"], 0.0)
        self.assertEqual(rows.loc[0, "rank_union"], 2)


if __name__ == "__main__":
    unittest.main()
