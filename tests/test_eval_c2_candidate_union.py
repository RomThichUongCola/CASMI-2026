import unittest

from scripts.eval_c2_candidate_union import evaluate


class CandidateUnionEvaluationTest(unittest.TestCase):
    def test_pubchem_source_promotes_truth_over_baseline_rank_one(self):
        sources = {
            "base": {
                "q": [
                    ("UHOVQNZJYSORNB", "c1ccccc1"),
                    ("ISWSIDIOOBJBQZ", "Oc1ccccc1"),
                ]
            },
            "pc": {
                "q": [
                    ("ISWSIDIOOBJBQZ", "Oc1ccccc1"),
                ]
            },
        }
        meta = {
            "q": {
                "formula": "C6H6O",
                "neutral_mass": 94.041864812,
                "source": "synthetic",
            }
        }
        truth = {"q": "ISWSIDIOOBJBQZ"}
        glacier = {
            "q": {
                "c1ccccc1": -2.0,
                "Oc1ccccc1": 2.0,
            }
        }

        report, ranked, per_query = evaluate(
            sources,
            meta,
            truth,
            glacier,
        )

        self.assertAlmostEqual(report["base"]["mrr"], 0.5)
        self.assertAlmostEqual(report["glacier_blends"]["glacier_w0.5"]["mrr"], 1.0)
        self.assertEqual(ranked["base"]["q"][0], "c1ccccc1")
        self.assertEqual(ranked["glacier_w0.5"]["q"][0], "Oc1ccccc1")
        self.assertEqual(ranked["tail_safe_glacier_w0.5"]["q"][:2], ["c1ccccc1", "Oc1ccccc1"])
        self.assertEqual(per_query.iloc[0]["rank_base"], 2)
        self.assertEqual(per_query.iloc[0]["rank_glacier_w0.5"], 1)
        self.assertAlmostEqual(report["paired_vs_base"]["delta"], 0.5)


if __name__ == "__main__":
    unittest.main()
