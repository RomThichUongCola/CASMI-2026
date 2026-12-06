import os
from pathlib import Path
import subprocess
import sys
import unittest

import pandas as pd

from scripts.eval_c3_fingerprint_rerank import (
    _rank_metrics,
    candidate_fingerprints,
    predicted_query_fingerprints,
    query_fingerprints,
    rerank,
)


class FingerprintRerankTests(unittest.TestCase):
    def _fixtures(self):
        queries = pd.DataFrame(
            {
                "smiles": ["CCO", "CCN"],
            }
        )
        evidence = pd.DataFrame(
            {
                "molecule_id": ["c3p000", "c3p000", "c3p001", "c3p001"],
                "baseline_rank": [1, 2, 1, 2],
                "candidate_key": ["a", "b", "c", "d"],
                "candidate_index": [1, 2, 1, 2],
                "smiles": ["CCC", "CCO", "CCCl", "CCN"],
            }
        )
        truth = {"c3p000": "b", "c3p001": "d"}
        return queries, evidence, truth

    def test_oracle_fingerprint_moves_exact_structure_to_top(self):
        queries, evidence, truth = self._fixtures()
        query_bits = query_fingerprints(queries)
        candidate_bits = candidate_fingerprints(evidence)
        result = rerank(
            evidence,
            query_bits,
            candidate_bits,
            protect_leader=False,
        )
        metrics = _rank_metrics(result, truth, "rerank_rank")
        self.assertEqual(metrics["top1"], 1.0)
        self.assertEqual(metrics["coverage"], 1.0)
        self.assertEqual(
            result.loc[
                result["molecule_id"].eq("c3p000")
            ].sort_values("rerank_rank")["candidate_key"].tolist(),
            ["b", "a"],
        )

    def test_leader_protection_keeps_baseline_rank_one(self):
        queries, evidence, truth = self._fixtures()
        query_bits = query_fingerprints(queries)
        candidate_bits = candidate_fingerprints(evidence)
        result = rerank(
            evidence,
            query_bits,
            candidate_bits,
            protect_leader=True,
        )
        metrics = _rank_metrics(result, truth, "rerank_rank")
        self.assertEqual(metrics["top1"], 0.0)
        self.assertEqual(
            result.loc[
                result["molecule_id"].eq("c3p000")
            ].sort_values("rerank_rank")["candidate_key"].tolist(),
            ["a", "b"],
        )

    def test_predicted_fingerprints_work_from_top_level_script_import(self):
        scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            [str(scripts_dir), env.get("PYTHONPATH", "")]
        )
        code = """
import pandas as pd
import eval_c3_fingerprint_rerank as module

try:
    module.predicted_query_fingerprints(
        pd.DataFrame({"smiles": ["CCO"]}),
        "missing-embeddings.npy",
        "missing-checkpoint.pt",
        thresholds=[0.5],
    )
except FileNotFoundError:
    print("checkpoint_missing")
"""

        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("checkpoint_missing", result.stdout)


if __name__ == "__main__":
    unittest.main()
