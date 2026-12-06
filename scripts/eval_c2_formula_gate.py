"""Measure the msbuddy formula gate on the honest timsTOF Class-2 dev set.

The dev-set policies so far used the TRUE molecular formula of the query, which
is oracle information. The deployable version infers formulas from
precursor m/z + adduct + MS/MS with msbuddy, so this script replaces the oracle
gate with msbuddy's top-1 and top-5 formula sets and measures what survives.

Inputs:
  * the honest candidate table from ``build_c2_timstof_dev.py``;
  * ``per_query.csv`` from ``eval_msbuddy_formula.py`` run on the same 300
    queries (``formula_candidates`` column, semicolon separated, ranked);
  * predicted-fingerprint probabilities from ``probe_c2_fp_dev.py``.

Policy names follow ``eval_c2_dev_policies.py``; the gate suffix says which
formula set is used: ``top1``, ``top5``, or ``oracle`` (the truth formula).

Usage:
    .venv/bin/python scripts/eval_c2_formula_gate.py \
        --candidates artifacts/c2_timstof_dev500/candidates.parquet \
        --msbuddy artifacts/msbuddy_formula/c2dev_5ppm_halogen/per_query.csv \
        --pred-probs artifacts/c2_fpds/pred_probs_big.npy \
        --out artifacts/c2_fpds/formula_gate.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_c2_dev_policies import (  # noqa: E402
    assign_fingerprint_similarity,
    paired_bootstrap,
    reciprocal_rank_vector,
)


def zscore(values: np.ndarray) -> np.ndarray:
    return (values - values.mean()) / (values.std() + 1e-9)


def order_policy(frame: pd.DataFrame, policy: str) -> list[str]:
    """Order one query's candidates.

    ``policy`` is ``<gate>.<scorer>`` where gate is ``none``, ``top1``, ``top5``
    or ``oracle``, and scorer is ``ppm``, ``fp`` or ``blend``.
    """
    gate, _, scorer = policy.partition(".")
    frame = frame.assign(
        _ppm=-zscore(frame["abs_ppm"].to_numpy(dtype=float)),
        _fp=zscore(frame["fp_tanimoto"].to_numpy(dtype=float)),
    )
    frame = frame.assign(_blend=frame["_ppm"] + frame["_fp"])
    gate_column = {
        "none": None,
        "top1": "formula_top1",
        "top5": "formula_top5",
        "oracle": "formula_match",
    }[gate]
    keys = {"ppm": "abs_ppm", "fp": "fp_tanimoto", "blend": "_blend"}[scorer]
    ascending = keys == "abs_ppm"
    columns = [keys, "abs_ppm"] if not ascending else [keys]
    directions = [ascending, True] if not ascending else [True]
    if gate_column is not None:
        columns = [gate_column, *columns]
        directions = [False, *directions]
    return (
        frame.sort_values(columns, ascending=directions)["candidate_key"]
        .astype(str)
        .tolist()
    )


def formula_sets(per_query: pd.DataFrame, top_k: int) -> dict[str, set[str]]:
    output: dict[str, set[str]] = {}
    for row in per_query.itertuples(index=False):
        raw = getattr(row, "formula_candidates", "") or ""
        formulas = [part.strip() for part in str(raw).split(";") if part.strip()]
        output[str(row.source_key)] = set(formulas[:top_k])
    return output


def msbuddy_recall(per_query: pd.DataFrame) -> dict:
    ranks = pd.to_numeric(per_query["truth_rank"], errors="coerce")
    present = ranks.notna()
    values = ranks[present].astype(float)
    return {
        "queries": int(len(per_query)),
        "covered": int(present.sum()),
        "top1": float((values <= 1).mean()) if len(values) else 0.0,
        "top3": float((values <= 3).mean()) if len(values) else 0.0,
        "top5": float((values <= 5).mean()) if len(values) else 0.0,
        "median_truth_rank": float(values.median()) if len(values) else None,
        "median_candidates": float(
            pd.to_numeric(per_query["n_candidates"], errors="coerce").median()
        ),
    }


POLICIES = (
    "none.ppm",
    "none.blend",
    "oracle.ppm",
    "oracle.fp",
    "top1.ppm",
    "top1.blend",
    "top5.ppm",
    "top5.fp",
    "top5.blend",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--msbuddy", required=True, type=Path)
    parser.add_argument("--pred-probs", required=True, type=Path)
    parser.add_argument(
        "--candidate-fp", type=Path, default=Path("artifacts/c2_fpds/candidate_fp.npz")
    )
    parser.add_argument(
        "--row-index",
        type=Path,
        default=Path("artifacts/c2_fpds/candidate_row_index.npy"),
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/c2_fpds/formula_gate.json")
    )
    parser.add_argument("--draws", type=int, default=4000)
    args = parser.parse_args()

    candidates = pd.read_parquet(args.candidates)
    prob = np.load(args.pred_probs)
    candidate_fp = np.load(args.candidate_fp)["fp"]
    row_index = np.load(args.row_index)
    candidates = candidates.assign(
        fp_tanimoto=assign_fingerprint_similarity(
            candidates, prob, candidate_fp, row_index
        )
    )

    per_query = pd.read_csv(args.msbuddy)
    top1 = formula_sets(per_query, 1)
    top5 = formula_sets(per_query, 5)
    candidates = candidates.assign(
        formula_top1=[
            str(f) in top1.get(str(q), set())
            for q, f in zip(candidates["query"], candidates["formula"])
        ],
        formula_top5=[
            str(f) in top5.get(str(q), set())
            for q, f in zip(candidates["query"], candidates["formula"])
        ],
    )

    truth = {query: query for query in candidates["query"].astype(str).unique()}
    grouped = list(candidates.groupby("query", sort=False))
    lists = {
        policy: {q: order_policy(g, policy) for q, g in grouped} for policy in POLICIES
    }
    vectors = {
        policy: reciprocal_rank_vector(lists[policy], truth) for policy in POLICIES
    }

    baseline = reciprocal_rank_vector(lists["none.ppm"], truth)
    oracle = reciprocal_rank_vector(lists["oracle.ppm"], truth)
    rows = {}
    for policy in POLICIES:
        vector = vectors[policy]
        rows[policy] = {
            "mrr": float(vector.mean()),
            "top1": int(sum(1 for q, lst in lists[policy].items() if lst[0] == q)),
            "vs_none_ppm": paired_bootstrap(baseline, vector, draws=args.draws),
            "vs_oracle_ppm": paired_bootstrap(oracle, vector, draws=args.draws),
        }

    print("msbuddy on dev:", json.dumps(msbuddy_recall(per_query)))
    print(
        f"{'policy':14s} {'MRR':>7} {'top1':>5}  delta vs none.ppm           delta vs oracle.ppm"
    )
    for policy in POLICIES:
        row = rows[policy]
        a = row["vs_none_ppm"]
        b = row["vs_oracle_ppm"]
        print(
            f"{policy:14s} {row['mrr']:>7.4f} {row['top1']:>5}  "
            f"{a['delta']:+.4f} [{a['lo']:+.4f}, {a['hi']:+.4f}]   "
            f"{b['delta']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}]"
        )

    report = {
        "candidates": str(args.candidates),
        "msbuddy": str(args.msbuddy),
        "msbuddy_recall": msbuddy_recall(per_query),
        "queries": int(len(truth)),
        "rows": rows,
        "gate_sizes": {
            "mean_top1_matches": float(candidates["formula_top1"].mean()),
            "mean_top5_matches": float(candidates["formula_top5"].mean()),
            "mean_oracle_matches": float(candidates["formula_match"].mean()),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
