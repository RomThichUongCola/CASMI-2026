"""Measure the rank-1 margin rule on the honest timsTOF Class-2 dev set.

The question: if a challenger's predicted-fingerprint Tanimoto beats the current
leader's by more than ``tau``, and we promote the challenger to rank 1, what
happens? Rank 1 is where the points are (+0.5 per molecule) and also where every
previous learned rank-1 rule of this lineage lost, so the threshold has to be
measured, not guessed.

For every ``tau`` the report separates three things:

* how many rank-1 swaps the rule makes;
* how many of them were right (the challenger was the answer) and how many
  demoted a correct leader;
* paired MRR@25 against the base list, with a bootstrap interval.

A rule that only fires on 10-20 of 300 molecules is the only kind worth a
submission slot, so the sweep prints the swap count next to every interval.

Usage:
    .venv/bin/python scripts/eval_c2_rank1_margin.py \
        --candidates artifacts/c2_timstof_dev500/candidates.parquet \
        --pred-probs artifacts/c2_fpds/pred_probs_big.npy \
        --out artifacts/c2_fpds/rank1_margin.json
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
    order,
    paired_bootstrap,
)

TAUS = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.15, 0.20)


def apply_margin(
    base: list[str],
    fp: dict[str, float],
    *,
    tau: float,
    window: int,
) -> tuple[list[str], bool]:
    """Promote the best challenger within ``window`` places if it clears ``tau``."""
    leader = base[0]
    challengers = base[1 : 1 + window]
    if not challengers:
        return base, False
    best = max(challengers, key=lambda key: fp.get(key, 0.0))
    if fp.get(best, 0.0) - fp.get(leader, 0.0) > tau:
        return [best] + [key for key in base if key != best], True
    return base, False


def reciprocal_rank_vector(
    lists: dict[str, list[str]], truth: dict[str, str], cutoff: int = 25
) -> np.ndarray:
    values = []
    for query, ordered in lists.items():
        answer = truth[query]
        try:
            rank = ordered.index(answer) + 1
        except ValueError:
            rank = None
        values.append(1.0 / rank if rank and rank <= cutoff else 0.0)
    return np.asarray(values)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True, type=Path)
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
        "--bases",
        nargs="+",
        default=["ppm", "formula_ppm"],
        choices=["ppm", "formula_ppm"],
    )
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/c2_fpds/rank1_margin.json")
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
    truth = {query: query for query in candidates["query"].astype(str).unique()}
    grouped = list(candidates.groupby("query", sort=False))

    report: dict[str, object] = {
        "queries": len(grouped),
        "window": args.window,
        "bases": {},
    }
    for base_name in args.bases:
        base_lists = {q: order(frame, base_name) for q, frame in grouped}
        fp_maps = {
            q: dict(zip(frame["candidate_key"].astype(str), frame["fp_tanimoto"]))
            for q, frame in grouped
        }
        base_vector = reciprocal_rank_vector(base_lists, truth)
        base_top1 = int(sum(1 for q, lst in base_lists.items() if lst[0] == q))
        rows = []
        print(
            f"\nbase = {base_name}: MRR {base_vector.mean():.4f}, top-1 {base_top1}/{len(grouped)}"
        )
        print(
            f"{'tau':>6} {'swaps':>6} {'right':>6} {'wrong':>6} {'MRR':>7} {'top1':>5}  delta CI"
        )
        for tau in TAUS:
            swapped: dict[str, list[str]] = {}
            flags: dict[str, bool] = {}
            for q, lst in base_lists.items():
                swapped[q], flags[q] = apply_margin(
                    lst, fp_maps[q], tau=tau, window=args.window
                )
            vector = reciprocal_rank_vector(swapped, truth)
            paired = paired_bootstrap(base_vector, vector, draws=args.draws)
            n_swaps = int(sum(flags.values()))
            right = int(sum(1 for q, f in flags.items() if f and swapped[q][0] == q))
            wrong = n_swaps - right
            top1 = int(sum(1 for q, lst in swapped.items() if lst[0] == q))
            rows.append(
                {
                    "tau": tau,
                    "swaps": n_swaps,
                    "swaps_right": right,
                    "swaps_wrong": wrong,
                    "swaps_demoting_truth": int(
                        sum(
                            1
                            for q, f in flags.items()
                            if f and base_lists[q][0] == q and swapped[q][0] != q
                        )
                    ),
                    "mrr": float(vector.mean()),
                    "top1": top1,
                    "paired": paired,
                }
            )
            print(
                f"{tau:>6.2f} {n_swaps:>6} {right:>6} {wrong:>6} "
                f"{vector.mean():>7.4f} {top1:>5}  "
                f"{paired['delta']:+.4f} [{paired['lo']:+.4f}, {paired['hi']:+.4f}]"
            )
        report["bases"][base_name] = {
            "base_mrr": float(base_vector.mean()),
            "base_top1": base_top1,
            "rows": rows,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
