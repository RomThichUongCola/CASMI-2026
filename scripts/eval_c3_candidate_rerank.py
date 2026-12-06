"""Measure a deterministic candidate-rerank rule on saved Class-3 reports."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _candidate_score(
    candidate: dict,
    *,
    max_support: float,
    support_boost: float,
) -> float:
    score = float(candidate.get("score") or 0.0)
    support = float(candidate.get("support") or 0.0)
    if str(candidate.get("method")) != "fragment" or max_support <= 0:
        return score
    return score + float(support_boost) * support / max_support


def rerank_report(
    payload: dict,
    *,
    support_boost: float,
) -> tuple[list[dict], list[dict]]:
    """Return before/after rows for every query, including misses."""
    if not math.isfinite(float(support_boost)) or support_boost < 0:
        raise ValueError("support_boost must be finite and non-negative")
    before_rows = []
    after_rows = []
    for query in payload.get("rows", []):
        candidates = list(query.get("generated_top25") or [])
        truth = str(query.get("metric_key"))
        max_support = max(
            (
                float(candidate.get("support") or 0.0)
                for candidate in candidates
                if str(candidate.get("method")) == "fragment"
            ),
            default=0.0,
        )
        before = sorted(
            enumerate(candidates, start=1),
            key=lambda item: (-float(item[1].get("score") or 0.0), item[0]),
        )
        after = sorted(
            enumerate(candidates, start=1),
            key=lambda item: (
                -_candidate_score(
                    item[1],
                    max_support=max_support,
                    support_boost=support_boost,
                ),
                item[0],
            ),
        )
        before_rank = next(
            (
                rank
                for rank, candidate in enumerate(before, start=1)
                if str(candidate[1].get("key")) == truth
            ),
            None,
        )
        after_rank = next(
            (
                rank
                for rank, candidate in enumerate(after, start=1)
                if str(candidate[1].get("key")) == truth
            ),
            None,
        )
        base_row = {
            "query": str(query.get("key")),
            "truth": truth,
            "rank_before": before_rank,
            "rr_before": 1.0 / before_rank if before_rank else 0.0,
        }
        before_rows.append(base_row)
        after_rows.append(
            {
                **base_row,
                "rank_after": after_rank,
                "rr_after": 1.0 / after_rank if after_rank else 0.0,
                "top1_before": before_rank == 1,
                "top1_after": after_rank == 1,
            }
        )
    return before_rows, after_rows


def _bootstrap_delta(
    rows: list[dict],
    *,
    n_boot: int,
    seed: int,
) -> dict:
    if not rows:
        return {"delta": 0.0, "lo": 0.0, "hi": 0.0, "p_better": 0.0}
    before = np.asarray([row["rr_before"] for row in rows], dtype=np.float64)
    after = np.asarray([row["rr_after"] for row in rows], dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(rows), size=(n_boot, len(rows)))
    delta = after[indices].mean(axis=1) - before[indices].mean(axis=1)
    return {
        "delta": float(after.mean() - before.mean()),
        "lo": float(np.quantile(delta, 0.025)),
        "hi": float(np.quantile(delta, 0.975)),
        "p_better": float((delta > 0).mean()),
    }


def summarize(rows: list[dict], *, n_boot: int, seed: int) -> dict:
    count = len(rows)
    if not count:
        return {
            "queries": 0,
            "coverage_before": 0.0,
            "coverage_after": 0.0,
            "top1_before": 0.0,
            "top1_after": 0.0,
            "mrr_before": 0.0,
            "mrr_after": 0.0,
            "paired": _bootstrap_delta([], n_boot=n_boot, seed=seed),
        }
    return {
        "queries": count,
        "coverage_before": sum(row["rank_before"] is not None for row in rows) / count,
        "coverage_after": sum(row["rank_after"] is not None for row in rows) / count,
        "top1_before": sum(bool(row["top1_before"]) for row in rows) / count,
        "top1_after": sum(bool(row["top1_after"]) for row in rows) / count,
        "mrr_before": sum(row["rr_before"] for row in rows) / count,
        "mrr_after": sum(row["rr_after"] for row in rows) / count,
        "paired": _bootstrap_delta(rows, n_boot=n_boot, seed=seed),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True, action="append", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--support-boost", type=float, default=0.05)
    parser.add_argument("--n-boot", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = {
        "config": {
            "support_boost": args.support_boost,
            "n_boot": args.n_boot,
            "seed": args.seed,
        },
        "datasets": {},
    }
    deltas = []
    for path in args.report:
        payload = json.loads(path.read_text(encoding="utf-8"))
        _before, after = rerank_report(
            payload,
            support_boost=args.support_boost,
        )
        summary = summarize(after, n_boot=args.n_boot, seed=args.seed)
        report["datasets"][str(path)] = summary
        deltas.append(summary["paired"]["delta"])
    report["mean_dataset_delta"] = float(np.mean(deltas)) if deltas else 0.0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
