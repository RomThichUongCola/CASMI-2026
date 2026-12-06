"""Evaluate the DreaMS base + adapted-embedding Class-3 candidate ensemble."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

try:
    from .merge_c3_gallery_channels import merge_reports
except ImportError:
    from merge_c3_gallery_channels import merge_reports


def _rr(rank: int | None, cutoff: int = 25) -> float:
    return 1.0 / rank if rank is not None and rank <= cutoff else 0.0


def aggregate_pairs(
    pair_rows: dict[str, list[dict]],
    *,
    n_boot: int = 50_000,
    seed: int = 2026,
) -> dict:
    """Average RR per molecule key across the splits where it appears."""
    before: dict[str, list[float]] = defaultdict(list)
    after: dict[str, list[float]] = defaultdict(list)
    for rows in pair_rows.values():
        for row in rows:
            key = str(row["key"])
            before[key].append(_rr(row.get("rank_base")))
            after[key].append(_rr(row.get("rank_union")))
    keys = sorted(before)
    if not keys:
        raise ValueError("no query rows to aggregate")
    left = np.asarray([np.mean(before[key]) for key in keys], dtype=np.float64)
    right = np.asarray([np.mean(after[key]) for key in keys], dtype=np.float64)
    delta = right - left
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    samples = right[indices].mean(axis=1) - left[indices].mean(axis=1)
    return {
        "unique_keys": len(keys),
        "appearances": int(sum(len(before[key]) for key in keys)),
        "base_mrr": float(left.mean()),
        "ensemble_mrr": float(right.mean()),
        "paired": {
            "delta": float(delta.mean()),
            "lo": float(np.quantile(samples, 0.025)),
            "hi": float(np.quantile(samples, 0.975)),
            "p_better": float((samples > 0).mean()),
        },
        "keys_better": int((delta > 0).sum()),
        "keys_worse": int((delta < 0).sum()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pair",
        action="append",
        nargs=3,
        metavar=("NAME", "BASE_REPORT", "ADAPTED_REPORT"),
        required=True,
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--base-weight", type=float, default=0.5)
    parser.add_argument("--rank-constant", type=float, default=2.0)
    parser.add_argument("--n-boot", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = {}
    pair_rows = {}
    for name, base, adapted in args.pair:
        base_path = Path(base)
        adapted_path = Path(adapted)
        report, per_query = merge_reports(
            base_path,
            adapted_path,
            fusion="rrf",
            base_weight=args.base_weight,
            rank_constant=args.rank_constant,
        )
        datasets[name] = report
        pair_rows[name] = per_query.to_dict("records")
    output = {
        "config": {
            "fusion": "rrf",
            "base_weight": args.base_weight,
            "rank_constant": args.rank_constant,
            "n_boot": args.n_boot,
            "seed": args.seed,
        },
        "datasets": datasets,
        "aggregate": aggregate_pairs(
            pair_rows,
            n_boot=args.n_boot,
            seed=args.seed,
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=1))


if __name__ == "__main__":
    main()
