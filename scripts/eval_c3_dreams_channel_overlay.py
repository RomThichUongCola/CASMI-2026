"""Evaluate a leader-protected DreaMS channel overlay on saved Class-3 reports."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import pandas as pd

try:
    from .build_c3_dreams_channel import merge_channel_candidates
    from .merge_c3_gallery_channels import _bootstrap_by_query, _rank
except ImportError:
    from build_c3_dreams_channel import merge_channel_candidates
    from merge_c3_gallery_channels import _bootstrap_by_query, _rank


def _metrics(ranks: list[int | None]) -> dict:
    count = len(ranks)
    return {
        "queries": count,
        "covered": int(sum(rank is not None and rank <= 25 for rank in ranks)),
        "coverage": (
            float(sum(rank is not None and rank <= 25 for rank in ranks) / count)
            if count
            else 0.0
        ),
        "top1": (
            float(sum(rank == 1 for rank in ranks) / count) if count else 0.0
        ),
        "mrr": (
            float(
                sum(
                    1.0 / rank
                    for rank in ranks
                    if rank is not None and rank <= 25
                )
                / count
            )
            if count
            else 0.0
        ),
    }


def evaluate_pair(
    base: dict,
    channel: pd.DataFrame,
    *,
    base_weight: float,
    rank_constant: float,
    preserve_top: int,
    max_candidates: int = 25,
) -> tuple[dict, pd.DataFrame]:
    channel_groups = {
        str(molecule_id): group.sort_values("rank", kind="stable")
        for molecule_id, group in channel.groupby("molecule_id", sort=False)
    }
    before: list[int | None] = []
    after: list[int | None] = []
    per_query = []
    for row in base.get("rows", []):
        query_id = str(row.get("molecule_id", row.get("key")))
        target = str(row.get("metric_key", query_id))
        base_candidates = list(row.get("generated_top25") or [])
        selected = channel_groups.get(query_id)
        channel_candidates = (
            [
                {
                    "key": str(candidate.candidate_key),
                    "smiles": str(candidate.smiles),
                    "score": float(candidate.rrf_score),
                }
                for candidate in selected.itertuples(index=False)
            ]
            if selected is not None
            else []
        )
        merged = merge_channel_candidates(
            base_candidates,
            channel_candidates,
            base_weight=base_weight,
            rank_constant=rank_constant,
            preserve_top=preserve_top,
            max_candidates=max_candidates,
        )
        rank_before = _rank(base_candidates, target)
        rank_after = _rank(merged, target)
        before.append(rank_before)
        after.append(rank_after)
        per_query.append(
            {
                "molecule_id": query_id,
                "target": target,
                "rank_before": rank_before,
                "rank_after": rank_after,
                "n_before": len(base_candidates),
                "n_channel": len(channel_candidates),
                "n_after": len(merged),
                "leader_before": (
                    str(base_candidates[0].get("key"))
                    if base_candidates
                    else None
                ),
                "leader_after": (
                    str(merged[0].get("key")) if merged else None
                ),
            }
        )
    before_hits = {
        index
        for index, rank in enumerate(before)
        if rank is not None and rank <= 25
    }
    after_hits = {
        index
        for index, rank in enumerate(after)
        if rank is not None and rank <= 25
    }
    result = {
        "base": _metrics(before),
        "treatment": _metrics(after),
        "new_hits": len(after_hits - before_hits),
        "lost_hits": len(before_hits - after_hits),
        "leader_changed": int(
            sum(
                row["leader_before"] != row["leader_after"]
                for row in per_query
            )
        ),
    }
    return result, pd.DataFrame(per_query)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair",
        action="append",
        nargs=3,
        metavar=("NAME", "BASE_REPORT", "CHANNEL_PARQUET"),
        required=True,
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-weight", type=float, default=0.5)
    parser.add_argument("--rank-constant", type=float, default=2.0)
    parser.add_argument("--preserve-top", type=int, default=1)
    parser.add_argument("--max-candidates", type=int, default=25)
    parser.add_argument("--n-boot", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    datasets = {}
    ranks_by_pair: dict[str, list[dict]] = {}
    for name, base_path, channel_path in args.pair:
        base = json.loads(Path(base_path).read_text(encoding="utf-8"))
        channel = pd.read_parquet(channel_path)
        result, per_query = evaluate_pair(
            base,
            channel,
            base_weight=args.base_weight,
            rank_constant=args.rank_constant,
            preserve_top=args.preserve_top,
            max_candidates=args.max_candidates,
        )
        datasets[name] = result
        per_query.to_csv(args.out / f"{name}_per_query.csv", index=False)
        ranks_by_pair[name] = per_query.to_dict("records")

    before_by_key: dict[str, list[int | None]] = defaultdict(list)
    after_by_key: dict[str, list[int | None]] = defaultdict(list)
    for rows in ranks_by_pair.values():
        for row in rows:
            key = str(row["molecule_id"])
            before_by_key[key].append(row["rank_before"])
            after_by_key[key].append(row["rank_after"])
    aggregate = _bootstrap_by_query(
        before_by_key,
        after_by_key,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    aggregate["unique_keys"] = len(before_by_key)
    report = {
        "config": {
            "base_weight": float(args.base_weight),
            "rank_constant": float(args.rank_constant),
            "preserve_top": int(args.preserve_top),
            "max_candidates": int(args.max_candidates),
        },
        "datasets": datasets,
        "aggregate": aggregate,
    }
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
