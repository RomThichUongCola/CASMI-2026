"""Merge two Class-3 channel reports and measure the union candidate list."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _rank(candidates: list[dict], target: str) -> int | None:
    for index, candidate in enumerate(candidates, start=1):
        if str(candidate.get("key", "")) == str(target):
            return index
    return None


def _merge_candidates(*lists: list[dict]) -> list[dict]:
    best: dict[str, dict] = {}
    for candidates in lists:
        for candidate in candidates:
            key = str(candidate.get("key", ""))
            if not key:
                continue
            if key not in best or float(candidate.get("score", -np.inf)) > float(
                best[key].get("score", -np.inf)
            ):
                best[key] = candidate
    return sorted(
        best.values(),
        key=lambda candidate: (-float(candidate.get("score", -np.inf)), candidate["key"]),
    )


def _rrf_candidates(
    base: list[dict],
    expanded: list[dict],
    *,
    base_weight: float,
    rank_constant: float,
) -> list[dict]:
    if not 0.0 <= base_weight <= 1.0:
        raise ValueError("base_weight must be between 0 and 1")
    if rank_constant < 0:
        raise ValueError("rank_constant must be non-negative")
    best: dict[str, dict] = {}
    scores: dict[str, float] = defaultdict(float)
    for weight, candidates in (
        (base_weight, base),
        (1.0 - base_weight, expanded),
    ):
        for rank, candidate in enumerate(candidates, start=1):
            key = str(candidate.get("key", ""))
            if not key:
                continue
            scores[key] += float(weight) / (rank_constant + rank)
            previous = best.get(key)
            if previous is None or float(candidate.get("score", -np.inf)) > float(
                previous.get("score", -np.inf)
            ):
                best[key] = candidate
    return sorted(best.values(), key=lambda candidate: (-scores[candidate["key"]], candidate["key"]))


def _metrics(ranks: list[int | None], cutoff: int = 25) -> dict:
    covered = sum(rank is not None and rank <= cutoff for rank in ranks)
    return {
        "queries": len(ranks),
        "covered": int(covered),
        "coverage": float(covered / len(ranks)) if ranks else 0.0,
        "top1": float(sum(rank == 1 for rank in ranks) / len(ranks))
        if ranks
        else 0.0,
        "mrr": float(
            sum(1.0 / rank for rank in ranks if rank is not None and rank <= cutoff)
            / len(ranks)
        )
        if ranks
        else 0.0,
    }


def _rr(rank: int | None, cutoff: int = 25) -> float:
    return 1.0 / rank if rank is not None and rank <= cutoff else 0.0


def _bootstrap_by_query(
    before: dict[str, list[int | None]],
    after: dict[str, list[int | None]],
    *,
    n_boot: int = 20_000,
    seed: int = 2026,
) -> dict:
    keys = sorted(set(before) | set(after))
    deltas = []
    for key in keys:
        left = np.mean([_rr(rank) for rank in before.get(key, [])])
        right = np.mean([_rr(rank) for rank in after.get(key, [])])
        deltas.append(float(right - left))
    values = np.asarray(deltas, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(
        axis=1
    )
    return {
        "delta": float(values.mean()),
        "lo": float(np.quantile(samples, 0.025)),
        "hi": float(np.quantile(samples, 0.975)),
        "p_better": float((samples > 0).mean()),
        "queries": len(keys),
    }


def merge_reports(
    base_path: Path,
    expanded_path: Path,
    *,
    fusion: str = "score",
    base_weight: float = 0.7,
    rank_constant: float = 2.0,
) -> tuple[dict, pd.DataFrame]:
    base = json.loads(base_path.read_text(encoding="utf-8"))
    expanded = json.loads(expanded_path.read_text(encoding="utf-8"))
    base_rows = {str(row["key"]): row for row in base.get("rows", [])}
    expanded_rows = {str(row["key"]): row for row in expanded.get("rows", [])}
    keys = sorted(set(base_rows) | set(expanded_rows))

    ranks_base: list[int | None] = []
    ranks_expanded: list[int | None] = []
    ranks_union: list[int | None] = []
    mixed_union: list[int | None] = []
    per_query: dict[str, list[int | None]] = defaultdict(list)
    per_query_expanded: dict[str, list[int | None]] = defaultdict(list)
    rows = []
    for key in keys:
        base_row = base_rows.get(key)
        expanded_row = expanded_rows.get(key)
        reference = expanded_row or base_row
        target = str(reference.get("metric_key", key))
        base_candidates = list((base_row or {}).get("generated_top25", []))
        expanded_candidates = list((expanded_row or {}).get("generated_top25", []))
        if fusion == "score":
            union_candidates = _merge_candidates(
                base_candidates,
                expanded_candidates,
            )
            mixed_candidates = _merge_candidates(
                list((base_row or {}).get("mixed_top25", [])),
                list((expanded_row or {}).get("mixed_top25", [])),
            )
        elif fusion == "rrf":
            union_candidates = _rrf_candidates(
                base_candidates,
                expanded_candidates,
                base_weight=base_weight,
                rank_constant=rank_constant,
            )
            mixed_candidates = _rrf_candidates(
                list((base_row or {}).get("mixed_top25", [])),
                list((expanded_row or {}).get("mixed_top25", [])),
                base_weight=base_weight,
                rank_constant=rank_constant,
            )
        else:
            raise ValueError("fusion must be 'score' or 'rrf'")
        base_rank = _rank(base_candidates, target)
        expanded_rank = _rank(expanded_candidates, target)
        union_rank = _rank(union_candidates, target)
        mixed_rank = _rank(mixed_candidates, target)
        ranks_base.append(base_rank)
        ranks_expanded.append(expanded_rank)
        ranks_union.append(union_rank)
        mixed_union.append(mixed_rank)
        per_query[key].append(union_rank)
        per_query_expanded[key].append(base_rank)
        rows.append(
            {
                "key": key,
                "target": target,
                "rank_base": base_rank,
                "rank_expanded": expanded_rank,
                "rank_union": union_rank,
                "rank_mixed_union": mixed_rank,
                "n_base": len(base_candidates),
                "n_expanded": len(expanded_candidates),
                "n_union": len(union_candidates),
            }
        )
    report = {
        "base": _metrics(ranks_base),
        "expanded": _metrics(ranks_expanded),
        "union": _metrics(ranks_union),
        "mixed_union": _metrics(mixed_union),
        "paired_union_vs_base": _bootstrap_by_query(
            per_query_expanded,
            per_query,
        ),
        "inputs": {
            "base": str(base_path),
            "expanded": str(expanded_path),
        },
        "fusion": {
            "kind": fusion,
            "base_weight": float(base_weight),
            "rank_constant": float(rank_constant),
        },
    }
    return report, pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--expanded", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fusion", choices=("score", "rrf"), default="score")
    parser.add_argument("--base-weight", type=float, default=0.7)
    parser.add_argument("--rank-constant", type=float, default=2.0)
    args = parser.parse_args()
    report, rows = merge_reports(
        args.base,
        args.expanded,
        fusion=args.fusion,
        base_weight=args.base_weight,
        rank_constant=args.rank_constant,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    rows.to_csv(args.out / "per_query.csv", index=False)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
