"""Evaluate conservative Class-3 tail injection on candidate-report artifacts."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from casmi.tail_injection import (
        inject_tail_candidates,
        standardized_key14,
    )
except ImportError:
    from src.casmi.tail_injection import (
        inject_tail_candidates,
        standardized_key14,
    )


def _rrf_candidates(
    base: Sequence[dict[str, Any]],
    expanded: Sequence[dict[str, Any]],
    *,
    base_weight: float,
    rank_constant: float,
) -> list[dict[str, Any]]:
    if not 0.0 <= base_weight <= 1.0:
        raise ValueError("base_weight must be between 0 and 1")
    if rank_constant < 0:
        raise ValueError("rank_constant must be non-negative")
    chosen: dict[str, dict[str, Any]] = {}
    scores: dict[str, float] = defaultdict(float)
    for weight, candidates in (
        (base_weight, base),
        (1.0 - base_weight, expanded),
    ):
        for rank, candidate in enumerate(candidates, start=1):
            if not isinstance(candidate, dict):
                continue
            key = str(candidate.get("key", ""))
            if not key:
                continue
            scores[key] += float(weight) / (rank_constant + rank)
            previous = chosen.get(key)
            if previous is None or float(candidate.get("score", -np.inf)) > float(
                previous.get("score", -np.inf)
            ):
                chosen[key] = dict(candidate)
    return sorted(
        chosen.values(),
        key=lambda candidate: (
            -scores[str(candidate["key"])],
            str(candidate["key"]),
        ),
    )


def _rank(candidates: Sequence[dict[str, Any]], target: str) -> int | None:
    for rank, candidate in enumerate(candidates, start=1):
        if str(candidate.get("key", "")) == str(target):
            return rank
    return None


def _rr(rank: int | None, cutoff: int = 25) -> float:
    return 1.0 / rank if rank is not None and rank <= cutoff else 0.0


def _metrics(ranks: Sequence[int | None], cutoff: int = 25) -> dict[str, float | int]:
    covered = sum(rank is not None and rank <= cutoff for rank in ranks)
    return {
        "queries": len(ranks),
        "covered": int(covered),
        "coverage": float(covered / len(ranks)) if ranks else 0.0,
        "top1": float(sum(rank == 1 for rank in ranks) / len(ranks))
        if ranks
        else 0.0,
        "mrr": float(
            sum(_rr(rank, cutoff) for rank in ranks) / len(ranks)
        )
        if ranks
        else 0.0,
    }


def _paired_bootstrap(
    before: Sequence[int | None],
    after: Sequence[int | None],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, float | int]:
    if len(before) != len(after):
        raise ValueError("paired rank lists must have equal length")
    deltas = np.asarray(
        [_rr(right) - _rr(left) for left, right in zip(before, after)],
        dtype=np.float64,
    )
    if not len(deltas):
        raise ValueError("no query rows to bootstrap")
    rng = np.random.default_rng(seed)
    samples = deltas[
        rng.integers(0, len(deltas), size=(n_boot, len(deltas)))
    ].mean(axis=1)
    return {
        "delta": float(deltas.mean()),
        "lo": float(np.quantile(samples, 0.025)),
        "hi": float(np.quantile(samples, 0.975)),
        "p_better": float((samples > 0).mean()),
        "queries": len(deltas),
    }


def _row_map(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(row["key"]): row
        for row in report.get("rows", [])
        if isinstance(row, dict) and "key" in row
    }


def _candidate_lists(row: dict[str, Any]) -> list[dict[str, Any]]:
    values = row.get("generated_top25", [])
    if not isinstance(values, list):
        return []
    return [value for value in values if isinstance(value, dict)]


def _target_key(row: dict[str, Any], query_key: str) -> str:
    value = row.get("metric_key")
    if isinstance(value, str) and len(value) == 14 and value.isalnum():
        return value
    result = standardized_key14(str(row.get("smiles", "")))
    return result or str(value or query_key)


def evaluate_tail_reports(
    base: dict[str, Any],
    expanded: dict[str, Any],
    donors: Sequence[dict[str, Any]],
    *,
    preserve_top: int = 19,
    tail_size: int = 6,
    ppm: float = 10.0,
    donor_weight: float = 0.8,
    base_weight: float = 0.5,
    rank_constant: float = 2.0,
    n_boot: int = 20_000,
    seed: int = 2026,
) -> dict[str, Any]:
    base_rows = _row_map(base)
    expanded_rows = _row_map(expanded)
    donor_rows = [_row_map(report) for report in donors]
    query_keys = sorted(
        set(base_rows) | set(expanded_rows) | {
            key for rows in donor_rows for key in rows
        }
    )

    baseline_ranks: list[int | None] = []
    treatment_ranks: list[int | None] = []
    rows: list[dict[str, Any]] = []
    audit = defaultdict(int)
    for query_key in query_keys:
        base_row = base_rows.get(query_key, {})
        expanded_row = expanded_rows.get(query_key, {})
        reference = expanded_row or base_row
        if not reference:
            reference = next(
                (rows[query_key] for rows in donor_rows if query_key in rows),
                {},
            )
        target = _target_key(reference, query_key)
        target_mass = reference.get("neutral_mass")
        if target_mass is None:
            target_mass = None
        else:
            target_mass = float(target_mass)
        merged = _rrf_candidates(
            _candidate_lists(base_row),
            _candidate_lists(expanded_row),
            base_weight=base_weight,
            rank_constant=rank_constant,
        )
        donor_lists = [
            _candidate_lists(rows[query_key])
            for rows in donor_rows
            if query_key in rows
        ]
        baseline, _ = inject_tail_candidates(
            merged,
            [],
            target_mass,
            preserve_top=0,
            tail_size=25,
            ppm=ppm,
        )
        treatment, injection_audit = inject_tail_candidates(
            baseline,
            donor_lists,
            target_mass,
            preserve_top=preserve_top,
            tail_size=tail_size,
            ppm=ppm,
            donor_weight=donor_weight,
            rank_constant=rank_constant,
        )
        baseline_rank = _rank(baseline, target)
        treatment_rank = _rank(treatment, target)
        baseline_ranks.append(baseline_rank)
        treatment_ranks.append(treatment_rank)
        for key, value in injection_audit.items():
            audit[key] += int(value)
        prefix_before = [
            (item.get("key"), item.get("smiles"))
            for item in baseline[:preserve_top]
        ]
        prefix_after = [
            (item.get("key"), item.get("smiles"))
            for item in treatment[:len(prefix_before)]
        ]
        rows.append(
            {
                "key": query_key,
                "target": target,
                "rank_baseline": baseline_rank,
                "rank_treatment": treatment_rank,
                "n_baseline": len(baseline),
                "n_treatment": len(treatment),
                "prefix_unchanged": prefix_before == prefix_after,
            }
        )

    audit["queries"] = len(query_keys)
    audit["prefix_changed"] = sum(
        not bool(row["prefix_unchanged"]) for row in rows
    )
    audit["new_hits"] = sum(
        row["rank_treatment"] is not None
        and row["rank_treatment"] <= 25
        and (
            row["rank_baseline"] is None
            or row["rank_baseline"] > 25
        )
        for row in rows
    )
    audit["lost_hits"] = sum(
        (
            row["rank_baseline"] is not None
            and row["rank_baseline"] <= 25
        )
        and (
            row["rank_treatment"] is None
            or row["rank_treatment"] > 25
        )
        for row in rows
    )
    return {
        "config": {
            "preserve_top": preserve_top,
            "tail_size": tail_size,
            "ppm": ppm,
            "donor_weight": donor_weight,
            "base_weight": base_weight,
            "rank_constant": rank_constant,
            "n_boot": n_boot,
            "seed": seed,
        },
        "baseline": _metrics(baseline_ranks),
        "treatment": _metrics(treatment_ranks),
        "paired": _paired_bootstrap(
            baseline_ranks,
            treatment_ranks,
            n_boot=n_boot,
            seed=seed,
        ),
        "audit": dict(audit),
        "rows": rows,
    }


def _load_report(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--expanded", required=True, type=Path)
    parser.add_argument("--donor", action="append", default=[], type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--name", default="tail-injection")
    parser.add_argument("--preserve-top", type=int, default=19)
    parser.add_argument("--tail-size", type=int, default=6)
    parser.add_argument("--ppm", type=float, default=10.0)
    parser.add_argument("--donor-weight", type=float, default=0.8)
    parser.add_argument("--base-weight", type=float, default=0.5)
    parser.add_argument("--rank-constant", type=float, default=2.0)
    parser.add_argument("--n-boot", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = evaluate_tail_reports(
        _load_report(args.base),
        _load_report(args.expanded),
        [_load_report(path) for path in args.donor],
        preserve_top=args.preserve_top,
        tail_size=args.tail_size,
        ppm=args.ppm,
        donor_weight=args.donor_weight,
        base_weight=args.base_weight,
        rank_constant=args.rank_constant,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"name": args.name, **result}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
