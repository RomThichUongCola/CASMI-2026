"""Evaluate the conservative precursor-mass rank-1 prior on frozen lists."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.casmi.mass_prior import MassPriorConfig, apply_from_ppm


def _rr(rank: int | None) -> float:
    return 1.0 / rank if rank is not None and rank <= 25 else 0.0


def _metrics(ranks: list[int | None]) -> dict:
    covered = sum(rank is not None and rank <= 25 for rank in ranks)
    return {
        "queries": len(ranks),
        "covered": int(covered),
        "coverage": float(covered / len(ranks)) if ranks else 0.0,
        "top1": float(sum(rank == 1 for rank in ranks) / len(ranks))
        if ranks
        else 0.0,
        "mrr@25": float(sum(_rr(rank) for rank in ranks) / len(ranks))
        if ranks
        else 0.0,
    }


def _bootstrap(
    before: list[float],
    after: list[float],
    *,
    n_boot: int = 4000,
    seed: int = 2026,
) -> dict:
    before_values = np.asarray(before, dtype=float)
    after_values = np.asarray(after, dtype=float)
    delta = after_values - before_values
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(n_boot, len(delta)))
    samples = delta[indices].mean(axis=1)
    return {
        "delta": float(delta.mean()),
        "lo": float(np.quantile(samples, 0.025)),
        "hi": float(np.quantile(samples, 0.975)),
        "p_better": float((samples > 0).mean()),
    }


def source_counts_from_columns(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
) -> pd.Series:
    """Count supporting source lists from explicit membership columns."""
    missing = [column for column in columns if column not in frame]
    if missing:
        raise ValueError(f"missing source columns: {missing}")
    if not columns:
        return pd.Series(0, index=frame.index, dtype=int)
    return (
        frame.loc[:, list(columns)]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .gt(0.0)
        .sum(axis=1)
        .astype(int)
    )


def evaluate_table(
    frame: pd.DataFrame,
    *,
    config: MassPriorConfig,
    parser=None,
    source_columns: tuple[str, ...] | None = ("rank_base", "rank_eng"),
) -> tuple[dict, pd.DataFrame]:
    rows = []
    candidate_arrays_unchanged = True
    truth_rank_losses = 0
    for query, group in frame.groupby("query", sort=False):
        ordered = group.sort_values("rank_base", kind="stable").reset_index(drop=True)
        candidates = ordered["identity"].astype(str).tolist()
        ppm_values = (
            ordered["mass_ppm"].astype(float).tolist()
            if "mass_ppm" in ordered
            else [None] * len(ordered)
        )
        labels = (
            ordered["label"].astype(int).tolist()
            if "label" in ordered
            else [0] * len(ordered)
        )
        if source_columns is not None:
            source_counts = source_counts_from_columns(
                ordered,
                source_columns,
            ).tolist()
        else:
            source_counts = (
                ordered["n_sources"].fillna(0).astype(int).tolist()
                if "n_sources" in ordered
                else None
            )
        truth_positions = [index + 1 for index, value in enumerate(labels) if value]
        truth_rank = truth_positions[0] if truth_positions else None
        output, audit = apply_from_ppm(
            candidates,
            ppm_values,
            float(ordered["library_max"].iloc[0])
            if "library_max" in ordered and ordered["library_max"].notna().any()
            else None,
            config,
            source_counts=source_counts,
        )
        if sorted(output) != sorted(candidates):
            candidate_arrays_unchanged = False
        new_truth_rank = None
        if truth_rank is not None:
            new_truth_rank = None
            for index, candidate in enumerate(output, start=1):
                if candidate == candidates[truth_rank - 1]:
                    new_truth_rank = index
                    break
            if new_truth_rank is None or new_truth_rank > truth_rank:
                truth_rank_losses += 1
        rows.append(
            {
                "query": query,
                "truth_rank_before": truth_rank,
                "truth_rank_after": new_truth_rank,
                "rr_before": _rr(truth_rank),
                "rr_after": _rr(new_truth_rank),
                **audit,
            }
        )
    per_query = pd.DataFrame(rows)
    report = {
        "config": {
            **config.__dict__,
            "source_columns": list(source_columns) if source_columns else None,
        },
        "baseline": _metrics(per_query["truth_rank_before"].tolist()),
        "variant": _metrics(per_query["truth_rank_after"].tolist()),
        "paired": _bootstrap(
            per_query["rr_before"].tolist(),
            per_query["rr_after"].tolist(),
        ),
        "leader_moves": int(per_query["leader_move"].sum()),
        "candidate_arrays_unchanged": candidate_arrays_unchanged,
        "truth_rank_losses": int(truth_rank_losses),
    }
    return report, per_query


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--table",
        type=Path,
        default=Path("artifacts/c2_ltr_ranker/candidate_rows.parquet"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/c2_mass_rank_prior"),
    )
    parser.add_argument("--center", type=float, default=-1.5)
    parser.add_argument("--free", type=float, default=3.0)
    parser.add_argument("--leader-off", type=float, default=5.0)
    parser.add_argument("--library-tau", type=float, default=0.9)
    parser.add_argument("--search-ranks", type=int, default=3)
    parser.add_argument("--min-sources", type=int, default=0)
    parser.add_argument(
        "--source-columns",
        default="rank_base,rank_eng",
        help="comma-separated membership columns, or 'none' to use n_sources",
    )
    args = parser.parse_args()
    frame = pd.read_parquet(args.table)
    if "query" not in frame or "rank_base" not in frame:
        raise ValueError("table must contain query and rank_base columns")
    config = MassPriorConfig(
        center_ppm=args.center,
        free_ppm=args.free,
        leader_off_ppm=args.leader_off,
        library_tau=args.library_tau,
        search_ranks=args.search_ranks,
        min_sources=args.min_sources,
    )
    source_columns = None
    if args.source_columns.strip().lower() != "none":
        source_columns = tuple(
            value.strip()
            for value in args.source_columns.split(",")
            if value.strip()
        )
    report, per_query = evaluate_table(
        frame,
        config=config,
        source_columns=source_columns,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    per_query.to_csv(args.out / "per_query.csv", index=False)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
