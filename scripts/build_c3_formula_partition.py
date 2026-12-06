"""Build per-molecule formula partitions from msBuddy spectrum annotations."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

try:
    from .eval_formula_library_coverage import canonical_formula
except ImportError:
    from eval_formula_library_coverage import canonical_formula


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def aggregate_formula_candidates(
    per_query: pd.DataFrame,
    *,
    top_k: int,
) -> pd.DataFrame:
    """Aggregate ranked formula lists across spectra for each molecule."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    required = {"source_key", "formula_candidates"}
    missing = sorted(required - set(per_query.columns))
    if missing:
        raise ValueError(f"per-query table is missing columns: {missing}")

    records = []
    for molecule_id, group in per_query.groupby("source_key", sort=False):
        scores: dict[str, float] = {}
        support_counts: dict[str, int] = {}
        best_ranks: dict[str, int] = {}
        for value in group["formula_candidates"].fillna(""):
            seen: set[str] = set()
            for rank, raw_formula in enumerate(str(value).split(";"), start=1):
                formula = canonical_formula(raw_formula)
                if not formula or formula in seen:
                    continue
                seen.add(formula)
                scores[formula] = scores.get(formula, 0.0) + 1.0 / rank
                support_counts[formula] = support_counts.get(formula, 0) + 1
                best_ranks[formula] = min(
                    best_ranks.get(formula, rank),
                    rank,
                )
        ordered = sorted(
            scores,
            key=lambda formula: (
                -scores[formula],
                -support_counts[formula],
                best_ranks[formula],
                formula,
            ),
        )[:top_k]
        for rank, formula in enumerate(ordered, start=1):
            records.append(
                {
                    "molecule_id": str(molecule_id),
                    "formula_rank": rank,
                    "formula": formula,
                    "support_count": int(support_counts[formula]),
                    "score": float(scores[formula]),
                    "best_rank": int(best_ranks[formula]),
                }
            )

    frame = pd.DataFrame.from_records(records)
    if frame.empty:
        raise ValueError("no formulas were aggregated")
    if frame.duplicated(["molecule_id", "formula"]).any():
        raise AssertionError("duplicate formula in per-molecule partition")
    return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-query", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    per_query = pd.read_csv(args.per_query)
    frame = aggregate_formula_candidates(per_query, top_k=args.top_k)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "formula_partition.parquet"
    frame.to_parquet(path, index=False)
    manifest = {
        "source": str(args.per_query),
        "top_k": int(args.top_k),
        "molecules": int(frame["molecule_id"].nunique()),
        "rows": int(len(frame)),
        "checks": {
            "unique_molecule_formula": not frame.duplicated(
                ["molecule_id", "formula"]
            ).any(),
            "ranks_within_top_k": bool(
                (frame["formula_rank"] >= 1).all()
                and (frame["formula_rank"] <= args.top_k).all()
            ),
        },
        "files": {
            "source": {
                "path": str(args.per_query),
                "sha256": _sha256(args.per_query),
            },
            "partition": {
                "path": str(path),
                "sha256": _sha256(path),
            },
        },
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
