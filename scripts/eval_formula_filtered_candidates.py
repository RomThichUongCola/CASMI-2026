"""Apply msbuddy formula candidates to existing generated-candidate artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_formula_library_coverage import (
    canonical_formula,
    smiles_formula,
)


def candidate_rank(candidates: list[dict], truth_key: str) -> int | None:
    for rank, candidate in enumerate(candidates, start=1):
        if str(candidate.get("key", "")) == str(truth_key):
            return rank
    return None


def filter_by_formulas(
    candidates: list[dict],
    formulas: set[str],
) -> list[dict]:
    return [
        candidate
        for candidate in candidates
        if smiles_formula(str(candidate.get("smiles", ""))) in formulas
    ]


def partition_by_formulas(
    candidates: list[dict],
    formulas: set[str],
) -> list[dict]:
    matched = filter_by_formulas(candidates, formulas)
    matched_ids = {id(candidate) for candidate in matched}
    unmatched = [
        candidate for candidate in candidates if id(candidate) not in matched_ids
    ]
    return matched + unmatched


def score_candidate_rows(
    rows: list[dict],
    *,
    candidate_field: str,
    formula_by_key: dict[str, set[str]] | None,
    oracle_formula: bool = False,
    mode: str = "stable_partition",
) -> tuple[dict, pd.DataFrame]:
    output = []
    for row in rows:
        source_key = str(row["key"])
        truth_key = str(row.get("metric_key") or row["key"])
        truth_formula = canonical_formula(row["truth_formula"])
        allowed = (
            {truth_formula}
            if oracle_formula
            else (formula_by_key or {}).get(source_key, set())
        )
        candidates = list(row.get(candidate_field) or [])
        if not oracle_formula and formula_by_key is None:
            filtered = candidates
        elif mode == "stable_partition":
            filtered = partition_by_formulas(candidates, allowed) if allowed else candidates
        elif mode == "hard_filter":
            filtered = filter_by_formulas(candidates, allowed) if allowed else []
        else:
            raise ValueError(f"unknown formula rule mode: {mode!r}")
        rank = candidate_rank(filtered, truth_key)
        output.append(
            {
                "query_key": truth_key,
                "source_key": source_key,
                "truth_formula": truth_formula,
                "allowed_formulas": len(allowed),
                "n_candidates_before": len(candidates),
                "n_candidates_after": len(filtered),
                "truth_rank": rank,
                "top1": int(rank == 1),
                "recall25": int(rank is not None and rank <= 25),
                "rr": float(1.0 / rank) if rank is not None and rank <= 25 else 0.0,
            }
        )
    frame = pd.DataFrame(output)
    summary = {
        "queries": len(frame),
        "recall25": float(frame["recall25"].mean()),
        "top1": float(frame["top1"].mean()),
        "mrr@25": float(frame["rr"].mean()),
        "median_candidates_before": float(frame["n_candidates_before"].median()),
        "median_candidates_after": float(frame["n_candidates_after"].median()),
        "no_candidate_rate": float((frame["n_candidates_after"] == 0).mean()),
    }
    return summary, frame


def load_formula_sets(path: Path, top_k: int) -> tuple[dict[str, set[str]], dict[str, str]]:
    frame = pd.read_csv(path)
    required = {"source_key", "truth_formula", "formula_candidates"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    formula_by_key = {}
    truth_by_key = {}
    for row in frame.itertuples(index=False):
        key = str(row.source_key)
        values = [
            canonical_formula(value)
            for value in str(row.formula_candidates or "").split(";")
            if value
        ]
        formula_by_key[key] = set(list(dict.fromkeys(values))[:top_k])
        truth_by_key[key] = canonical_formula(row.truth_formula)
    return formula_by_key, truth_by_key


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--per-query", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--top-k",
        action="append",
        type=int,
        default=None,
        help="formula depth; repeat for several depths (default: 1,3,5,10,25)",
    )
    parser.add_argument(
        "--candidate-field",
        default="generated_top25",
        help="candidate list in the artifact (generated_top25 or mixed_top25)",
    )
    parser.add_argument(
        "--mode",
        choices=("stable_partition", "hard_filter"),
        default="stable_partition",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    payload = json.loads(args.artifact.read_text(encoding="utf-8"))
    rows = list(payload.get("rows") or [])
    if not rows:
        raise ValueError(f"{args.artifact} contains no candidate rows")
    _, truth_by_key = load_formula_sets(args.per_query, 1)
    for row in rows:
        row["truth_formula"] = truth_by_key[str(row["key"])]

    top_values = sorted(set(args.top_k or [1, 3, 5, 10, 25]))
    summaries = {}
    args.out.mkdir(parents=True, exist_ok=True)

    baseline, baseline_rows = score_candidate_rows(
        rows,
        candidate_field=args.candidate_field,
        formula_by_key=None,
        mode=args.mode,
    )
    baseline["mode"] = "unfiltered"
    summaries["baseline"] = baseline
    baseline_rows.to_csv(args.out / "per_query_baseline.csv", index=False)

    oracle, oracle_rows = score_candidate_rows(
        rows,
        candidate_field=args.candidate_field,
        formula_by_key=None,
        oracle_formula=True,
        mode=args.mode,
    )
    oracle["mode"] = "oracle_formula"
    summaries["oracle_formula"] = oracle
    oracle_rows.to_csv(args.out / "per_query_oracle_formula.csv", index=False)

    for top_k in top_values:
        formula_by_key, _ = load_formula_sets(args.per_query, top_k)
        summary, per_query = score_candidate_rows(
            rows,
            candidate_field=args.candidate_field,
            formula_by_key=formula_by_key,
            mode=args.mode,
        )
        summary["mode"] = "msbuddy_formula"
        summary["top_k"] = top_k
        summaries[f"msbuddy_top{top_k}"] = summary
        per_query.to_csv(args.out / f"per_query_msbuddy_top{top_k}.csv", index=False)
        print(json.dumps({f"msbuddy_top{top_k}": summary}, indent=2), flush=True)

    result = {
        "artifact": str(args.artifact),
        "per_query": str(args.per_query),
        "candidate_field": args.candidate_field,
        "mode": args.mode,
        "summaries": summaries,
    }
    (args.out / "summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({"baseline": baseline, "oracle": oracle}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
