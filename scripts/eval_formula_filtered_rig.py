"""Evaluate formula filtering on the frozen Class-3 proxy candidate rig."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_formula_library_coverage import canonical_formula


def paired_bootstrap(
    before_rr: np.ndarray,
    after_rr: np.ndarray,
    *,
    n_boot: int = 10_000,
    seed: int = 2026,
) -> dict:
    delta = np.asarray(after_rr) - np.asarray(before_rr)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(n_boot, len(delta)))
    samples = delta[indices].mean(axis=1)
    return {
        "delta": float(delta.mean()),
        "lo": float(np.quantile(samples, 0.025)),
        "hi": float(np.quantile(samples, 0.975)),
        "p_better": float((samples > 0).mean()),
        "n_better": int((delta > 0).sum()),
        "n_worse": int((delta < 0).sum()),
        "n_tied": int((delta == 0).sum()),
    }


def load_formula_queries(path: Path) -> dict[str, dict]:
    frame = pd.read_csv(path)
    required = {"source_key", "truth_formula", "formula_candidates"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    output = {}
    for row in frame.itertuples(index=False):
        key = str(row.source_key)
        formulas = [
            canonical_formula(value)
            for value in str(row.formula_candidates or "").split(";")
            if value
        ]
        output[key] = {
            "truth_formula": canonical_formula(row.truth_formula),
            "formula_candidates": list(dict.fromkeys(formulas)),
        }
    return output


def rank_rows(
    evidence: pd.DataFrame,
    query_meta: dict[str, dict],
    *,
    top_k: int | None,
    oracle_formula: bool = False,
    mode: str = "stable_partition",
) -> pd.DataFrame:
    required = {"molecule_id", "candidate_key", "final_rank", "formula"}
    missing = sorted(required - set(evidence.columns))
    if missing:
        raise ValueError(f"evidence is missing columns: {missing}")

    rows = []
    for molecule_id, group in evidence.groupby("molecule_id", sort=True):
        index = int(str(molecule_id).removeprefix("c3p"))
        if index >= len(query_meta):
            raise ValueError(f"no query metadata for {molecule_id!r}")
        ordered = group.sort_values("final_rank", kind="stable")
        source_key, meta = query_meta[index]
        allowed = (
            {meta["truth_formula"]}
            if oracle_formula
            else set(meta["formula_candidates"][:top_k])
        )
        matches_formula = (
            ordered["formula"].astype(str).map(canonical_formula).isin(allowed)
        )
        if mode == "hard_filter":
            filtered = ordered.loc[matches_formula]
        elif mode == "stable_partition":
            filtered = pd.concat(
                [ordered.loc[matches_formula], ordered.loc[~matches_formula]]
            )
        else:
            raise ValueError(f"unknown formula rule mode: {mode!r}")
        matches = np.flatnonzero(
            filtered["candidate_key"].astype(str).to_numpy() == source_key
        )
        rank = int(matches[0] + 1) if len(matches) else None
        rows.append(
            {
                "molecule_id": molecule_id,
                "source_key": source_key,
                "truth_formula": meta["truth_formula"],
                "n_candidates_before": len(ordered),
                "n_candidates_after": len(filtered),
                "truth_rank": rank,
                "recall25": int(rank is not None and rank <= 25),
                "top1": int(rank == 1),
                "rr": float(1.0 / rank) if rank is not None and rank <= 25 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def summarize(
    frame: pd.DataFrame,
    baseline: pd.DataFrame,
    *,
    label: str,
    top_k: int | None,
) -> dict:
    if not frame["source_key"].equals(baseline["source_key"]):
        raise ValueError("filtered and baseline query orders differ")
    return {
        "mode": label,
        "top_k": top_k,
        "queries": len(frame),
        "recall25": float(frame["recall25"].mean()),
        "top1": float(frame["top1"].mean()),
        "mrr@25": float(frame["rr"].mean()),
        "median_candidates_before": float(frame["n_candidates_before"].median()),
        "median_candidates_after": float(frame["n_candidates_after"].median()),
        "paired_mrr_delta_vs_baseline": paired_bootstrap(
            baseline["rr"].to_numpy(),
            frame["rr"].to_numpy(),
        ),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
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
        "--mode",
        choices=("stable_partition", "hard_filter"),
        default="stable_partition",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    evidence = pd.read_parquet(args.evidence)
    query_frame = pd.read_parquet(args.queries)
    key_column = "key14" if "key14" in query_frame.columns else "key"
    query_keys = query_frame[key_column].astype(str).tolist()
    formulas = load_formula_queries(args.per_query)
    query_meta = [
        (key, formulas[key])
        for key in query_keys
    ]
    if len(query_meta) != evidence["molecule_id"].nunique():
        raise ValueError("query and evidence counts differ")

    args.out.mkdir(parents=True, exist_ok=True)
    # Build the baseline directly from the frozen final ranks.
    baseline_rows = []
    for index, (source_key, meta) in enumerate(query_meta):
        group = evidence[evidence["molecule_id"] == f"c3p{index:03d}"]
        matches = group.loc[group["candidate_key"].astype(str) == source_key]
        rank_value = (
            int(matches["final_rank"].min()) if not matches.empty else None
        )
        rank = (
            rank_value
            if rank_value is not None and rank_value <= 25
            else None
        )
        baseline_rows.append(
            {
                "molecule_id": f"c3p{index:03d}",
                "source_key": source_key,
                "truth_formula": meta["truth_formula"],
                "n_candidates_before": len(group),
                "n_candidates_after": len(group),
                "truth_rank": rank,
                "recall25": int(rank is not None),
                "top1": int(rank == 1),
                "rr": float(1.0 / rank) if rank is not None else 0.0,
            }
        )
    baseline = pd.DataFrame(baseline_rows)
    baseline_summary = summarize(
        baseline,
        baseline,
        label="unfiltered",
        top_k=None,
    )
    baseline.to_csv(args.out / "per_query_baseline.csv", index=False)

    summaries = {"baseline": baseline_summary}
    oracle = rank_rows(
        evidence,
        query_meta,
        top_k=None,
        oracle_formula=True,
        mode=args.mode,
    )
    summaries["oracle_formula"] = summarize(
        oracle,
        baseline,
        label="oracle_formula",
        top_k=None,
    )
    oracle.to_csv(args.out / "per_query_oracle_formula.csv", index=False)

    for top_k in sorted(set(args.top_k or [1, 3, 5, 10, 25])):
        filtered = rank_rows(
            evidence,
            query_meta,
            top_k=top_k,
            mode=args.mode,
        )
        summary = summarize(
            filtered,
            baseline,
            label="msbuddy_formula",
            top_k=top_k,
        )
        summaries[f"msbuddy_top{top_k}"] = summary
        filtered.to_csv(args.out / f"per_query_msbuddy_top{top_k}.csv", index=False)
        print(json.dumps({f"msbuddy_top{top_k}": summary}, indent=2), flush=True)

    result = {
        "evidence": str(args.evidence),
        "queries": str(args.queries),
        "per_query": str(args.per_query),
        "mode": args.mode,
        "summaries": summaries,
    }
    (args.out / "summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({"baseline": baseline_summary}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
