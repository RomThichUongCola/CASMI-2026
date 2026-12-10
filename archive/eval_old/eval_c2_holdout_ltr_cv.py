"""Diagnostic cross-validation of candidate-ranker features on timsTOF holdout.

This is a feature-signal experiment, not a deployable model-selection run. The
holdout labels are used only inside molecule-grouped folds; no final model from
this script should be shipped.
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

from scripts.train_c2_ltr_ranker import (  # noqa: E402
    assign_folds,
    bootstrap_vectors,
    evaluate_variant,
    rank_by_scores,
    rr_vector,
    tail_safe,
    train_fold,
)


GLACIER_COLUMNS = {
    "glacier_score",
    "glacier_z",
    "glacier_rank",
    "has_glacier",
    "query_glacier_count",
    "query_glacier_available",
}
IDENTIFIER_COLUMNS = {"query", "identity", "smiles", "label"}

PHYSICAL_PREFIXES = (
    "mass_",
    "abs_ppm",
    "within_",
    "formula_",
    "heavy_",
    "ring_delta_",
    "tani_",
    "exact_mass",
    "leader_mass",
    "num_",
    "fraction_csp3",
    "formal_charge",
    "mol_weight",
)
LIST_PREFIXES = (
    "rank_",
    "has_",
    "inv_rank_",
    "query_",
)


def feature_sets(columns: list[str]) -> dict[str, list[str]]:
    base = [
        column
        for column in columns
        if column not in IDENTIFIER_COLUMNS | GLACIER_COLUMNS
    ]
    physical = [
        column
        for column in base
        if column.startswith(PHYSICAL_PREFIXES)
    ]
    lists = [
        column
        for column in base
        if column.startswith(LIST_PREFIXES)
        or column in {"n_sources", "rrf_score", "rrf_z", "is_base_leader"}
    ]
    compact = [
        column
        for column in base
        if column
        in {
            "rank_base",
            "has_base",
            "inv_rank_base",
            "is_base_leader",
            "abs_ppm",
            "mass_ppm",
            "formula_match_leader",
            "formula_in_base_top3",
            "tani_base1",
            "tani_base2",
            "tani_base_top5",
        }
    ]
    honest = [
        column
        for column in base
        if column
        in {
            "rank_base",
            "has_base",
            "inv_rank_base",
            "is_base_leader",
            "abs_ppm",
            "mass_ppm",
            "within_3ppm",
            "within_10ppm",
            "within_20ppm",
            "formula_match_leader",
            "formula_in_base_top3",
            "tani_base1",
            "tani_base2",
            "tani_base_top5",
            "rank_pc",
            "has_pc",
            "inv_rank_pc",
            "rank_eng",
            "has_eng",
            "inv_rank_eng",
            "query_base_count",
        }
    ]
    honest_no_eng = [
        column
        for column in honest
        if not column.endswith("_eng")
    ]
    return {
        "all": base,
        "physical": physical,
        "lists": lists,
        "compact": compact,
        "honest": honest,
        "honest_no_eng": honest_no_eng,
    }


def base_order_from_table(
    frame: pd.DataFrame,
    queries: list[str],
) -> dict[str, list[str]]:
    output = {}
    for query in queries:
        group = frame.loc[frame["query"] == query]
        group = group.sort_values("rank_base", kind="stable")
        output[query] = group.loc[
            group["rank_base"].notna(), "identity"
        ].tolist()
    return output


def groups_from_frame(frame: pd.DataFrame) -> dict[str, str]:
    # The holdout table does not carry group; recover it from the query prefix
    # by reading the truth file in main.
    return {}


def rank_metrics_by_group(
    order: dict[str, list[str]],
    truth: dict[str, str],
    groups: dict[str, str],
) -> dict:
    report = {}
    for name in ("ALL", "FULL", "PART"):
        selected = (
            list(truth)
            if name == "ALL"
            else [query for query in truth if groups.get(query) == name]
        )
        report[name] = evaluate_variant(
            {query: order.get(query, []) for query in selected},
            {query: truth[query] for query in selected},
        )
    return report


def run_cv(
    frame: pd.DataFrame,
    features: list[str],
    queries: list[str],
    meta: dict[str, dict],
    *,
    repeats: int,
    folds: int,
    threads: int,
    seed: int,
) -> tuple[dict[str, list[str]], dict[str, float], list[int]]:
    oof_rows = []
    best_iterations = []
    for repeat in range(repeats):
        fold_of = assign_folds(
            queries, meta, seed=seed + repeat, n_folds=folds
        )
        for fold in range(folds):
            train_queries = [
                query for query in queries if fold_of[query] != fold
            ]
            valid_queries = [
                query for query in queries if fold_of[query] == fold
            ]
            booster, best_iteration = train_fold(
                frame,
                features,
                train_queries,
                valid_queries,
                seed=seed + repeat * 100 + fold,
                num_threads=threads,
            )
            mask = frame["query"].isin(set(valid_queries)).to_numpy()
            valid_frame = frame.loc[mask]
            scores = booster.predict(
                valid_frame[features].to_numpy(dtype=np.float64),
                num_iteration=best_iteration,
            )
            for (index, row), score in zip(
                valid_frame[["query", "identity"]].iterrows(),
                scores,
                strict=True,
            ):
                oof_rows.append(
                    {
                        "query": row["query"],
                        "identity": row["identity"],
                        "score": float(score),
                    }
                )
            best_iterations.append(best_iteration)
    oof = pd.DataFrame(oof_rows)
    averaged = (
        oof.groupby(["query", "identity"], sort=False)["score"]
        .mean()
        .reset_index()
    )
    scored = frame[["query", "identity", "rank_base"]].merge(
        averaged, on=["query", "identity"], how="left"
    )
    scored["score"] = scored["score"].fillna(scored["score"].min() - 1.0)
    full = rank_by_scores(scored, "score")
    base = base_order_from_table(frame, queries)
    return full, base, best_iterations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--table",
        type=Path,
        default=Path(
            "artifacts/c2_ltr_transfer_smoke/holdout_candidate_rows.parquet"
        ),
    )
    parser.add_argument(
        "--truth", type=Path, default=Path("holdout/truth.csv")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/c2_holdout_ltr_cv")
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--only",
        default="",
        help="comma-separated feature-set names; empty runs all",
    )
    args = parser.parse_args()

    frame = pd.read_parquet(args.table)
    truth_frame = pd.read_csv(args.truth, dtype=str)
    truth = {
        str(row.molecule_id): str(row.inchikey14)
        for row in truth_frame.itertuples(index=False)
    }
    groups = {
        str(row.molecule_id): str(row.group)
        for row in truth_frame.itertuples(index=False)
    }
    queries = [query for query in truth if query in set(frame["query"])]
    meta = {
        query: {"source": groups.get(query, "unknown")}
        for query in queries
    }
    base = base_order_from_table(frame, queries)
    base_rr = rr_vector(base, truth)
    all_features = [
        column
        for column in frame.columns
        if column not in IDENTIFIER_COLUMNS | GLACIER_COLUMNS
    ]
    sets = feature_sets(all_features)
    if args.only:
        wanted = {name.strip() for name in args.only.split(",") if name.strip()}
        sets = {name: values for name, values in sets.items() if name in wanted}
    report = {
        "domain": {
            "queries": len(queries),
            "candidate_rows": int(len(frame)),
            "repeats": args.repeats,
            "folds": args.folds,
            "note": "diagnostic holdout CV; labels used only inside grouped folds",
        },
        "base": rank_metrics_by_group(base, truth, groups),
        "variants": {},
    }
    print(json.dumps(report["base"], indent=2), flush=True)
    for name, features in sets.items():
        if not features:
            continue
        full, _base, best_iterations = run_cv(
            frame,
            features,
            queries,
            meta,
            repeats=args.repeats,
            folds=args.folds,
            threads=args.threads,
            seed=args.seed,
        )
        tail = tail_safe(base, full)
        full_rr = rr_vector(full, truth)
        tail_rr = rr_vector(tail, truth)
        report["variants"][name] = {
            "features": len(features),
            "median_best_iteration": int(np.median(best_iterations)),
            "full": rank_metrics_by_group(full, truth, groups),
            "tail_safe": rank_metrics_by_group(tail, truth, groups),
            "paired_vs_base": {
                "full": bootstrap_vectors(base_rr, full_rr, seed=args.seed),
                "tail_safe": bootstrap_vectors(
                    base_rr, tail_rr, seed=args.seed
                ),
            },
        }
        print(
            f"{name}: full ALL={report['variants'][name]['full']['ALL']['mrr']:.4f} "
            f"tail ALL={report['variants'][name]['tail_safe']['ALL']['mrr']:.4f}",
            flush=True,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
