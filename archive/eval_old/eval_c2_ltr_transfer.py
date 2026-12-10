"""Transfer-test the Class-2 learned ranker from MassBank to timsTOF holdout.

Train on the fixed 248-query MassBank Class-2 domain, then apply the same
deployable feature builder to the 400-molecule end-to-end holdout (200 FULL
Class-2 and 200 PART Class-1 queries). No holdout label is used as a feature.

The no-GLACIER variant is deliberate: the holdout run does not export GLACIER
scores, so the transfer test must use only features the real pipeline can
produce there.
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

from scripts.eval_c2_candidate_union import (  # noqa: E402
    canonical_sources,
    load_domain,
    load_sources,
)
from scripts.train_c2_ltr_ranker import (  # noqa: E402
    SOURCE_NAMES,
    assign_folds,
    bootstrap_vectors,
    build_table,
    evaluate_variant,
    rank_by_scores,
    rr_vector,
    tail_safe,
    train_final,
    train_fold,
)
from src.casmi.chem import neutral_mass  # noqa: E402


GLACIER_COLUMNS = {
    "glacier_score",
    "glacier_z",
    "glacier_rank",
    "has_glacier",
    "query_glacier_count",
    "query_glacier_available",
}


def _dedup(values):
    seen = set()
    output = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def load_holdout_sources(
    *,
    submission_path: Path,
    inputs_path: Path,
    pc_path: Path,
    eng_path: Path,
) -> dict[str, dict[str, list[str]]]:
    submission = pd.read_csv(
        submission_path, dtype=str, keep_default_na=False
    )
    base = {
        str(row.molecule_id): _dedup(
            str(row.smiles).split(";")
        )
        for row in submission.itertuples(index=False)
    }
    pubchem = json.loads(pc_path.read_text(encoding="utf-8"))
    engine = json.loads(eng_path.read_text(encoding="utf-8"))
    inputs = json.loads(inputs_path.read_text(encoding="utf-8"))
    return {
        "base": base,
        "pc": {
            str(query): _dedup((payload or {}).get("pc", []))
            for query, payload in pubchem.items()
        },
        "eng": {
            str(query): _dedup((payload or {}).get("smiles", []))
            for query, payload in engine.items()
        },
        "pref": {
            str(query): _dedup(values or [])
            for query, values in inputs.get("prefusion", {}).items()
        },
        "tail": {
            str(query): _dedup(values or [])
            for query, values in inputs.get("base_tail", {}).items()
        },
        "overflow": {
            str(query): _dedup(values or [])
            for query, values in inputs.get("fusion_overflow", {}).items()
        },
    }


def load_holdout_truth(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    frame = pd.read_csv(path, dtype=str)
    truth = {
        str(row.molecule_id): str(row.inchikey14)
        for row in frame.itertuples(index=False)
    }
    groups = {
        str(row.molecule_id): str(row.group)
        for row in frame.itertuples(index=False)
    }
    return truth, groups


def load_holdout_meta(
    truth: dict[str, str],
    groups: dict[str, str],
    query_keys_path: Path,
) -> dict[str, dict]:
    queries = pd.read_csv(query_keys_path, dtype=str)
    queries[["identity", "precursor_mz", "adduct", "_rt", "_energy"]] = (
        queries["key"].str.split("|", expand=True)
    )
    queries["precursor_mz"] = pd.to_numeric(
        queries["precursor_mz"], errors="coerce"
    )
    queries["neutral_mass"] = [
        neutral_mass(float(mz), str(adduct))
        if np.isfinite(mz)
        else None
        for mz, adduct in zip(
            queries["precursor_mz"], queries["adduct"], strict=True
        )
    ]
    medians = (
        queries.dropna(subset=["neutral_mass"])
        .groupby("molecule_id")["neutral_mass"]
        .median()
    )
    meta = {}
    for query in truth:
        value = medians.get(query)
        if value is None or not np.isfinite(value):
            raise ValueError(f"missing neutral mass for {query}")
        meta[query] = {
            "neutral_mass": float(value),
            "source": groups.get(query, "unknown"),
        }
    return meta


def base_order_from_sources(
    sources: dict[str, dict[str, list[tuple[str, str]]]],
    queries: list[str],
) -> dict[str, list[str]]:
    return {
        query: [
            identity
            for identity, _smiles in sources["base"].get(query, [])
            if identity
        ]
        for query in queries
    }


def restrict_to_base(
    base_order: dict[str, list[str]],
    full_order: dict[str, list[str]],
) -> dict[str, list[str]]:
    output = {}
    for query, allowed in base_order.items():
        allowed_set = set(allowed)
        output[query] = [
            identity
            for identity in full_order.get(query, [])
            if identity in allowed_set
        ]
        for identity in allowed:
            if identity not in output[query]:
                output[query].append(identity)
    return output


def metrics_by_group(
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/c2_ltr_transfer")
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--holdout-submission",
        type=Path,
        default=Path("artifacts/holdout_runs/apexfull-ds-pub/submission.csv"),
    )
    parser.add_argument(
        "--holdout-inputs",
        type=Path,
        default=Path(
            "artifacts/holdout_runs/apexfull-ds-pub/e004_candidate_inputs.json"
        ),
    )
    parser.add_argument(
        "--holdout-pc",
        type=Path,
        default=Path("artifacts/holdout_runs/apexfull-ds-pub/pc_lists.json"),
    )
    parser.add_argument(
        "--holdout-eng",
        type=Path,
        default=Path("artifacts/holdout_runs/apexfull-ds-pub/eng_lists.json"),
    )
    parser.add_argument(
        "--holdout-truth",
        type=Path,
        default=Path("holdout/truth.csv"),
    )
    parser.add_argument(
        "--holdout-query-keys",
        type=Path,
        default=Path("holdout/query_keys.csv"),
    )
    args = parser.parse_args()
    root = args.root.resolve()

    _train_frame, train_meta, train_truth = load_domain(root)
    train_sources = canonical_sources(load_sources(root))
    train_table = build_table(train_sources, {}, train_truth, train_meta)
    train_queries = list(train_truth)
    feature_columns = [
        column
        for column in train_table.columns
        if column not in {"query", "identity", "smiles", "label"}
        and column not in GLACIER_COLUMNS
    ]
    print(
        f"train rows={len(train_table)} queries={len(train_queries)} "
        f"features={len(feature_columns)}",
        flush=True,
    )

    oof_rows = []
    best_iterations = []
    for repeat in range(args.repeats):
        fold_of = assign_folds(
            train_queries,
            train_meta,
            seed=args.seed + repeat,
            n_folds=args.folds,
        )
        for fold in range(args.folds):
            train_queries_fold = [
                query for query in train_queries if fold_of[query] != fold
            ]
            valid_queries = [
                query for query in train_queries if fold_of[query] == fold
            ]
            booster, best_iteration = train_fold(
                train_table,
                feature_columns,
                train_queries_fold,
                valid_queries,
                seed=args.seed + repeat * 100 + fold,
                num_threads=args.threads,
            )
            mask = train_table["query"].isin(set(valid_queries)).to_numpy()
            valid_frame = train_table.loc[mask]
            scores = booster.predict(
                valid_frame[feature_columns].to_numpy(dtype=np.float64),
                num_iteration=best_iteration,
            )
            for (index, row), score in zip(
                valid_frame[["query", "identity"]].iterrows(),
                scores,
                strict=True,
            ):
                oof_rows.append(
                    {
                        "repeat": repeat,
                        "fold": fold,
                        "query": row["query"],
                        "identity": row["identity"],
                        "score": float(score),
                    }
                )
            best_iterations.append(best_iteration)
            print(
                f"train repeat={repeat} fold={fold} "
                f"best_iter={best_iteration}",
                flush=True,
            )

    oof = pd.DataFrame(oof_rows)
    oof_scores = (
        oof.groupby(["query", "identity"], sort=False)["score"]
        .mean()
        .reset_index()
    )
    train_ranked = train_table[
        ["query", "identity", "smiles", "rank_base", "is_base_leader"]
    ].merge(oof_scores, on=["query", "identity"], how="left")
    train_ranked["score"] = train_ranked["score"].fillna(
        train_ranked["score"].min() - 1.0
    )
    train_full = rank_by_scores(train_ranked, "score")
    train_tail = tail_safe(base_order_from_sources(train_sources, train_queries), train_full)
    train_report = {
        "base": evaluate_variant(
            base_order_from_sources(train_sources, train_queries), train_truth
        ),
        "ltr_full": evaluate_variant(train_full, train_truth),
        "ltr_tail_safe": evaluate_variant(train_tail, train_truth),
    }
    train_base_rr = rr_vector(
        base_order_from_sources(train_sources, train_queries), train_truth
    )
    train_paired = {}
    for name, order in (
        ("ltr_full", train_full),
        ("ltr_tail_safe", train_tail),
    ):
        train_paired[name] = bootstrap_vectors(
            train_base_rr,
            rr_vector(order, train_truth),
            seed=args.seed,
        )

    holdout_sources = canonical_sources(
        load_holdout_sources(
            submission_path=args.holdout_submission,
            inputs_path=args.holdout_inputs,
            pc_path=args.holdout_pc,
            eng_path=args.holdout_eng,
        )
    )
    holdout_truth, groups = load_holdout_truth(args.holdout_truth)
    holdout_meta = load_holdout_meta(
        holdout_truth, groups, args.holdout_query_keys
    )
    holdout_table = build_table(
        holdout_sources, {}, holdout_truth, holdout_meta
    )
    holdout_queries = list(holdout_truth)
    holdout_base = base_order_from_sources(holdout_sources, holdout_queries)

    final_iteration = max(int(np.median(best_iterations)), 40)
    final_booster = train_final(
        train_table,
        feature_columns,
        train_queries,
        seed=args.seed,
        num_threads=args.threads,
        num_rounds=final_iteration,
    )
    holdout_scores = final_booster.predict(
        holdout_table[feature_columns].to_numpy(dtype=np.float64)
    )
    holdout_scored = holdout_table[
        ["query", "identity", "smiles", "rank_base", "is_base_leader"]
    ].copy()
    holdout_scored["score"] = holdout_scores
    holdout_full = rank_by_scores(holdout_scored, "score")
    holdout_full_base_only = restrict_to_base(holdout_base, holdout_full)
    holdout_tail = tail_safe(holdout_base, holdout_full)
    holdout_tail_base_only = tail_safe(
        holdout_base, holdout_full_base_only
    )
    for query in holdout_queries:
        holdout_full.setdefault(query, [])
        holdout_full_base_only.setdefault(query, [])
        holdout_tail.setdefault(query, [])
        holdout_tail_base_only.setdefault(query, [])

    variants = {
        "base": holdout_base,
        "ltr_full": holdout_full,
        "ltr_full_base_only": holdout_full_base_only,
        "ltr_tail_safe": holdout_tail,
        "ltr_tail_safe_base_only": holdout_tail_base_only,
    }
    holdout_report = {
        name: metrics_by_group(order, holdout_truth, groups)
        for name, order in variants.items()
    }
    base_rr = rr_vector(holdout_base, holdout_truth)
    holdout_paired = {}
    for name, order in variants.items():
        if name == "base":
            continue
        holdout_paired[name] = bootstrap_vectors(
            base_rr,
            rr_vector(order, holdout_truth),
            seed=args.seed,
        )

    report = {
        "train_domain": {
            "queries": len(train_queries),
            "candidate_rows": int(len(train_table)),
            "features": len(feature_columns),
            "repeats": args.repeats,
            "folds": args.folds,
            "median_best_iteration": final_iteration,
            "metrics": train_report,
            "paired_vs_base": train_paired,
        },
        "holdout_domain": {
            "queries": len(holdout_queries),
            "candidate_rows": int(len(holdout_table)),
            "metrics": holdout_report,
            "paired_vs_base": holdout_paired,
        },
    }

    args.out.mkdir(parents=True, exist_ok=True)
    train_table.to_parquet(args.out / "train_candidate_rows.parquet", index=False)
    holdout_table.to_parquet(
        args.out / "holdout_candidate_rows.parquet", index=False
    )
    holdout_smiles = {
        str(query): {
            identity: smiles
            for identity, smiles in (
                item
                for name in SOURCE_NAMES
                for item in holdout_sources[name].get(query, [])
            )
        }
        for query in holdout_queries
    }
    pd.DataFrame(
        [
            {
                "query": query,
                "rank": rank,
                "identity": identity,
                "smiles": holdout_smiles.get(query, {}).get(identity),
                "strategy": "ltr_tail_safe",
            }
            for query in holdout_queries
            for rank, identity in enumerate(holdout_tail[query][:25], start=1)
        ]
    ).to_csv(args.out / "holdout_ltr_tail_safe.csv", index=False)
    per_query = []
    for query in holdout_queries:
        def rank_of(order):
            try:
                return order[query].index(holdout_truth[query]) + 1
            except ValueError:
                return None

        per_query.append(
            {
                "query": query,
                "group": groups.get(query),
                "truth": holdout_truth[query],
                "rank_base": rank_of(holdout_base),
                "rank_ltr_full": rank_of(holdout_full),
                "rank_ltr_tail_safe": rank_of(holdout_tail),
            }
        )
    pd.DataFrame(per_query).to_csv(
        args.out / "holdout_per_query.csv", index=False
    )
    pd.DataFrame(
        {
            "feature": feature_columns,
            "gain": final_booster.feature_importance(importance_type="gain"),
            "split": final_booster.feature_importance(importance_type="split"),
        }
    ).sort_values("gain", ascending=False).to_csv(
        args.out / "feature_importance.csv", index=False
    )
    final_booster.save_model(str(args.out / "lightgbm_ranker.txt"))
    (args.out / "feature_columns.json").write_text(
        json.dumps(feature_columns, indent=2) + "\n", encoding="utf-8"
    )
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
