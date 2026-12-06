"""Train a Class-3 verifier/reranker on the public 250-NP panel benchmark.

The Heliosli decoder assets are not public, so this experiment replaces the
decoder sample-count/log-likelihood features with the panel's own generated
candidates and the fold-safe FPNet scores. It is a proxy experiment, not a
hidden-test claim.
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


def _zscore(values: pd.Series) -> pd.Series:
    std = values.std(ddof=0)
    if not np.isfinite(std) or std < 1e-9:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (values - values.mean()) / std


def _candidate_score_map(
    pubchem: pd.DataFrame,
    fpnet: pd.DataFrame,
) -> pd.DataFrame:
    pubchem = pubchem.copy()
    pubchem["key"] = pubchem["scorer_key"].where(
        pubchem["scorer_key"].astype(str).str.len() == 14,
        pubchem["connectivity"],
    )
    pubchem = pubchem[pubchem["key"].astype(str).str.len() == 14]
    merged = pubchem.merge(
        fpnet[
            [
                "molecule",
                "tier_row",
                "fold0_full",
                "fold0_partial",
            ]
        ],
        on=["molecule", "tier_row"],
        how="left",
    )
    grouped = (
        merged.groupby(["molecule", "key"], sort=False)
        .agg(
            fold0_full=("fold0_full", "max"),
            fold0_partial=("fold0_partial", "max"),
            fpnet_ab=("fpnet_score", "max"),
            log_substances=("log_substances", "max"),
            log_pubmed=("log_pubmed", "max"),
            log_patents=("log_patents", "max"),
            np_flags=("np_flags", "max"),
        )
        .reset_index()
    )
    return grouped


def build_table(
    panel_dir: Path,
    scenario: str,
    *,
    use_fpnet: bool = True,
) -> tuple[pd.DataFrame, dict[str, str]]:
    main = pd.read_parquet(panel_dir / "main_candidates.parquet")
    main = main[main["scenario"] == scenario].copy()
    main = main.sort_values(["molecule", "ranker_score"], ascending=[True, False])
    main = main.drop_duplicates(["molecule", "candidate_key"], keep="first")
    pubchem = pd.read_parquet(
        panel_dir / "pubchem_candidates.parquet",
        columns=[
            "molecule",
            "tier_row",
            "fpnet_score",
            "connectivity",
            "scorer_key",
            "log_substances",
            "log_pubmed",
            "log_patents",
            "np_flags",
        ],
    )
    if use_fpnet:
        fpnet = pd.read_parquet(
            panel_dir / "panel_fpnet_scores.parquet",
            columns=[
                "molecule",
                "tier_row",
                "fold0_full",
                "fold0_partial",
            ],
        )
    else:
        fpnet = pubchem[["molecule", "tier_row"]].copy()
        fpnet["fold0_full"] = np.nan
        fpnet["fold0_partial"] = np.nan
    side = _candidate_score_map(pubchem, fpnet)
    table = main.merge(
        side,
        left_on=["molecule", "candidate_key"],
        right_on=["molecule", "key"],
        how="left",
    )
    table["rank"] = table.groupby("molecule").cumcount() + 1
    table["score_z"] = table.groupby("molecule")["ranker_score"].transform(_zscore)
    table["score_gap"] = (
        table.groupby("molecule")["ranker_score"].transform("max")
        - table["ranker_score"]
    )
    table["log_popularity"] = np.log1p(
        table["popularity"].clip(lower=0)
    )
    table["in_pool"] = (table["pool_row"] >= 0).astype(float)
    table["is_generated"] = (table["pool_source"] == 0).astype(float)
    table["source_2"] = (table["pool_source"] == 2).astype(float)
    table["source_3"] = (table["pool_source"] == 3).astype(float)
    table["formula"] = table["formula"].fillna("unknown")
    table["formula_freq"] = table.groupby(["molecule", "formula"])[
        "candidate_key"
    ].transform("size")
    leader_formula = (
        table.loc[table["rank"] == 1]
        .set_index("molecule")["formula"]
        .to_dict()
    )
    table["formula_matches_leader"] = [
        float(formula == leader_formula.get(molecule))
        for molecule, formula in zip(
            table["molecule"], table["formula"], strict=True
        )
    ]
    table["formula_is_mode"] = (
        table.groupby("molecule")["formula_freq"].transform("max")
        == table["formula_freq"]
    ).astype(float)
    table["lib_high"] = (table["lib_max"] >= 0.9).astype(float)
    for column in (
        "log_substances",
        "log_pubmed",
        "log_patents",
        "np_flags",
    ):
        table[column] = table[column].fillna(0.0)
    # The panel's molecule id is the answer InChIKey14. Keep all 250 queries
    # in the denominator; a molecule without a truth candidate scores zero.
    truth = {
        str(molecule): str(molecule)
        for molecule in table["molecule"].drop_duplicates()
    }
    return table, truth


FEATURES = [
    "rank",
    "ranker_score",
    "score_z",
    "score_gap",
    "log_popularity",
    "popularity",
    "in_pool",
    "is_generated",
    "source_2",
    "source_3",
    "formula_freq",
    "formula_matches_leader",
    "formula_is_mode",
    "lib_max",
    "lib_high",
    "fold0_full",
    "fold0_partial",
    "fpnet_ab",
    "log_substances",
    "log_pubmed",
    "log_patents",
    "np_flags",
]


def rank_metrics(
    frame: pd.DataFrame,
    score_column: str,
    truth: dict[str, str],
    *,
    cutoff: int = 25,
) -> dict:
    reciprocal_ranks = []
    covered = 0
    top1 = 0
    for molecule, target in truth.items():
        group = frame[frame["molecule"] == molecule].sort_values(
            [score_column, "ranker_score", "candidate_key"],
            ascending=[False, False, True],
            na_position="last",
        )
        rank = None
        seen = set()
        for identity in group["candidate_key"]:
            if identity in seen:
                continue
            seen.add(identity)
            if identity == target:
                rank = len(seen)
                break
        hit = rank is not None and rank <= cutoff
        covered += hit
        top1 += rank == 1
        reciprocal_ranks.append(1.0 / rank if hit else 0.0)
    return {
        "molecules": len(truth),
        "covered": int(covered),
        "coverage": float(covered / len(truth)),
        "top1": float(top1 / len(truth)),
        "mrr": float(np.mean(reciprocal_ranks)),
    }


def bootstrap_delta(
    before: list[float],
    after: list[float],
    *,
    seed: int = 0,
    n_boot: int = 4000,
) -> dict:
    before_values = np.asarray(before)
    after_values = np.asarray(after)
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0, len(before_values), size=(n_boot, len(before_values))
    )
    delta = (
        after_values[indices].mean(axis=1)
        - before_values[indices].mean(axis=1)
    )
    return {
        "delta": float(after_values.mean() - before_values.mean()),
        "lo": float(np.quantile(delta, 0.025)),
        "hi": float(np.quantile(delta, 0.975)),
        "p_better": float((delta > 0).mean()),
    }


def rr_vector(
    frame: pd.DataFrame,
    score_column: str,
    truth: dict[str, str],
) -> list[float]:
    output = []
    for molecule, target in truth.items():
        group = frame[frame["molecule"] == molecule].sort_values(
            [score_column, "ranker_score", "candidate_key"],
            ascending=[False, False, True],
            na_position="last",
        )
        rank = None
        seen = set()
        for identity in group["candidate_key"]:
            if identity in seen:
                continue
            seen.add(identity)
            if identity == target:
                rank = len(seen)
                break
        output.append(1.0 / rank if rank and rank <= 25 else 0.0)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--panel-dir",
        type=Path,
        default=Path("data/external/casmi26_panel"),
    )
    parser.add_argument(
        "--scenario",
        default="structure_removed_from_pool",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/panel_verifier"),
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--fold-map",
        type=Path,
        default=Path(
            "data/external/casmi26_panel/"
            "casmi26-identity-disjoint-validation-folds/structures.parquet"
        ),
    )
    parser.add_argument("--fold-column", default="fold_identity")
    parser.add_argument(
        "--drop-features",
        default="",
        help="comma-separated feature names to drop",
    )
    args = parser.parse_args()
    import lightgbm as lgb

    dropped = {
        name.strip()
        for name in args.drop_features.split(",")
        if name.strip()
    }
    features = [name for name in FEATURES if name not in dropped]
    frame, truth = build_table(
        args.panel_dir,
        args.scenario,
        use_fpnet=any(
            name in features
            for name in ("fold0_full", "fold0_partial", "fpnet_ab")
        ),
    )
    frame["molecule"] = frame["molecule"].astype(str)
    queries = list(truth)
    print(
        f"scenario={args.scenario} rows={len(frame)} "
        f"molecules={len(queries)} truth_in_candidates={len(truth)}",
        flush=True,
    )
    baseline = rank_metrics(frame, "ranker_score", truth)
    print(json.dumps(baseline, indent=2), flush=True)

    rng = np.random.default_rng(args.seed)
    if args.fold_map.exists():
        fold_frame = pd.read_parquet(
            args.fold_map, columns=["inchikey14", args.fold_column]
        )
        fold_lookup = {
            str(row.inchikey14): int(getattr(row, args.fold_column))
            for row in fold_frame.itertuples(index=False)
            if pd.notna(getattr(row, args.fold_column))
        }
        fold_of = {}
        for query in queries:
            fold_of[query] = fold_lookup.get(
                query, int(rng.integers(0, args.folds))
            )
        fold_source = str(args.fold_map)
    else:
        order = rng.permutation(len(queries))
        fold_of = {
            queries[index]: position % args.folds
            for position, index in enumerate(order)
        }
        fold_source = "random"
    fold_counts = {
        str(fold): sum(value == fold for value in fold_of.values())
        for fold in sorted(set(fold_of.values()))
    }
    oof = np.full(len(frame), np.nan)
    best_iterations = []
    for fold in range(args.folds):
        positive_queries = set(
            frame.loc[frame["is_truth"], "molecule"].astype(str)
        )
        train_queries = [
            query
            for query in queries
            if fold_of[query] != fold and query in positive_queries
        ]
        valid_queries = [
            query for query in queries if fold_of[query] == fold
        ]
        train_mask = frame["molecule"].isin(set(train_queries)).to_numpy()
        valid_mask = frame["molecule"].isin(set(valid_queries)).to_numpy()
        train_frame = frame.loc[train_mask]
        valid_frame = frame.loc[valid_mask]
        train_groups = [
            int((train_frame["molecule"] == query).sum())
            for query in train_queries
        ]
        valid_groups = [
            int((valid_frame["molecule"] == query).sum())
            for query in valid_queries
        ]
        train = lgb.Dataset(
            train_frame[features],
            label=train_frame["is_truth"].astype(int),
            group=train_groups,
            free_raw_data=False,
        )
        valid = lgb.Dataset(
            valid_frame[features],
            label=valid_frame["is_truth"].astype(int),
            group=valid_groups,
            reference=train,
            free_raw_data=False,
        )
        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [1, 5, 25],
            "learning_rate": 0.05,
            "num_leaves": 15,
            "min_data_in_leaf": 20,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "label_gain": [0, 1],
            "verbosity": -1,
            "seed": args.seed + fold,
        }
        booster = lgb.train(
            params,
            train,
            num_boost_round=500,
            valid_sets=[valid],
            callbacks=[
                lgb.early_stopping(50, verbose=False),
                lgb.log_evaluation(0),
            ],
        )
        best_iteration = max(int(booster.best_iteration or 0), 20)
        scores = booster.predict(
            valid_frame[features], num_iteration=best_iteration
        )
        oof[valid_mask] = scores
        best_iterations.append(best_iteration)
        print(
            f"fold={fold} best_iter={best_iteration} "
            f"valid_molecules={len(valid_queries)}",
            flush=True,
        )
    frame["verifier_score"] = oof
    verifier = rank_metrics(frame, "verifier_score", truth)
    base_rr = rr_vector(frame, "ranker_score", truth)
    verifier_rr = rr_vector(frame, "verifier_score", truth)
    paired = bootstrap_delta(base_rr, verifier_rr, seed=args.seed)
    final_rounds = max(int(np.median(best_iterations)), 20)
    positive_queries = [
        query
        for query in queries
        if bool(frame.loc[frame["molecule"] == query, "is_truth"].any())
    ]
    final_frame = frame[frame["molecule"].isin(set(positive_queries))]
    final_groups = [
        int((final_frame["molecule"] == query).sum())
        for query in positive_queries
    ]
    final_train = lgb.Dataset(
        final_frame[features],
        label=final_frame["is_truth"].astype(int),
        group=final_groups,
        free_raw_data=False,
    )
    final_params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [1, 5, 25],
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "label_gain": [0, 1],
        "verbosity": -1,
        "seed": args.seed,
    }
    final_model = lgb.train(
        final_params,
        final_train,
        num_boost_round=final_rounds,
    )
    report = {
        "scenario": args.scenario,
        "rows": len(frame),
        "molecules": len(queries),
        "truth_in_candidates": len(truth),
        "baseline": baseline,
        "verifier": verifier,
        "paired_vs_ranker": paired,
        "best_iterations": best_iterations,
        "features": features,
        "final_rounds": final_rounds,
        "fold_source": fold_source,
        "fold_column": args.fold_column,
        "fold_counts": fold_counts,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.out / "candidate_rows.parquet", index=False)
    final_model.save_model(str(args.out / "lightgbm_verifier.txt"))
    (args.out / "feature_columns.json").write_text(
        json.dumps(features, indent=2) + "\n", encoding="utf-8"
    )
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
