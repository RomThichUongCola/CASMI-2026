"""Evaluate the panel-trained Class-3 verifier on the 31-case proxy export."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd


def _candidate_key(row: pd.Series) -> str:
    value = row.get("candidate_key")
    if value is None or (isinstance(value, float) and np.isnan(value)):
        value = row.get("smiles")
    return str(value)


@lru_cache(maxsize=4096)
def _direct_inchi14(smiles: str) -> str | None:
    try:
        from rdkit import Chem

        molecule = Chem.MolFromSmiles(smiles)
        return Chem.MolToInchiKey(molecule)[:14] if molecule is not None else None
    except Exception:
        return None


def _matches_target(row: pd.Series, target: str) -> bool:
    if _candidate_key(row) == str(target):
        return True
    smiles = str(row.get("smiles", "")).strip()
    if not smiles:
        return False
    direct = _direct_inchi14(smiles)
    return direct is not None and direct == str(target)


def _ordered_indices(group: pd.DataFrame, score_column: str) -> list[Any]:
    columns = [score_column]
    ascending = [False]
    for column in ("baseline_rank", "candidate_key", "smiles"):
        if column in group.columns and column not in columns:
            columns.append(column)
            ascending.append(True)
    ordered = group.sort_values(columns, ascending=ascending, kind="stable")
    return ordered.index.tolist()


def rerank_tail(
    frame: pd.DataFrame,
    *,
    slots: int = 2,
    score_column: str = "verifier_score",
) -> pd.DataFrame:
    """Reorder only the requested tail slots, always preserving baseline rank 1."""

    assert slots >= 0
    assert score_column in frame.columns
    result = frame.copy()
    result["rerank_rank"] = 0
    for _, group in result.groupby("molecule_id", sort=False):
        baseline = group.sort_values(
            ["baseline_rank", "candidate_key"],
            ascending=[True, True],
            kind="stable",
        )
        if baseline.empty:
            continue
        leader_index = baseline.index[0]
        leader_key = _candidate_key(baseline.loc[leader_index])
        chosen = [leader_index]
        seen = {leader_key}
        for index in _ordered_indices(group, score_column):
            key = _candidate_key(group.loc[index])
            if key in seen:
                continue
            chosen.append(index)
            seen.add(key)
            if len(chosen) >= slots + 1:
                break
        for index in baseline.index:
            key = _candidate_key(group.loc[index])
            if key not in seen:
                chosen.append(index)
                seen.add(key)
        # Keep duplicate rows addressable even if a malformed export contains one.
        for index in group.index:
            if index not in chosen:
                chosen.append(index)
        for rank, index in enumerate(chosen, 1):
            result.at[index, "rerank_rank"] = rank
    return result


def rank_metrics(
    frame: pd.DataFrame,
    truth: Mapping[str, str],
    rank_column: str,
    *,
    cutoff: int = 25,
) -> dict[str, float | int]:
    ranks: list[int | None] = []
    for molecule_id, target in truth.items():
        group = frame[frame["molecule_id"].astype(str) == str(molecule_id)]
        group = group.sort_values(
            [rank_column, "baseline_rank", "candidate_key"],
            ascending=[True, True, True],
            kind="stable",
            na_position="last",
        )
        seen = set()
        rank = None
        for row in group.itertuples(index=False):
            key = _candidate_key(pd.Series(row._asdict()))
            if key in seen:
                continue
            seen.add(key)
            if _matches_target(pd.Series(row._asdict()), target):
                rank = len(seen)
                break
        ranks.append(rank)
    reciprocal = [
        1.0 / rank if rank is not None and rank <= cutoff else 0.0
        for rank in ranks
    ]
    covered = sum(rank is not None and rank <= cutoff for rank in ranks)
    return {
        "molecules": len(ranks),
        "covered": int(covered),
        "coverage": float(covered / len(ranks)) if ranks else 0.0,
        "top1": float(sum(rank == 1 for rank in ranks) / len(ranks)) if ranks else 0.0,
        "mrr": float(np.mean(reciprocal)) if reciprocal else 0.0,
    }


def rr_vector(
    frame: pd.DataFrame,
    truth: Mapping[str, str],
    rank_column: str,
    *,
    cutoff: int = 25,
) -> list[float]:
    result = []
    for molecule_id, target in truth.items():
        group = frame[frame["molecule_id"].astype(str) == str(molecule_id)]
        group = group.sort_values(
            [rank_column, "baseline_rank", "candidate_key"],
            ascending=[True, True, True],
            kind="stable",
            na_position="last",
        )
        seen = set()
        rank = None
        for row in group.itertuples(index=False):
            key = _candidate_key(pd.Series(row._asdict()))
            if key in seen:
                continue
            seen.add(key)
            if _matches_target(pd.Series(row._asdict()), target):
                rank = len(seen)
                break
        result.append(1.0 / rank if rank is not None and rank <= cutoff else 0.0)
    return result


def bootstrap_delta(
    before: list[float],
    after: list[float],
    *,
    seed: int = 0,
    n_boot: int = 4000,
) -> dict[str, float]:
    before_values = np.asarray(before, dtype=float)
    after_values = np.asarray(after, dtype=float)
    indices = np.random.default_rng(seed).integers(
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


def prepare_features(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = frame.copy()
    if "baseline_rank" not in out:
        out["baseline_rank"] = out.get("candidate_index", out.get("rank", 1))
    if "rank" not in out:
        out["rank"] = out.get("candidate_index", out.get("baseline_rank", 1))
    if "ranker_score" not in out:
        fallback = -pd.to_numeric(out["baseline_rank"], errors="coerce").fillna(1e9)
        out["ranker_score"] = out.get("rrf_score", fallback)
        out["ranker_score"] = out["ranker_score"].where(
            pd.to_numeric(out["ranker_score"], errors="coerce").notna(),
            fallback,
        )
    if "log_popularity" not in out:
        out["log_popularity"] = np.log1p(out.get("popularity", 0.0))
    if "lib_high" not in out:
        lib_max = out.get("lib_max", pd.Series(0.0, index=out.index))
        lib_max = pd.to_numeric(lib_max, errors="coerce").fillna(0.0)
        out["lib_high"] = (lib_max >= 0.9).astype(float)
    for column in (
        "score_z",
        "score_gap",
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
        "log_substances",
        "log_pubmed",
        "log_patents",
        "np_flags",
    ):
        if column not in out:
            out[column] = 0.0
    return (
        out[features]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )


def apply_rank_mode(frame: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Select the rank feature used by the panel-trained verifier."""

    if mode == "final":
        return frame.copy()
    if mode != "prefusion":
        raise ValueError(f"unknown rank mode: {mode}")
    if "prefusion_rank" not in frame:
        raise KeyError("prefusion_rank")
    out = frame.copy()
    rank = pd.to_numeric(out["prefusion_rank"], errors="coerce")
    rank = rank.where(rank > 0, 99.0)
    out["rank"] = rank
    out["ranker_score"] = -rank
    grouped = out.groupby("molecule_id", sort=False)["ranker_score"]
    mean = grouped.transform("mean")
    std = grouped.transform(lambda values: values.std(ddof=0)).replace(0.0, np.nan)
    out["score_z"] = ((out["ranker_score"] - mean) / std).fillna(0.0)
    out["score_gap"] = grouped.transform("max") - out["ranker_score"]
    return out


def _load_truth(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text())
    truth = {}
    for key, value in payload.items():
        if isinstance(value, Mapping):
            value = value.get("key") or value.get("key14")
        if value:
            truth[str(key)] = str(value)
    return truth


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--feature-columns", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument(
        "--rank-mode",
        choices=("final", "prefusion"),
        default="final",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=4000)
    args = parser.parse_args()

    import lightgbm as lgb

    frame = pd.read_parquet(args.evidence)
    frame["molecule_id"] = frame["molecule_id"].astype(str)
    if "baseline_rank" not in frame:
        frame["baseline_rank"] = frame.get("candidate_index", frame.get("final_rank"))
    if "candidate_key" not in frame:
        frame["candidate_key"] = frame.get("metric_key", frame["smiles"])
    frame["baseline_rank"] = pd.to_numeric(
        frame["baseline_rank"], errors="coerce"
    ).fillna(1e9)
    frame["candidate_key"] = frame["candidate_key"].fillna(frame["smiles"]).astype(str)
    frame = apply_rank_mode(frame, args.rank_mode)
    truth = _load_truth(args.truth)
    features = json.loads(args.feature_columns.read_text())
    booster = lgb.Booster(model_file=str(args.model))
    matrix = prepare_features(frame, features)
    frame["verifier_score"] = booster.predict(matrix)
    result = rerank_tail(
        frame,
        slots=args.slots,
        score_column="verifier_score",
    )
    baseline = rank_metrics(frame, truth, "baseline_rank")
    verifier = rank_metrics(result, truth, "rerank_rank")
    before = rr_vector(frame, truth, "baseline_rank")
    after = rr_vector(result, truth, "rerank_rank")
    paired = bootstrap_delta(
        before,
        after,
        seed=args.seed,
        n_boot=args.bootstrap,
    )
    per_query = []
    for molecule_id, target in truth.items():
        base_group = frame[frame["molecule_id"] == molecule_id].sort_values(
            ["baseline_rank", "candidate_key"], kind="stable"
        )
        new_group = result[result["molecule_id"] == molecule_id].sort_values(
            ["rerank_rank", "candidate_key"], kind="stable"
        )
        base_rank = next(
            (
                i + 1
                for i, row in enumerate(base_group.itertuples(index=False))
                if _matches_target(pd.Series(row._asdict()), target)
            ),
            None,
        )
        new_rank = next(
            (
                i + 1
                for i, row in enumerate(new_group.itertuples(index=False))
                if _matches_target(pd.Series(row._asdict()), target)
            ),
            None,
        )
        per_query.append(
            {
                "molecule_id": molecule_id,
                "target": str(target),
                "baseline_rank": base_rank,
                "verifier_rank": new_rank,
                "baseline_rr": 1.0 / base_rank if base_rank and base_rank <= 25 else 0.0,
                "verifier_rr": 1.0 / new_rank if new_rank and new_rank <= 25 else 0.0,
            }
        )
    per_query_frame = pd.DataFrame(per_query)
    report = {
        "evidence": str(args.evidence),
        "model": str(args.model),
        "slots": args.slots,
        "rank_mode": args.rank_mode,
        "features": features,
        "baseline": baseline,
        "verifier_tail_safe": verifier,
        "paired": paired,
        "coverage_not_decreased": verifier["coverage"] >= baseline["coverage"],
        "delta_positive": paired["delta"] > 0,
        "ci_excludes_zero": paired["lo"] > 0,
        "note": "Panel-trained proxy evaluation; not a hidden-test claim.",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.out / "candidate_rows.parquet", index=False)
    per_query_frame.to_csv(args.out / "per_query.csv", index=False)
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
