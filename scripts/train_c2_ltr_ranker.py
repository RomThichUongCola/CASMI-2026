"""Train and cross-validate a listwise Class-2 candidate ranker.

The training table is built from the frozen 248-query MassBank Class-2 domain
used by ``scripts/eval_c2_candidate_union.py``. Each row is one canonical
candidate and each group is one query. The label is 1 only for the truth
InChIKey14.

The important measurement is not validation loss. It is out-of-fold MRR@25,
coverage and a paired molecule bootstrap against the deployable tail-safe
GLACIER baseline.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_c2_candidate_union import (  # noqa: E402
    DEFAULT_SOURCE_WEIGHTS,
    _glacier_by_identity,
    canonical_sources,
    candidate_metadata,
    load_domain,
    load_sources,
)
from src.casmi.candidate_ranking import (  # noqa: E402
    blend_score_maps,
    protect_prefix,
    rank_metrics,
    reciprocal_rank_scores,
    zscore,
)

RDLogger.DisableLog("rdApp.*")

SOURCE_NAMES = ("base", "pc", "eng", "pref", "tail", "overflow")
GLACIER_WEIGHT = 0.5


def _fingerprint(smiles: str):
    molecule = Chem.MolFromSmiles(str(smiles)) if smiles else None
    if molecule is None:
        return None, None
    return molecule, AllChem.GetMorganFingerprintAsBitVect(
        molecule, radius=2, nBits=2048
    )


_FP_CACHE: dict[str, tuple] = {}


def fingerprint(smiles: str):
    value = _FP_CACHE.get(smiles)
    if value is None:
        value = _fingerprint(smiles)
        _FP_CACHE[smiles] = value
    return value


def tanimoto(left_smiles: str | None, right_smiles: str | None) -> float:
    if not left_smiles or not right_smiles:
        return 0.0
    _left_mol, left = fingerprint(left_smiles)
    _right_mol, right = fingerprint(right_smiles)
    if left is None or right is None:
        return 0.0
    return float(DataStructs.TanimotoSimilarity(left, right))


def molecule_features(smiles: str) -> dict[str, float]:
    molecule, _fp = fingerprint(smiles)
    if molecule is None:
        return {
            "num_heavy": np.nan,
            "num_rings": np.nan,
            "num_aromatic_rings": np.nan,
            "num_hetero": np.nan,
            "num_n": np.nan,
            "num_o": np.nan,
            "num_s": np.nan,
            "num_halogen": np.nan,
            "num_rotatable": np.nan,
            "fraction_csp3": np.nan,
            "num_hbd": np.nan,
            "num_hba": np.nan,
            "formal_charge": np.nan,
            "num_stereo": np.nan,
            "mol_weight": np.nan,
        }
    counts = defaultdict(int)
    for atom in molecule.GetAtoms():
        counts[atom.GetSymbol()] += 1
    halogens = counts["F"] + counts["Cl"] + counts["Br"] + counts["I"]
    try:
        fraction_csp3 = float(rdMolDescriptors.CalcFractionCSP3(molecule))
    except Exception:
        fraction_csp3 = np.nan
    return {
        "num_heavy": float(molecule.GetNumHeavyAtoms()),
        "num_rings": float(rdMolDescriptors.CalcNumRings(molecule)),
        "num_aromatic_rings": float(
            rdMolDescriptors.CalcNumAromaticRings(molecule)
        ),
        "num_hetero": float(rdMolDescriptors.CalcNumHeteroatoms(molecule)),
        "num_n": float(counts["N"]),
        "num_o": float(counts["O"]),
        "num_s": float(counts["S"]),
        "num_halogen": float(halogens),
        "num_rotatable": float(rdMolDescriptors.CalcNumRotatableBonds(molecule)),
        "fraction_csp3": fraction_csp3,
        "num_hbd": float(rdMolDescriptors.CalcNumHBD(molecule)),
        "num_hba": float(rdMolDescriptors.CalcNumHBA(molecule)),
        "formal_charge": float(Chem.GetFormalCharge(molecule)),
        "num_stereo": float(rdMolDescriptors.CalcNumAtomStereoCenters(molecule)),
        "mol_weight": float(Descriptors.MolWt(molecule)),
    }


def _query_sources(
    query: str,
    sources: dict[str, dict[str, list[tuple[str, str]]]],
) -> tuple[dict[str, str], dict[str, dict[str, int]]]:
    smiles_by_identity: dict[str, str] = {}
    ranks: dict[str, dict[str, int]] = defaultdict(dict)
    for name in SOURCE_NAMES:
        seen: set[str] = set()
        for rank, (identity, smiles) in enumerate(
            sources[name].get(query, []), start=1
        ):
            if not identity or identity in seen:
                continue
            seen.add(identity)
            ranks[identity][name] = rank
            smiles_by_identity.setdefault(identity, smiles)
    return smiles_by_identity, ranks


def _source_top_formula(
    query: str,
    name: str,
    sources: dict[str, dict[str, list[tuple[str, str]]]],
) -> str | None:
    for _identity, smiles in sources[name].get(query, []):
        formula = candidate_metadata(smiles)[1]
        if formula is not None:
            return formula
    return None


def build_query_rows(
    query: str,
    sources: dict[str, dict[str, list[tuple[str, str]]]],
    glacier: dict[str, dict[str, float]],
    truth: dict[str, str],
    meta: dict[str, dict],
) -> list[dict]:
    smiles_by_identity, ranks = _query_sources(query, sources)
    if not smiles_by_identity:
        return []

    rrf_scores = reciprocal_rank_scores(
        {
            name: sources[name].get(query, [])
            for name in SOURCE_NAMES
        },
        weights=DEFAULT_SOURCE_WEIGHTS,
    )
    rrf_z = zscore(rrf_scores)
    glacier_identity = _glacier_by_identity(glacier.get(query) or {})
    glacier_z = zscore(glacier_identity)
    glacier_order = sorted(
        glacier_identity,
        key=lambda identity: (-glacier_identity[identity], identity),
    )
    glacier_rank = {
        identity: index for index, identity in enumerate(glacier_order, start=1)
    }

    neutral_mass = float(meta[query]["neutral_mass"])
    base_ids = [
        identity
        for identity, _smiles in sources["base"].get(query, [])
        if identity
    ]
    base_smiles = [
        smiles_by_identity.get(identity)
        for identity in base_ids[:5]
    ]
    pref_first = next(
        (
            smiles
            for identity, smiles in sources["pref"].get(query, [])
            if identity
        ),
        None,
    )
    pc_first = next(
        (
            smiles
            for identity, smiles in sources["pc"].get(query, [])
            if identity
        ),
        None,
    )

    leader_identity = base_ids[0] if base_ids else None
    leader_smiles = smiles_by_identity.get(leader_identity) if leader_identity else None
    leader_formula = candidate_metadata(leader_smiles)[1] if leader_smiles else None
    leader_mass = candidate_metadata(leader_smiles)[2] if leader_smiles else None
    leader_features = molecule_features(leader_smiles) if leader_smiles else {}

    pref_formula = _source_top_formula(query, "pref", sources)
    pc_formula = _source_top_formula(query, "pc", sources)
    base_top3_formulas = {
        candidate_metadata(smiles)[1]
        for smiles in base_smiles[:3]
        if smiles is not None
    }

    identities = sorted(
        smiles_by_identity,
        key=lambda identity: (
            ranks[identity].get("base", 10**6),
            -len(ranks[identity]),
            identity,
        ),
    )
    target = truth[query]
    glacier_count = len(glacier_identity)
    rows = []
    for identity in identities:
        smiles = smiles_by_identity[identity]
        _identity, formula, exact_mass = candidate_metadata(smiles)
        feats = molecule_features(smiles)
        ppm = (
            (exact_mass - neutral_mass) / neutral_mass * 1e6
            if exact_mass is not None and neutral_mass
            else np.nan
        )
        row = {
            "query": query,
            "identity": identity,
            "smiles": smiles,
            "label": int(identity == target),
            "n_sources": float(len(ranks[identity])),
            "rrf_score": float(rrf_scores.get(identity, 0.0)),
            "rrf_z": float(rrf_z.get(identity, 0.0)),
            "glacier_score": float(glacier_identity.get(identity, np.nan)),
            "glacier_z": float(glacier_z.get(identity, 0.0)),
            "glacier_rank": float(glacier_rank.get(identity, np.nan)),
            "has_glacier": float(identity in glacier_identity),
            "mass_ppm": float(ppm) if ppm is not None else np.nan,
            "abs_ppm": float(abs(ppm)) if ppm is not None else np.nan,
            "within_3ppm": float(
                ppm is not None and abs(ppm) <= 3.0
            ),
            "within_10ppm": float(
                ppm is not None and abs(ppm) <= 10.0
            ),
            "within_20ppm": float(
                ppm is not None and abs(ppm) <= 20.0
            ),
            "formula_match_leader": float(
                formula is not None and formula == leader_formula
            ),
            "formula_match_pref": float(
                formula is not None and formula == pref_formula
            ),
            "formula_match_pc": float(
                formula is not None and formula == pc_formula
            ),
            "formula_in_base_top3": float(
                formula is not None and formula in base_top3_formulas
            ),
            "is_base_leader": float(identity == leader_identity),
            "tani_base1": tanimoto(smiles, base_smiles[0] if base_smiles else None),
            "tani_base2": tanimoto(
                smiles, base_smiles[1] if len(base_smiles) > 1 else None
            ),
            "tani_base_top5": max(
                (
                    tanimoto(smiles, other)
                    for other in base_smiles[:5]
                    if other is not None
                ),
                default=0.0,
            ),
            "tani_pref1": tanimoto(smiles, pref_first),
            "tani_pc1": tanimoto(smiles, pc_first),
            "heavy_delta_leader": (
                feats["num_heavy"] - leader_features.get("num_heavy", np.nan)
                if leader_features
                else np.nan
            ),
            "ring_delta_leader": (
                feats["num_rings"] - leader_features.get("num_rings", np.nan)
                if leader_features
                else np.nan
            ),
            "query_n_candidates": float(len(identities)),
            "query_glacier_count": float(glacier_count),
            "query_glacier_available": float(glacier_count > 0),
            "query_base_count": float(len(base_ids)),
            "exact_mass": float(exact_mass) if exact_mass is not None else np.nan,
            "leader_mass": float(leader_mass) if leader_mass is not None else np.nan,
            "mass_delta_leader": (
                float(exact_mass - leader_mass)
                if exact_mass is not None and leader_mass is not None
                else np.nan
            ),
        }
        for name in SOURCE_NAMES:
            rank = ranks[identity].get(name)
            row[f"rank_{name}"] = float(rank) if rank is not None else np.nan
            row[f"has_{name}"] = float(rank is not None)
            row[f"inv_rank_{name}"] = 1.0 / rank if rank is not None else 0.0
        row.update(feats)
        rows.append(row)
    return rows


def build_table(
    sources: dict[str, dict[str, list[tuple[str, str]]]],
    glacier: dict[str, dict[str, float]],
    truth: dict[str, str],
    meta: dict[str, dict],
) -> pd.DataFrame:
    rows = []
    for query in truth:
        rows.extend(build_query_rows(query, sources, glacier, truth, meta))
    frame = pd.DataFrame(rows)
    return frame.sort_values("query", kind="stable").reset_index(drop=True)


def assign_folds(
    queries: list[str],
    meta: dict[str, dict],
    *,
    seed: int,
    n_folds: int = 5,
) -> dict[str, int]:
    strata: dict[str, list[str]] = defaultdict(list)
    for query in queries:
        source = str(meta[query].get("source", "unknown"))
        strata[source].append(query)
    folds: dict[str, int] = {}
    for source_queries in strata.values():
        ordered = sorted(
            source_queries,
            key=lambda query: hashlib.sha256(
                f"{seed}:{query}".encode("utf-8")
            ).hexdigest(),
        )
        offset = seed % n_folds
        for index, query in enumerate(ordered):
            folds[query] = (index + offset) % n_folds
    if set(folds) != set(queries):
        raise ValueError("fold assignment lost queries")
    return folds


def _group_sizes(
    frame: pd.DataFrame,
    queries: list[str],
) -> list[int]:
    counts = frame.groupby("query", sort=False).size()
    return [int(counts[query]) for query in queries]


def _mrr_feval(group_sizes: list[int]):
    def feval(preds: np.ndarray, dataset) -> tuple[str, float, bool]:
        labels = dataset.get_label()
        offset = 0
        reciprocal_ranks = []
        for size in group_sizes:
            group_preds = preds[offset : offset + size]
            group_labels = labels[offset : offset + size]
            order = np.argsort(-group_preds, kind="stable")
            positions = np.flatnonzero(group_labels[order] == 1)
            reciprocal_ranks.append(
                1.0 / (positions[0] + 1) if len(positions) else 0.0
            )
            offset += size
        return "mrr", float(np.mean(reciprocal_ranks)), True

    return feval


def _subset(
    frame: pd.DataFrame,
    feature_columns: list[str],
    queries: list[str],
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    mask = frame["query"].isin(set(queries)).to_numpy()
    subset = frame.loc[mask]
    groups = [len(subset[subset["query"] == query]) for query in queries]
    return (
        subset[feature_columns].to_numpy(dtype=np.float64),
        subset["label"].to_numpy(dtype=np.int32),
        groups,
    )


def _params(seed: int, num_threads: int) -> dict:
    return {
        "objective": "lambdarank",
        "metric": "None",
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_data_in_leaf": 30,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "lambdarank_truncation_level": 25,
        "label_gain": [0, 1],
        "verbosity": -1,
        "num_threads": num_threads,
        "seed": seed,
        "deterministic": True,
    }


def train_fold(
    frame: pd.DataFrame,
    feature_columns: list[str],
    train_queries: list[str],
    valid_queries: list[str],
    *,
    seed: int,
    num_threads: int,
) -> tuple:
    import lightgbm as lgb

    x_train, y_train, train_groups = _subset(
        frame, feature_columns, train_queries
    )
    x_valid, y_valid, valid_groups = _subset(
        frame, feature_columns, valid_queries
    )
    train = lgb.Dataset(
        x_train,
        label=y_train,
        group=train_groups,
        free_raw_data=False,
        feature_name=feature_columns,
    )
    valid = lgb.Dataset(
        x_valid,
        label=y_valid,
        group=valid_groups,
        reference=train,
        free_raw_data=False,
        feature_name=feature_columns,
    )
    params = _params(seed, num_threads)
    booster = lgb.train(
        params,
        train,
        num_boost_round=1000,
        valid_sets=[valid],
        valid_names=["valid"],
        feval=_mrr_feval(valid_groups),
        callbacks=[
            lgb.early_stopping(80, first_metric_only=True, verbose=False),
            lgb.log_evaluation(0),
        ],
    )
    best_iteration = max(int(booster.best_iteration or 0), 40)
    return booster, best_iteration


def train_final(
    frame: pd.DataFrame,
    feature_columns: list[str],
    queries: list[str],
    *,
    seed: int,
    num_threads: int,
    num_rounds: int,
):
    import lightgbm as lgb

    x_train, y_train, train_groups = _subset(
        frame, feature_columns, queries
    )
    train = lgb.Dataset(
        x_train,
        label=y_train,
        group=train_groups,
        free_raw_data=False,
        feature_name=feature_columns,
    )
    return lgb.train(
        _params(seed, num_threads),
        train,
        num_boost_round=num_rounds,
    )


def rank_by_scores(
    candidates: pd.DataFrame,
    score_column: str,
) -> dict[str, list[str]]:
    ranked: dict[str, list[str]] = {}
    for query, group in candidates.groupby("query", sort=False):
        order = group.sort_values(
            [score_column, "rank_base", "identity"],
            ascending=[False, True, True],
            na_position="last",
        )
        ranked[str(query)] = order["identity"].tolist()
    return ranked


def tail_safe(
    base_order: dict[str, list[str]],
    reranked: dict[str, list[str]],
) -> dict[str, list[str]]:
    output = {}
    for query, original in base_order.items():
        output[query] = protect_prefix(
            original,
            reranked.get(query, original),
            prefix=1,
            limit=25,
        )
    return output


def _rr(rank: int | None) -> float:
    return 1.0 / rank if rank is not None and rank <= 25 else 0.0


def rr_vector(
    order: dict[str, list[str]],
    truth: dict[str, str],
) -> dict[str, float]:
    output = {}
    for query, target in truth.items():
        rank = None
        seen = set()
        for identity in order.get(query, []):
            if identity in seen:
                continue
            seen.add(identity)
            if identity == target:
                rank = len(seen)
                break
        output[query] = _rr(rank)
    return output


def bootstrap_vectors(
    before: dict[str, float],
    after: dict[str, float],
    *,
    n_boot: int = 4000,
    seed: int = 0,
) -> dict:
    queries = list(before)
    before_values = np.asarray([before[q] for q in queries])
    after_values = np.asarray([after[q] for q in queries])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(queries), size=(n_boot, len(queries)))
    delta = after_values[indices].mean(axis=1) - before_values[indices].mean(axis=1)
    return {
        "delta": float(after_values.mean() - before_values.mean()),
        "lo": float(np.quantile(delta, 0.025)),
        "hi": float(np.quantile(delta, 0.975)),
        "p_better": float((delta > 0).mean()),
    }


def evaluate_variant(
    order: dict[str, list[str]],
    truth: dict[str, str],
) -> dict:
    return rank_metrics(order, truth)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/c2_ltr_ranker")
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    root = args.root.resolve()
    _frame, meta, truth = load_domain(root)
    sources = canonical_sources(load_sources(root))
    glacier = json.loads(
        (root / "artifacts/glall_out/glall_scores.json").read_text(
            encoding="utf-8"
        )
    )
    candidates = build_table(sources, glacier, truth, meta)
    queries = list(truth)
    feature_columns = [
        column
        for column in candidates.columns
        if column
        not in {
            "query",
            "identity",
            "smiles",
            "label",
        }
    ]
    print(
        f"candidate rows={len(candidates)} queries={len(queries)} "
        f"features={len(feature_columns)}",
        flush=True,
    )

    base_order = {
        query: [
            identity
            for identity, _smiles in sources["base"].get(query, [])
            if identity
        ]
        for query in queries
    }
    rrf_scores = {
        query: reciprocal_rank_scores(
            {
                name: sources[name].get(query, [])
                for name in SOURCE_NAMES
            },
            weights=DEFAULT_SOURCE_WEIGHTS,
        )
        for query in queries
    }
    best_smiles = {
        query: {
            identity: smiles
            for identity, smiles in (
                item
                for name in SOURCE_NAMES
                for item in sources[name].get(query, [])
            )
        }
        for query in queries
    }
    glacier_orders = {}
    gated_orders = {}
    for query in queries:
        glacier_map = _glacier_by_identity(glacier.get(query) or {})
        blended = blend_score_maps(
            rrf_scores[query],
            glacier_map,
            secondary_weight=GLACIER_WEIGHT,
        )
        ordered = [
            identity
            for identity in sorted(
                blended,
                key=lambda identity: (-blended[identity], identity),
            )
            if identity in best_smiles[query]
        ]
        glacier_orders[query] = protect_prefix(
            base_order[query], ordered, prefix=1, limit=25
        )
        gated_orders[query] = (
            glacier_orders[query] if glacier_map else base_order[query]
        )

    baseline_report = {
        "base": evaluate_variant(base_order, truth),
        "rrf_union": evaluate_variant(
            {
                query: [
                    identity
                    for identity in sorted(
                        rrf_scores[query],
                        key=lambda identity: (-rrf_scores[query][identity], identity),
                    )
                ]
                for query in queries
            },
            truth,
        ),
        "tail_safe_glacier_w0.5": evaluate_variant(glacier_orders, truth),
        "gated_tail_safe_glacier_w0.5": evaluate_variant(gated_orders, truth),
    }
    print(json.dumps(baseline_report, indent=2), flush=True)

    oof_rows = []
    best_iterations = []
    fold_count = 0
    for repeat in range(args.repeats):
        fold_of = assign_folds(
            queries,
            meta,
            seed=args.seed + repeat,
            n_folds=args.folds,
        )
        for fold in range(args.folds):
            train_queries = [q for q in queries if fold_of[q] != fold]
            valid_queries = [q for q in queries if fold_of[q] == fold]
            booster, best_iteration = train_fold(
                candidates,
                feature_columns,
                train_queries,
                valid_queries,
                seed=args.seed + repeat * 100 + fold,
                num_threads=args.threads,
            )
            mask = candidates["query"].isin(set(valid_queries)).to_numpy()
            valid_frame = candidates.loc[mask]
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
            fold_count += 1
            print(
                f"repeat={repeat} fold={fold} best_iter={best_iteration} "
                f"valid_queries={len(valid_queries)}",
                flush=True,
            )

    oof = pd.DataFrame(oof_rows)
    oof_scores = (
        oof.groupby(["query", "identity"], sort=False)["score"]
        .mean()
        .reset_index()
    )
    ranked_frame = candidates[
        ["query", "identity", "smiles", "rank_base", "is_base_leader"]
    ].merge(oof_scores, on=["query", "identity"], how="left")
    ranked_frame["score"] = ranked_frame["score"].fillna(
        ranked_frame["score"].min() - 1.0
    )
    ltr_full = rank_by_scores(ranked_frame, "score")
    ltr_tail = tail_safe(base_order, ltr_full)
    ltr_gated = {
        query: (
            ltr_tail[query]
            if _glacier_by_identity(glacier.get(query) or {})
            else base_order[query]
        )
        for query in queries
    }
    variant_report = {
        "ltr_full": evaluate_variant(ltr_full, truth),
        "ltr_tail_safe": evaluate_variant(ltr_tail, truth),
        "ltr_tail_safe_glacier_gate": evaluate_variant(ltr_gated, truth),
    }

    base_rr = rr_vector(base_order, truth)
    glacier_rr = rr_vector(glacier_orders, truth)
    paired = {}
    for name, order in (
        ("ltr_full", ltr_full),
        ("ltr_tail_safe", ltr_tail),
        ("ltr_tail_safe_glacier_gate", ltr_gated),
    ):
        rr = rr_vector(order, truth)
        paired[name] = {
            "vs_base": bootstrap_vectors(base_rr, rr, seed=args.seed),
            "vs_tail_safe_glacier": bootstrap_vectors(
                glacier_rr, rr, seed=args.seed
            ),
        }

    final_iteration = max(int(np.median(best_iterations)), 40)
    final_booster = train_final(
        candidates,
        feature_columns,
        queries,
        seed=args.seed,
        num_threads=args.threads,
        num_rounds=final_iteration,
    )

    report = {
        "domain": {
            "queries": len(truth),
            "candidate_rows": int(len(candidates)),
            "features": len(feature_columns),
            "metric": "MRR@25",
            "folds": args.folds,
            "repeats": args.repeats,
            "best_iterations": best_iterations,
            "median_best_iteration": final_iteration,
        },
        "candidate_coverage": float(
            candidates.groupby("query")["label"].max().mean()
        ),
        "baselines": baseline_report,
        "variants": variant_report,
        "paired": paired,
    }

    args.out.mkdir(parents=True, exist_ok=True)
    candidates.to_parquet(args.out / "candidate_rows.parquet", index=False)
    oof.to_parquet(args.out / "oof_scores.parquet", index=False)
    pd.DataFrame(
        [
            {
                "query": query,
                "rank": rank,
                "identity": identity,
                "smiles": best_smiles[query].get(identity),
                "strategy": "ltr_tail_safe_glacier_gate",
            }
            for query in queries
            for rank, identity in enumerate(ltr_gated[query][:25], start=1)
        ]
    ).to_csv(args.out / "oof_ranking.csv", index=False)
    per_query_rows = []
    for query in queries:
        def rank_of(order: dict[str, list[str]]) -> int | None:
            try:
                return order[query].index(truth[query]) + 1
            except ValueError:
                return None

        per_query_rows.append(
            {
                "query": query,
                "source": meta[query]["source"],
                "truth": truth[query],
                "rank_base": rank_of(base_order),
                "rank_glacier": rank_of(glacier_orders),
                "rank_ltr_full": rank_of(ltr_full),
                "rank_ltr_tail_safe": rank_of(ltr_tail),
                "rank_ltr_gated": rank_of(ltr_gated),
            }
        )
    pd.DataFrame(per_query_rows).to_csv(
        args.out / "per_query.csv", index=False
    )
    pd.DataFrame(
        {
            "feature": feature_columns,
            "gain": final_booster.feature_importance(
                importance_type="gain", iteration=final_iteration
            ),
            "split": final_booster.feature_importance(
                importance_type="split", iteration=final_iteration
            ),
        }
    ).sort_values("gain", ascending=False).to_csv(
        args.out / "feature_importance.csv", index=False
    )
    final_booster.save_model(
        str(args.out / "lightgbm_ranker.txt"), num_iteration=final_iteration
    )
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
