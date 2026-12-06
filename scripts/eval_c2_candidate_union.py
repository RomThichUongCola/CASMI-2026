"""Evaluate deployable candidate-union and spectral reranking rules for Class 2.

The fixed domain is the 248 MassBank structures that PubChem can find at 10 ppm.
No reference spectrum from those structures is used by the source lists. The
main criterion is paired MRR@25; coverage and top-1 are reported separately.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from src.casmi.candidate_ranking import (
        blend_score_maps,
        protect_prefix,
        rank_metrics,
        reciprocal_rank_scores,
    )
except ImportError:
    from casmi.candidate_ranking import (
        blend_score_maps,
        protect_prefix,
        rank_metrics,
        reciprocal_rank_scores,
    )

RDLogger.DisableLog("rdApp.*")
DEFAULT_SOURCE_WEIGHTS = {
    "base": 3.0,
    "pc": 2.0,
    "eng": 1.0,
    "pref": 1.0,
    "tail": 1.0,
    "overflow": 1.0,
}


def _finite(value) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


@lru_cache(maxsize=200_000)
def candidate_metadata(smiles: str) -> tuple[str | None, str | None, float | None]:
    molecule = Chem.MolFromSmiles(str(smiles)) if smiles else None
    if molecule is None:
        return None, None, None
    try:
        Chem.RemoveStereochemistry(molecule)
        identity = Chem.MolToInchiKey(molecule)
        identity = identity[:14] if identity else None
    except Exception:
        identity = None
    try:
        formula = CalcMolFormula(molecule)
    except Exception:
        formula = None
    try:
        mass = float(Descriptors.ExactMolWt(molecule))
    except Exception:
        mass = None
    return identity, formula, mass


def load_domain(root: Path) -> tuple[pd.DataFrame, dict[str, dict], dict[str, str]]:
    coverage = pd.read_csv(root / "artifacts/pubchem_cov/pubchem_coverage_rows.csv")
    coverage["found"] = coverage.found.astype(str).str.lower().isin(("true", "1"))
    frame = pd.read_parquet(root / "artifacts/validation_external.parquet")
    frame = frame.drop_duplicates("key14")
    frame = frame[
        frame.key14.astype(str).isin(
            set(coverage.loc[coverage.found, "key14"].astype(str))
        )
    ].reset_index(drop=True)
    if len(frame) != 248:
        raise ValueError(f"expected 248 fixed Class-2 queries, got {len(frame)}")
    meta = {}
    truth = {}
    for index, row in enumerate(frame.itertuples(index=False)):
        query = f"c2p{index:03d}"
        meta[query] = {
            "key": str(row.key14),
            "formula": str(row.formula),
            "neutral_mass": float(row.neutral_mass),
            "source": str(row.source),
        }
        truth[query] = str(row.key14)
    return frame, meta, truth


def load_sources(root: Path) -> dict[str, dict[str, list[str]]]:
    submission = pd.read_csv(
        root / "artifacts/c2proxy_out/submission.csv",
        dtype=str,
        keep_default_na=False,
    )
    base = {
        str(row.molecule_id): [value for value in str(row.smiles).split(";") if value]
        for row in submission.itertuples(index=False)
    }
    pubchem = json.loads(
        (root / "artifacts/c2proxy_out/pc_lists.json").read_text(encoding="utf-8")
    )
    engine = json.loads(
        (root / "artifacts/c2proxy_out/eng_lists.json").read_text(encoding="utf-8")
    )
    candidates = json.loads(
        (root / "artifacts/glall_out/e004_candidate_inputs.json").read_text(
            encoding="utf-8"
        )
    )
    return {
        "base": base,
        "pc": {
            query: list((payload or {}).get("pc", []))
            for query, payload in pubchem.items()
        },
        "eng": {
            query: list((payload or {}).get("smiles", []))
            for query, payload in engine.items()
        },
        "pref": {
            query: list(values or [])
            for query, values in candidates["prefusion"].items()
        },
        "tail": {
            query: list(values or [])
            for query, values in candidates["base_tail"].items()
        },
        "overflow": {
            query: list(values or [])
            for query, values in candidates["fusion_overflow"].items()
        },
    }


def canonical_sources(
    sources: dict[str, dict[str, list[str]]],
) -> dict[str, dict[str, list[tuple[str, str]]]]:
    output: dict[str, dict[str, list[tuple[str, str]]]] = {}
    for source, query_values in sources.items():
        output[source] = {}
        for query, candidates in query_values.items():
            records = []
            seen = set()
            for smiles in candidates:
                identity, _formula, _mass = candidate_metadata(smiles)
                if identity is None or identity in seen:
                    continue
                seen.add(identity)
                records.append((identity, smiles))
            output[source][query] = records
    return output


def ordered_smiles(
    scores: dict[str, float],
    best_smiles: dict[str, str],
) -> list[str]:
    return [
        best_smiles[identity]
        for identity in sorted(
            scores,
            key=lambda identity: (-scores[identity], identity),
        )
    ]


def identity_rank_map(candidates: list[str]) -> dict[str, int]:
    ranks = {}
    for smiles in candidates:
        identity, _formula, _mass = candidate_metadata(smiles)
        if identity is not None and identity not in ranks:
            ranks[identity] = len(ranks) + 1
    return ranks


def protect_identity_prefix(
    original: list[str],
    reranked: list[str],
    *,
    prefix: int,
    limit: int = 25,
) -> list[str]:
    smiles_by_identity = {}
    for smiles in original + reranked:
        identity = candidate_metadata(smiles)[0]
        if identity is not None:
            smiles_by_identity.setdefault(identity, smiles)
    original_identities = [
        identity
        for smiles in original
        if (identity := candidate_metadata(smiles)[0]) is not None
    ]
    reranked_identities = [
        identity
        for smiles in reranked
        if (identity := candidate_metadata(smiles)[0]) is not None
    ]
    identities = protect_prefix(
        original_identities,
        reranked_identities,
        prefix=prefix,
        limit=limit,
    )
    return [smiles_by_identity[identity] for identity in identities]


def _rr_at_25(rank: int | None) -> float:
    return 1.0 / rank if rank is not None and rank <= 25 else 0.0


def bootstrap_delta(
    before: dict[str, list[str]],
    after: dict[str, list[str]],
    truth: dict[str, str],
    *,
    n_boot: int = 4000,
    seed: int = 0,
) -> dict:
    queries = list(truth)
    before_rr = np.asarray(
        [
            _rr_at_25(identity_rank_map(before[query]).get(truth[query]))
            for query in queries
        ]
    )
    after_rr = np.asarray(
        [
            _rr_at_25(identity_rank_map(after[query]).get(truth[query]))
            for query in queries
        ]
    )
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(queries), size=(n_boot, len(queries)))
    delta = after_rr[indices].mean(axis=1) - before_rr[indices].mean(axis=1)
    return {
        "delta": float(after_rr.mean() - before_rr.mean()),
        "lo": float(np.quantile(delta, 0.025)),
        "hi": float(np.quantile(delta, 0.975)),
        "p_better": float((delta > 0).mean()),
    }


def _metric_input(
    candidates: dict[str, list[str]],
    truth: dict[str, str],
) -> dict[str, list[str]]:
    return {
        query: [
            identity
            for smiles in candidates[query]
            if (identity := candidate_metadata(smiles)[0]) is not None
        ]
        for query in truth
    }


def _glacier_by_identity(
    values: dict[str, float],
) -> dict[str, float]:
    output = {}
    for smiles, value in values.items():
        identity, _formula, _mass = candidate_metadata(smiles)
        score = _finite(value)
        if identity is None or score is None:
            continue
        output[identity] = max(score, output.get(identity, -math.inf))
    return output


def evaluate(
    sources: dict[str, dict[str, list[tuple[str, str]]]],
    meta: dict[str, dict],
    truth: dict[str, str],
    glacier: dict[str, dict[str, float]],
) -> tuple[dict, dict[str, list[str]], pd.DataFrame]:
    queries = list(truth)
    report = {"domain": {"queries": len(queries), "metric": "MRR@25"}}
    ranked: dict[str, list[str]] = {}

    for source in sources:
        per_query = {
            query: [identity for identity, _smiles in sources[source].get(query, [])]
            for query in queries
        }
        report[source] = rank_metrics(per_query, truth)

    base_scores = {}
    best_smiles: dict[str, dict[str, str]] = defaultdict(dict)
    for query in queries:
        combined = {}
        for values in sources.values():
            for identity, smiles in values.get(query, []):
                combined.setdefault(identity, smiles)
        best_smiles[query] = combined
        base_scores[query] = reciprocal_rank_scores(
            {source: values.get(query, []) for source, values in sources.items()},
            weights=DEFAULT_SOURCE_WEIGHTS,
        )
    ranked["rrf_union"] = {
        query: ordered_smiles(base_scores[query], best_smiles[query])
        for query in queries
    }
    report["rrf_union"] = rank_metrics(_metric_input(ranked["rrf_union"], truth), truth)

    glacier_weight_results = {}
    for weight in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        orders = {}
        for query in queries:
            blended = blend_score_maps(
                base_scores[query],
                _glacier_by_identity(glacier.get(query) or {}),
                secondary_weight=weight,
            )
            orders[query] = ordered_smiles(blended, best_smiles[query])
        name = f"glacier_w{weight:g}"
        ranked[name] = orders
        glacier_weight_results[name] = rank_metrics(_metric_input(orders, truth), truth)
    report["glacier_blends"] = glacier_weight_results

    formula_orders = {}
    formula_glacier_orders = {}
    for query in queries:
        formula_scores = dict(base_scores[query])
        for identity in formula_scores:
            smiles = best_smiles[query][identity]
            formula = candidate_metadata(smiles)[1]
            if formula == meta[query]["formula"]:
                formula_scores[identity] += 10.0
        formula_orders[query] = ordered_smiles(formula_scores, best_smiles[query])
        formula_glacier_orders[query] = ordered_smiles(
            blend_score_maps(
                formula_scores,
                _glacier_by_identity(glacier.get(query) or {}),
                secondary_weight=0.5,
            ),
            best_smiles[query],
        )
    ranked["formula_oracle"] = formula_orders
    ranked["formula_oracle_glacier_w0.5"] = formula_glacier_orders
    for name in ("formula_oracle", "formula_oracle_glacier_w0.5"):
        report[name] = rank_metrics(_metric_input(ranked[name], truth), truth)
        report[name]["deployable"] = False
        report[name]["reason"] = "uses the MassBank molecular formula at evaluation"

    baseline = ranked["base"] = {
        query: [
            smiles
            for identity, smiles in sources["base"].get(query, [])
            if identity is not None
        ]
        for query in queries
    }
    report["base"] = rank_metrics(_metric_input(baseline, truth), truth)
    selected = "glacier_w0.5"
    report["selected"] = selected
    tail_safe_name = "tail_safe_glacier_w0.5"
    ranked[tail_safe_name] = {
        query: protect_identity_prefix(
            baseline[query],
            ranked[selected][query],
            prefix=1,
        )
        for query in queries
    }
    report[tail_safe_name] = rank_metrics(
        _metric_input(ranked[tail_safe_name], truth),
        truth,
    )

    report["paired_vs_base"] = bootstrap_delta(
        baseline,
        ranked[selected],
        truth,
    )
    report["tail_safe_paired_vs_base"] = bootstrap_delta(
        baseline,
        ranked[tail_safe_name],
        truth,
    )
    rows = []
    for query in queries:
        base_rank = identity_rank_map(baseline[query]).get(truth[query])
        variant_rank = identity_rank_map(ranked[selected][query]).get(truth[query])
        rows.append(
            {
                "query": query,
                "source": meta[query]["source"],
                "truth": truth[query],
                "rank_base": base_rank,
                "rank_glacier_w0.5": variant_rank,
                "rr_base": _rr_at_25(base_rank),
                "rr_glacier_w0.5": _rr_at_25(variant_rank),
            }
        )
    per_query = pd.DataFrame(rows)
    for source, group in per_query.groupby("source", sort=False):
        report.setdefault("by_source", {})[str(source)] = {
            "molecules": int(len(group)),
            "base_mrr": float(group.rr_base.mean()),
            "variant_mrr": float(group["rr_glacier_w0.5"].mean()),
            "delta": float((group["rr_glacier_w0.5"] - group.rr_base).mean()),
        }
    return report, ranked, per_query


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/c2_candidate_union"),
    )
    args = parser.parse_args()
    root = args.root.resolve()
    _frame, meta, truth = load_domain(root)
    sources = canonical_sources(load_sources(root))
    glacier = json.loads(
        (root / "artifacts/glall_out/glall_scores.json").read_text(encoding="utf-8")
    )
    report, ranked, per_query = evaluate(sources, meta, truth, glacier)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    per_query.to_csv(args.out / "per_query.csv", index=False)
    pd.DataFrame(
        [
            {"query": query, "rank": index, "smiles": smiles}
            for query, values in ranked[report["selected"]].items()
            for index, smiles in enumerate(values[:25], start=1)
        ]
    ).to_csv(args.out / "selected_candidates.csv", index=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
