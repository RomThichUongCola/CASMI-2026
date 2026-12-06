"""Evaluate a tail-safe external structure channel for Class 2.

The channel inserts fragment-scored structures from a mass-indexed external
pool after the protected leader. Truth keys are used only for measurement.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_c2_candidate_union import (
    _metric_input,
    candidate_metadata,
    canonical_sources,
    evaluate,
    load_domain,
    load_sources,
    rank_metrics,
)
from scripts.eval_c2_mass_source_prior import (
    _apply_mass_source_prior,
    _candidate_info,
)
from scripts.eval_c3_external_fragment_channel import _spectrum
from scripts.eval_c3_external_fragment_stress import (
    summarize_paired_ranks,
)
from src.casmi.frag_rescore import score_molecule, warmup

PROTON = 1.007276466


def formula_matches(
    candidate_formula: str | None,
    query_formula: str | None,
) -> bool:
    """Compare neutral molecular formulae after removing surrounding whitespace."""
    candidate = str(candidate_formula or "").replace(" ", "").strip()
    query = str(query_formula or "").replace(" ", "").strip()
    return bool(candidate and query and candidate == query)


def formulas_for_gate(
    *,
    query_id: str,
    meta: dict[str, dict],
    baseline: list[dict],
    source: str,
    leader_top_k: int = 1,
) -> list[str]:
    """Resolve the formula set used to partition the external pool."""
    if source == "oracle":
        formula = str(meta[query_id].get("formula") or "").strip()
        return [formula] if formula else []
    if source == "leader":
        formulas: list[str] = []
        seen: set[str] = set()
        for candidate in baseline[: max(int(leader_top_k), 1)]:
            formula = str(candidate.get("formula") or "").replace(" ", "").strip()
            if formula and formula not in seen:
                seen.add(formula)
                formulas.append(formula)
        return formulas
    raise ValueError(f"unknown formula source: {source!r}")


def formula_for_gate(
    *,
    query_id: str,
    meta: dict[str, dict],
    baseline: list[dict],
    source: str,
) -> str | None:
    """Backward-compatible single-formula resolver."""
    formulas = formulas_for_gate(
        query_id=query_id,
        meta=meta,
        baseline=baseline,
        source=source,
    )
    return formulas[0] if formulas else None


def mass_matches_query(
    candidate_mass: float,
    neutral_mass: float,
    precursor_mz: float | None,
    *,
    ppm: float = 10.0,
    proton_variants: bool = True,
) -> bool:
    """Return whether a neutral or ionized candidate mass is in a query window."""
    try:
        candidate_mass = float(candidate_mass)
        neutral_mass = float(neutral_mass)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(candidate_mass) or not math.isfinite(neutral_mass):
        return False
    if candidate_mass <= 0 or neutral_mass <= 0:
        return False

    references = [neutral_mass]
    if proton_variants:
        references.extend((neutral_mass - PROTON, neutral_mass + PROTON))
    try:
        precursor_mz = float(precursor_mz)
    except (TypeError, ValueError):
        precursor_mz = None
    if precursor_mz is not None and math.isfinite(precursor_mz) and precursor_mz > 0:
        references.append(precursor_mz)
    return any(
        abs(candidate_mass - reference) / reference * 1e6 <= float(ppm)
        for reference in references
    )


def insert_after_leader(
    baseline: list[dict],
    selected: list[dict],
    *,
    limit: int = 25,
) -> list[dict]:
    """Insert novel selected candidates after rank 1, then preserve the baseline tail."""
    baseline = list(baseline or [])
    selected = list(selected or [])
    if not baseline:
        return selected[:limit]

    baseline_keys = {
        str(candidate.get("candidate_key") or "") for candidate in baseline
    }
    output = [baseline[0]]
    seen = {str(baseline[0].get("candidate_key") or "")}
    for candidate in selected:
        key = str(candidate.get("candidate_key") or "")
        if not key or key in baseline_keys or key in seen:
            continue
        seen.add(key)
        output.append(candidate)
        if len(output) >= limit:
            return output
    for candidate in baseline[1:]:
        key = str(candidate.get("candidate_key") or "")
        if not key or key in seen:
            continue
        seen.add(key)
        output.append(candidate)
        if len(output) >= limit:
            break
    return output


def replace_tail_if_supported(
    baseline: list[dict],
    selected: list[dict],
    *,
    margin: float = 0.0,
    limit: int = 25,
) -> list[dict]:
    """Append or replace only the last baseline slot with a stronger novel candidate."""
    baseline = list(baseline or [])
    selected = list(selected or [])
    if not baseline:
        return selected[:limit]
    baseline_keys = {
        str(candidate.get("candidate_key") or "") for candidate in baseline
    }
    novel = [
        candidate
        for candidate in selected
        if str(candidate.get("candidate_key") or "") not in baseline_keys
        and math.isfinite(float(candidate.get("fragment_score", math.nan)))
    ]
    if not novel:
        return baseline
    best = max(
        novel,
        key=lambda candidate: (
            float(candidate["fragment_score"]),
            str(candidate.get("candidate_key") or ""),
        ),
    )
    try:
        tail_score = float(baseline[-1].get("fragment_score", -math.inf))
    except (TypeError, ValueError):
        tail_score = -math.inf
    if float(best["fragment_score"]) < tail_score + float(margin):
        return baseline
    return baseline[:-1] + [best]


def apply_external_policy(
    row: dict,
    *,
    margin: float,
    top_k: int,
    library_tau: float = 0.9,
    placement: str = "leader",
) -> list[dict]:
    """Apply a score-margin-gated external insertion policy to one row."""
    baseline = list(row.get("baseline") or [])
    external = list(row.get("external") or [])
    if not external:
        return baseline
    try:
        library_max = float(row.get("library_max", 0.0))
    except (TypeError, ValueError):
        library_max = 0.0
    if math.isfinite(library_max) and library_max >= float(library_tau):
        return baseline
    baseline_keys = {
        str(candidate.get("candidate_key") or "") for candidate in baseline
    }
    ranked = sorted(
        (
            candidate
            for candidate in external
            if str(candidate.get("candidate_key") or "") not in baseline_keys
            if math.isfinite(float(candidate.get("fragment_score", math.nan)))
        ),
        key=lambda candidate: (
            -float(candidate["fragment_score"]),
            str(candidate.get("candidate_key") or ""),
        ),
    )
    selected = ranked[: max(int(top_k), 0)]
    if placement == "tail":
        return replace_tail_if_supported(
            baseline,
            selected,
            margin=margin,
        )
    if placement != "leader":
        raise ValueError(f"unknown placement: {placement!r}")
    try:
        base_max = float(row.get("base_max_score", 0.0))
        top_external = float(row.get("top_external_score", -1.0))
    except (TypeError, ValueError):
        return baseline
    if not math.isfinite(base_max) or not math.isfinite(top_external):
        return baseline
    if top_external < base_max + float(margin):
        return baseline
    return insert_after_leader(baseline, selected)


def _baseline_candidates(
    order: list[str],
) -> list[dict]:
    output = []
    seen = set()
    for smiles in order:
        key = candidate_metadata(smiles)[0]
        if not key or key in seen:
            continue
        seen.add(key)
        _identity, formula, _mass = candidate_metadata(smiles)
        output.append(
            {
                "candidate_key": str(key),
                "smiles": str(smiles),
                "formula": formula,
            }
        )
    return output


def _library_maxima(candidate_rows: Path) -> dict[str, float]:
    columns = pq.ParquetFile(candidate_rows).schema_arrow.names
    if "library_max" not in columns:
        return {}
    frame = pd.read_parquet(candidate_rows, columns=["query", "library_max"])
    output = {}
    for query, values in frame.groupby("query", sort=False)["library_max"]:
        numeric = pd.to_numeric(values, errors="coerce").fillna(0.0)
        output[str(query)] = float(numeric.max())
    return output


def _rank_of(candidate_keys: list[str], target: str) -> int | None:
    for index, key in enumerate(candidate_keys, start=1):
        if key == target:
            return index
    return None


def _candidate_window(
    pool: pd.DataFrame,
    *,
    neutral_mass: float,
    precursor_mz: float,
    ppm: float,
    base_keys: set[str],
) -> pd.DataFrame:
    masses = pd.to_numeric(pool["mass"], errors="coerce")
    mask = masses.map(
        lambda value: mass_matches_query(
            value,
            neutral_mass,
            precursor_mz,
            ppm=ppm,
        )
    )
    window = pool.loc[mask]
    return window[~window["candidate_key"].astype(str).isin(base_keys)].copy()


def _score_candidates(
    spectrum: dict,
    candidates: list[dict],
    cache: dict,
) -> list[float]:
    if not candidates:
        return []
    scores = score_molecule(
        [spectrum],
        [candidate["smiles"] for candidate in candidates],
        cache=cache,
    )
    output = []
    for value in scores:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            numeric = -1.0
        output.append(numeric if math.isfinite(numeric) else -1.0)
    return output


def build_measurement_rows(
    *,
    frame: pd.DataFrame,
    meta: dict[str, dict],
    truth: dict[str, str],
    baseline: dict[str, list[str]],
    pool: pd.DataFrame,
    library_maxima: dict[str, float],
    ppm: float,
    formula_gate: bool = False,
    formula_source: str = "oracle",
    leader_formula_top_k: int = 1,
) -> list[dict]:
    frame = frame.copy()
    frame["_query_key"] = frame["key14"].astype(str)
    frame = frame.drop_duplicates("_query_key", keep="first").set_index("_query_key")
    fragment_cache: dict = {}
    rows: list[dict] = []
    for index, query_id in enumerate(truth, start=1):
        query_key = str(truth[query_id])
        query = frame.loc[query_key]
        baseline_rows = _baseline_candidates(baseline[query_id])
        base_keys = {candidate["candidate_key"] for candidate in baseline_rows}
        spectrum = _spectrum(query)
        base_scores = _score_candidates(spectrum, baseline_rows, fragment_cache)
        for candidate, score in zip(baseline_rows, base_scores, strict=True):
            candidate["fragment_score"] = score
        base_max = max(base_scores, default=0.0)

        window = _candidate_window(
            pool,
            neutral_mass=float(meta[query_id]["neutral_mass"]),
            precursor_mz=float(query["precursor_mz"]),
            ppm=ppm,
            base_keys=base_keys,
        )
        gate_formulas: list[str] = []
        if formula_gate:
            if "formula" not in pool.columns:
                raise ValueError("formula_gate requires a pool with a 'formula' column")
            gate_formulas = formulas_for_gate(
                query_id=query_id,
                meta=meta,
                baseline=baseline_rows,
                source=formula_source,
                leader_top_k=leader_formula_top_k,
            )
            window = window.loc[
                [
                    any(formula_matches(value, formula) for formula in gate_formulas)
                    for value in window["formula"]
                ]
            ]
        external = window[["candidate_key", "smiles", "mass"]].to_dict("records")
        for candidate in external:
            candidate["candidate_key"] = str(candidate["candidate_key"])
            candidate["smiles"] = str(candidate["smiles"])
        external_scores = _score_candidates(spectrum, external, fragment_cache)
        for candidate, score in zip(external, external_scores, strict=True):
            candidate["fragment_score"] = score
        external = [
            candidate for candidate in external if candidate["fragment_score"] >= 0
        ]
        external.sort(
            key=lambda candidate: (
                -candidate["fragment_score"],
                candidate["candidate_key"],
            )
        )
        all_external_keys = [candidate["candidate_key"] for candidate in external]
        rows.append(
            {
                "query": query_id,
                "truth": query_key,
                "baseline": baseline_rows,
                "external": external[:50],
                "n_external": len(external),
                "library_max": float(library_maxima.get(query_id, 0.0)),
                "base_max_score": float(base_max),
                "base_tail_score": float(base_scores[-1]) if base_scores else -1.0,
                "top_external_score": float(
                    max(
                        (candidate["fragment_score"] for candidate in external),
                        default=-1.0,
                    )
                ),
                "base_rank": _rank_of(
                    [candidate["candidate_key"] for candidate in baseline_rows],
                    query_key,
                ),
                "external_truth_rank": _rank_of(all_external_keys, query_key),
                "gate_formula": gate_formulas[0] if gate_formulas else None,
                "gate_formulas": ";".join(gate_formulas),
                "leader_formula": (
                    str(baseline_rows[0].get("formula") or "")
                    if baseline_rows
                    else None
                ),
            }
        )
        if index % 25 == 0 or index == len(truth):
            print(
                f"[c2external] scored {index}/{len(truth)} queries",
                flush=True,
            )
    return rows


def evaluate_policies(
    rows: list[dict],
    *,
    margins: list[float],
    top_values: list[int],
    n_boot: int,
    seed: int,
    library_tau: float,
    placement: str,
) -> tuple[dict, pd.DataFrame]:
    truth = {row["query"]: row["truth"] for row in rows}
    baseline_orders = {
        row["query"]: [candidate["candidate_key"] for candidate in row["baseline"]]
        for row in rows
    }
    baseline_ranks = [row["base_rank"] for row in rows]
    policies: dict[str, dict] = {}
    diagnostic_rows: list[dict] = []
    for margin in margins:
        for top_k in top_values:
            name = f"top{top_k}_m{margin:g}"
            policy = {
                row["query"]: apply_external_policy(
                    row,
                    margin=margin,
                    top_k=top_k,
                    library_tau=library_tau,
                    placement=placement,
                )
                for row in rows
            }
            ranks = []
            for row in rows:
                query = row["query"]
                ranks.append(
                    _rank_of(
                        [candidate["candidate_key"] for candidate in policy[query]],
                        truth[query],
                    )
                )
            metrics = rank_metrics(
                {
                    query: [candidate["candidate_key"] for candidate in policy[query]]
                    for query in truth
                },
                truth,
            )
            policies[name] = {
                **metrics,
                "paired": summarize_paired_ranks(
                    baseline_ranks=baseline_ranks,
                    variant_ranks=ranks,
                    n_boot=n_boot,
                    seed=seed,
                ),
                "changed_queries": int(
                    sum(
                        baseline_orders[query]
                        != [candidate["candidate_key"] for candidate in policy[query]]
                        for query in truth
                    )
                ),
                "inserted_candidates": int(
                    sum(
                        max(
                            len(policy[query]) - len(baseline_orders[query]),
                            0,
                        )
                        for query in truth
                    )
                ),
                "library_tau": float(library_tau),
                "placement": placement,
            }
            diagnostic_rows.append(
                {
                    "policy": name,
                    "baseline": baseline_ranks,
                    "variant": ranks,
                }
            )
    return policies, pd.DataFrame(diagnostic_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--pool",
        type=Path,
        default=Path("artifacts/c2_pool18m_window_candidates.parquet"),
    )
    parser.add_argument(
        "--truth-rows",
        type=Path,
        default=Path("artifacts/c2_pool18m_missing_truth_rows.parquet"),
    )
    parser.add_argument(
        "--candidate-rows",
        type=Path,
        default=Path("artifacts/c2_ltr_ranker/candidate_rows.parquet"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/c2_external_pool_channel"),
    )
    parser.add_argument("--ppm", type=float, default=10.0)
    parser.add_argument("--library-tau", type=float, default=0.9)
    parser.add_argument(
        "--placement",
        choices=("leader", "tail"),
        default="leader",
    )
    parser.add_argument(
        "--formula-gate",
        action="store_true",
        help="score only external candidates whose neutral formula matches the gate formula",
    )
    parser.add_argument(
        "--formula-source",
        choices=("oracle", "leader"),
        default="oracle",
        help="formula used by --formula-gate; leader is deployable",
    )
    parser.add_argument(
        "--leader-formula-top-k",
        type=int,
        default=1,
        help="number of baseline candidates whose formulas enter the gate",
    )
    parser.add_argument(
        "--margins",
        default="0,0.02,0.05,0.1,0.2",
    )
    parser.add_argument("--top-k", default="1,3,5,9")
    parser.add_argument("--n-boot", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    root = args.root.resolve()
    frame, meta, truth = load_domain(root)
    sources = canonical_sources(load_sources(root))
    glacier = json.loads(
        (root / "artifacts/glall_out/glall_scores.json").read_text(encoding="utf-8")
    )
    _report, ranked, _ = evaluate(sources, meta, truth, glacier)
    base_orders = ranked["tail_safe_glacier_w0.5"]
    info = _candidate_info(root / args.candidate_rows)
    baseline = {}
    for query in truth:
        order, _audit = _apply_mass_source_prior(
            base_orders[query],
            info.get(query, {}),
            center_ppm=-1.5,
            free_ppm=3.0,
            leader_off_ppm=3.0,
            search_ranks=3,
            min_sources=2,
        )
        baseline[query] = order

    pool = pd.read_parquet(args.pool)
    if args.truth_rows.exists():
        extra = pd.read_parquet(args.truth_rows)
        pool = pd.concat([pool, extra], ignore_index=True)
    pool = pool.drop_duplicates("candidate_key", keep="first").reset_index(drop=True)
    library_maxima = _library_maxima(root / args.candidate_rows)
    if warmup():
        print("[c2external] numba fragment scorer active", flush=True)
    rows = build_measurement_rows(
        frame=frame,
        meta=meta,
        truth=truth,
        baseline=baseline,
        pool=pool,
        library_maxima=library_maxima,
        ppm=args.ppm,
        formula_gate=args.formula_gate,
        formula_source=args.formula_source,
        leader_formula_top_k=args.leader_formula_top_k,
    )

    margins = [float(value) for value in args.margins.split(",") if value]
    top_values = [int(value) for value in args.top_k.split(",") if value]
    policies, diagnostic = evaluate_policies(
        rows,
        margins=margins,
        top_values=top_values,
        n_boot=args.n_boot,
        seed=args.seed,
        library_tau=args.library_tau,
        placement=args.placement,
    )
    baseline_metrics = rank_metrics(
        _metric_input(baseline, truth),
        truth,
    )
    external_hits = sum(
        row["external_truth_rank"] is not None and row["external_truth_rank"] <= 25
        for row in rows
    )
    leader_formula_hits = sum(
        formula_matches(row.get("leader_formula"), meta[row["query"]].get("formula"))
        for row in rows
    )
    report = {
        "domain": {"queries": len(rows), "metric": "MRR@25"},
        "config": {
            "ppm": float(args.ppm),
            "library_tau": float(args.library_tau),
            "pool_rows": len(pool),
            "formula_gate": bool(args.formula_gate),
            "formula_source": args.formula_source if args.formula_gate else None,
            "leader_formula_top_k": (
                int(args.leader_formula_top_k) if args.formula_gate else None
            ),
            "placement": args.placement,
            "baseline": "tail_safe_glacier_w0.5 + mass_prior_3ppm",
        },
        "baseline": baseline_metrics,
        "external_truth_in_top25": int(external_hits),
        "formula_diagnostics": {
            "leader_formula_matches_truth": int(leader_formula_hits),
            "queries": len(rows),
            "gate_formula_missing": int(
                sum(args.formula_gate and not row.get("gate_formula") for row in rows)
            ),
        },
        "policies": policies,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {
                "query": row["query"],
                "truth": row["truth"],
                "base_rank": row["base_rank"],
                "external_truth_rank": row["external_truth_rank"],
                "n_external": row["n_external"],
                "library_max": row["library_max"],
                "base_max_score": row["base_max_score"],
                "top_external_score": row["top_external_score"],
                "gate_formula": row["gate_formula"],
                "gate_formulas": row["gate_formulas"],
                "leader_formula": row["leader_formula"],
            }
            for row in rows
        ]
    ).to_csv(args.out / "per_query.csv", index=False)
    diagnostic.to_json(
        args.out / "policies.json",
        orient="records",
        force_ascii=False,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
