"""Stress-test external structure insertion on a frozen Class-3 query split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_c3_external_fragment_channel import (  # noqa: E402
    _mass_match,
    _metrics,
    _rank_of,
    _spectrum,
    evaluate_policy,
    load_external_candidates,
)
from src.casmi.frag_rescore import score_molecule  # noqa: E402


def load_candidate_report_rows(
    report: dict,
    *,
    candidate_field: str,
) -> list[dict]:
    """Normalize a frozen generator report into baseline candidate lists."""
    output: list[dict] = []
    for index, row in enumerate(report.get("rows", [])):
        molecule_id = str(
            row.get("key")
            or row.get("molecule_id")
            or f"query{index:03d}"
        )
        target = str(
            row.get("metric_key")
            or row.get("key14")
            or molecule_id
        )
        candidates: list[dict] = []
        seen: set[str] = set()
        for candidate in row.get(candidate_field, []) or []:
            key = str(candidate.get("key") or candidate.get("candidate_key") or "")
            smiles = str(candidate.get("smiles") or "")
            if not key or not smiles or key in seen:
                continue
            seen.add(key)
            candidates.append(
                {
                    "candidate_key": key,
                    "smiles": smiles,
                    "formula": str(candidate.get("formula") or ""),
                }
            )
        output.append(
            {
                "molecule_id": molecule_id,
                "target": target,
                "candidates": candidates,
                "library_max": 0.0,
            }
        )
    if not output:
        raise ValueError("candidate report contains no rows")
    return output


def summarize_paired_ranks(
    *,
    baseline_ranks: list[int | None],
    variant_ranks: list[int | None],
    n_boot: int = 20_000,
    seed: int = 2026,
) -> dict:
    """Return paired MRR statistics for two rank vectors over the same keys."""
    if len(baseline_ranks) != len(variant_ranks):
        raise ValueError("rank vectors must have the same length")
    if not baseline_ranks:
        raise ValueError("rank vectors must not be empty")
    baseline_rr = np.asarray(
        [
            1.0 / rank if rank is not None and rank <= 25 else 0.0
            for rank in baseline_ranks
        ],
        dtype=np.float64,
    )
    variant_rr = np.asarray(
        [
            1.0 / rank if rank is not None and rank <= 25 else 0.0
            for rank in variant_ranks
        ],
        dtype=np.float64,
    )
    delta = variant_rr - baseline_rr
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0,
        len(delta),
        size=(int(n_boot), len(delta)),
    )
    samples = delta[indices].mean(axis=1)
    return {
        "baseline_mrr": float(baseline_rr.mean()),
        "variant_mrr": float(variant_rr.mean()),
        "delta": float(delta.mean()),
        "lo": float(np.quantile(samples, 0.025)),
        "hi": float(np.quantile(samples, 0.975)),
        "p_better": float((samples > 0).mean()),
        "better": int((delta > 0).sum()),
        "worse": int((delta < 0).sum()),
    }


def load_aligned_queries(
    path: Path,
    keys: list[str],
) -> pd.DataFrame:
    """Load one aligned spectrum per requested query key."""
    frame = pd.read_parquet(path)
    key_column = next(
        (
            column
            for column in ("key", "key14", "inchikey14")
            if column in frame.columns
        ),
        None,
    )
    if key_column is None:
        raise ValueError("query table needs key, key14, or inchikey14")
    frame = frame.assign(_query_key=frame[key_column].astype(str))
    frame = frame.drop_duplicates("_query_key", keep="first")
    frame = frame.set_index("_query_key")
    missing = [key for key in keys if key not in frame.index]
    if missing:
        raise ValueError(
            f"query table misses {len(missing)} keys: {missing[:3]}"
        )
    return frame.loc[keys].reset_index(drop=False)


def build_stress_rows(
    candidates: list[dict],
    queries: pd.DataFrame,
    external: pd.DataFrame,
    *,
    ppm: float,
) -> list[dict]:
    """Score frozen and mass-matched external candidates for every query."""
    query_by_key = queries.set_index("_query_key", drop=False)
    fragment_cache: dict = {}
    rows: list[dict] = []
    for item in candidates:
        molecule_id = str(item["molecule_id"])
        if molecule_id not in query_by_key.index:
            raise ValueError(f"missing query spectrum for {molecule_id}")
        query = query_by_key.loc[molecule_id]
        baseline = list(item["candidates"])
        base_keys = {
            str(candidate["candidate_key"]) for candidate in baseline
        }
        neutral_mass = float(query["neutral_mass"])
        precursor_mz = float(query["precursor_mz"])
        window = external.loc[
            external["mass"].map(
                lambda value: _mass_match(
                    float(value),
                    neutral_mass,
                    precursor_mz,
                    ppm,
                )
            )
        ]
        window = window[
            ~window["candidate_key"].astype(str).isin(base_keys)
        ]
        spectrum = _spectrum(query)
        baseline_scores = score_molecule(
            [spectrum],
            [candidate["smiles"] for candidate in baseline],
            cache=fragment_cache,
        )
        base_max = max(
            (
                float(score)
                for score in baseline_scores
                if score is not None and np.isfinite(float(score))
            ),
            default=0.0,
        )
        external_rows: list[dict] = []
        if len(window):
            external_scores = score_molecule(
                [spectrum],
                window["smiles"].astype(str).tolist(),
                cache=fragment_cache,
            )
            for candidate, score in zip(
                window.to_dict("records"),
                external_scores,
                strict=True,
            ):
                if score is None or not np.isfinite(float(score)):
                    continue
                external_rows.append(
                    {
                        **candidate,
                        "fragment_score": float(score),
                    }
                )
        rows.append(
            {
                **item,
                "source_key": str(item["target"]),
                "baseline": baseline,
                "external": external_rows,
                "base_max_score": float(base_max),
                "top_external_score": float(
                    max(
                        (
                            candidate["fragment_score"]
                            for candidate in external_rows
                        ),
                        default=-1.0,
                    )
                ),
                "base_rank": _rank_of(
                    [
                        candidate["candidate_key"]
                        for candidate in baseline
                    ],
                    str(item["target"]),
                ),
            }
        )
    return rows


def evaluate_stress_policies(
    rows: list[dict],
    *,
    margins: list[float],
    top_values: list[int],
    n_boot: int,
    seed: int,
) -> tuple[dict, list[dict]]:
    """Evaluate insertion policies with paired rank statistics."""
    truth = {
        row["molecule_id"]: row["source_key"]
        for row in rows
    }
    baseline_ranks = [
        row["base_rank"]
        for row in rows
    ]
    policies: dict[str, dict] = {}
    audit_rows: list[dict] = []
    for margin in margins:
        for top_k in top_values:
            policy, audit = evaluate_policy(
                rows,
                margin=margin,
                top_k=top_k,
                novel_formula_only=False,
                lib_tau=0.9,
            )
            ranks = [
                _rank_of(
                    [
                        candidate["candidate_key"]
                        for candidate in policy[molecule_id]
                    ],
                    truth[molecule_id],
                )
                for molecule_id in truth
            ]
            name = f"top{top_k}_m{margin:g}"
            policies[name] = {
                **_metrics(ranks),
                **audit,
                "paired": summarize_paired_ranks(
                    baseline_ranks=baseline_ranks,
                    variant_ranks=ranks,
                    n_boot=n_boot,
                    seed=seed,
                ),
            }
            audit_rows.append(
                {
                    "policy": name,
                    "baseline": baseline_ranks,
                    "variant": ranks,
                }
            )
    return {
        "queries": len(rows),
        "baseline": _metrics(baseline_ranks),
        "policies": policies,
        "audits": audit_rows,
    }, audit_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate-report",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--candidate-field",
        default="generated_top25",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
    )
    parser.add_argument("--ppm", type=float, default=10.0)
    parser.add_argument(
        "--margins",
        default="0,0.02,0.05,0.1",
    )
    parser.add_argument(
        "--top-k",
        default="1,3,5,9",
    )
    parser.add_argument("--n-boot", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    report = json.loads(
        args.candidate_report.read_text(encoding="utf-8")
    )
    candidates = load_candidate_report_rows(
        report,
        candidate_field=args.candidate_field,
    )
    queries = load_aligned_queries(
        args.queries,
        [item["molecule_id"] for item in candidates],
    )
    external = load_external_candidates(
        args.root.resolve(),
        include_massbank=True,
    )
    rows = build_stress_rows(
        candidates,
        queries,
        external,
        ppm=args.ppm,
    )
    margins = [
        float(value)
        for value in args.margins.split(",")
        if value
    ]
    top_values = [
        int(value)
        for value in args.top_k.split(",")
        if value
    ]
    result, _ = evaluate_stress_policies(
        rows,
        margins=margins,
        top_values=top_values,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    output = {
        "candidate_report": str(args.candidate_report),
        "candidate_field": args.candidate_field,
        "queries": str(args.queries),
        "ppm": float(args.ppm),
        "external_pool_keys": int(len(external)),
        "baseline": result["baseline"],
        "policies": result["policies"],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(
        json.dumps(output, indent=2) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {
                "molecule_id": row["molecule_id"],
                "target": row["source_key"],
                "base_rank": row["base_rank"],
                "n_external": len(row["external"]),
                "base_max_score": row["base_max_score"],
                "top_external_score": row["top_external_score"],
            }
            for row in rows
        ]
    ).to_csv(args.out / "per_query_inputs.csv", index=False)
    print(json.dumps(output["baseline"], indent=2))
    if result["policies"]:
        name, policy = max(
            result["policies"].items(),
            key=lambda item: item[1]["mrr@25"],
        )
        print(json.dumps({name: policy}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
