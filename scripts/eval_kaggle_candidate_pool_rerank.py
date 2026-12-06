"""Evaluate candidate-only Kaggle pools with the existing fingerprint reranker.

The external pools have no spectra. They are inserted as candidate structures
inside the msbuddy formula window, then the frozen evidence list is reranked
with an existing spectrum-to-fingerprint checkpoint. This is a downstream
compatibility check, not a training run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .eval_c3_fingerprint_rerank import (
        _rank_metrics,
        candidate_fingerprints,
        predicted_query_fingerprints,
        rerank,
    )
    from .eval_formula_library_coverage import canonical_formula
except ImportError:
    from eval_c3_fingerprint_rerank import (
        _rank_metrics,
        candidate_fingerprints,
        predicted_query_fingerprints,
        rerank,
    )
    from eval_formula_library_coverage import canonical_formula


POOLS = (
    (
        "coconut",
        "artifacts/datasets/kaggle/coconut_candidates/coconut_structures.parquet",
        "key",
        "exact_mass",
        "formula",
    ),
    (
        "pubchemlite",
        "artifacts/datasets/kaggle/pubchemlite_candidates/pubchemlite_structures.parquet",
        "key",
        "exact_mass",
        "formula",
    ),
    (
        "lotus",
        "artifacts/datasets/kaggle/lotus_candidates/candidates_lotus.parquet",
        "inchikey14",
        "monoisotopic_mass",
        "formula",
    ),
)


def load_external_candidates() -> pd.DataFrame:
    frames = []
    for source, path, key_column, mass_column, formula_column in POOLS:
        frame = pd.read_parquet(
            path,
            columns=[key_column, mass_column, formula_column, "smiles"],
        ).rename(
            columns={
                key_column: "candidate_key",
                mass_column: "mass",
                formula_column: "formula",
            }
        )
        frame["candidate_key"] = frame["candidate_key"].astype(str)
        frame["mass"] = pd.to_numeric(frame["mass"], errors="coerce")
        frame["formula"] = frame["formula"].astype(str)
        frame["smiles"] = frame["smiles"].astype(str)
        frame["source"] = source
        frame = frame[
            frame["mass"].notna()
            & (frame["mass"] > 0)
            & (frame["smiles"].str.len() > 0)
        ]
        frames.append(frame[["candidate_key", "mass", "formula", "smiles", "source"]])
    return (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates("candidate_key", keep="first")
        .reset_index(drop=True)
    )


def build_merged_evidence(
    proxy: pd.DataFrame,
    evidence: pd.DataFrame,
    external: pd.DataFrame,
    formulas: pd.DataFrame,
    *,
    ppm: float,
    formula_depth: int,
) -> tuple[pd.DataFrame, list[dict]]:
    baseline = evidence[
        ["molecule_id", "candidate_key", "smiles", "baseline_rank"]
    ].copy()
    baseline["molecule_id"] = baseline["molecule_id"].astype(str)
    baseline["candidate_key"] = baseline["candidate_key"].astype(str)
    baseline["smiles"] = baseline["smiles"].astype(str)
    baseline["baseline_rank"] = baseline["baseline_rank"].astype(int)

    rows: list[dict] = []
    for index, query in proxy.iterrows():
        molecule_id = f"c3p{index:03d}"
        formula_text = str(formulas.iloc[index]["formula_candidates"] or "")
        allowed = {
            canonical_formula(value)
            for value in formula_text.split(";")[:formula_depth]
            if value
        }
        mass = float(query["neutral_mass"])
        tolerance = mass * float(ppm) * 1e-6
        subset = external[
            np.abs(external["mass"].astype(float) - mass) <= tolerance
        ].copy()
        subset = subset[subset["formula"].map(canonical_formula).isin(allowed)]
        existing = set(
            baseline.loc[baseline["molecule_id"] == molecule_id, "candidate_key"]
        )
        subset = subset[~subset["candidate_key"].isin(existing)]
        for rank, row in enumerate(subset.itertuples(index=False), start=26):
            rows.append(
                {
                    "molecule_id": molecule_id,
                    "candidate_key": str(row.candidate_key),
                    "smiles": str(row.smiles),
                    "baseline_rank": rank,
                    "source": str(row.source),
                }
            )

    merged = pd.concat([baseline, pd.DataFrame(rows)], ignore_index=True)
    merged = merged[merged["smiles"].astype(str).str.len() > 0].copy()
    return merged, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--proxy",
        type=Path,
        default=Path("artifacts/class3_proxy.parquet"),
    )
    parser.add_argument(
        "--evidence",
        type=Path,
        default=Path("artifacts/c3export_out/frozen_candidate_evidence.parquet"),
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=Path("artifacts/class3_proxy_dreams.npy"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/spectrum_fp_massbank_splitAB_v1/best.pt"),
    )
    parser.add_argument(
        "--formulas",
        type=Path,
        default=Path("artifacts/msbuddy_formula/proxy_5ppm_halogen/per_query.csv"),
    )
    parser.add_argument("--ppm", type=float, default=10.0)
    parser.add_argument("--formula-depth", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/kaggle_research/kaggle_candidate_pool_rerank.json"),
    )
    args = parser.parse_args()

    proxy = pd.read_parquet(args.proxy).reset_index(drop=True)
    evidence = pd.read_parquet(args.evidence).reset_index(drop=True)
    formulas = pd.read_csv(args.formulas).reset_index(drop=True)
    external = load_external_candidates()
    merged, added = build_merged_evidence(
        proxy,
        evidence,
        external,
        formulas,
        ppm=args.ppm,
        formula_depth=args.formula_depth,
    )
    truth = {
        f"c3p{index:03d}": str(key)
        for index, key in enumerate(proxy["key14"].astype(str))
    }
    baseline = evidence.copy()
    baseline["rerank_rank"] = baseline["baseline_rank"].astype(int)
    baseline_metrics = _rank_metrics(baseline, truth, "rerank_rank")
    query_bits = predicted_query_fingerprints(
        proxy,
        args.embeddings,
        args.checkpoint,
        thresholds=[0.3, 0.4, 0.5],
        device=args.device,
    )
    candidate_bits = candidate_fingerprints(merged, fp_bits=2048)
    variants = {}
    for threshold in (0.3, 0.4, 0.5):
        reranked = rerank(
            merged,
            {
                molecule_id: values[threshold]
                for molecule_id, values in query_bits.items()
            },
            candidate_bits,
            protect_leader=False,
        )
        variants[str(threshold)] = _rank_metrics(
            reranked,
            truth,
            "rerank_rank",
        )

    truth_keys = set(truth.values())
    new_external_keys = {str(row["candidate_key"]) for row in added}
    raw_external_identity_hits = 0
    for query in proxy.itertuples(index=False):
        mass = float(query.neutral_mass)
        tolerance = mass * float(args.ppm) * 1e-6
        window = external[
            np.abs(external["mass"].astype(float) - mass) <= tolerance
        ]
        if str(query.key14) in set(window["candidate_key"].astype(str)):
            raw_external_identity_hits += 1
    result = {
        "proxy": str(args.proxy),
        "evidence": str(args.evidence),
        "checkpoint": str(args.checkpoint),
        "embeddings": str(args.embeddings),
        "ppm": float(args.ppm),
        "formula_depth": int(args.formula_depth),
        "external_candidates_added": int(len(added)),
        "queries_with_external_candidates": int(
            len({str(row["molecule_id"]) for row in added})
        ),
        "baseline_identity_hits": int(
            sum(
                item["rank"] is not None and item["rank"] <= 25
                for item in baseline_metrics["per_query"]
            )
        ),
        "raw_external_identity_hits": int(raw_external_identity_hits),
        "new_external_identity_hits": int(len(new_external_keys & truth_keys)),
        "baseline": {
            key: value
            for key, value in baseline_metrics.items()
            if key != "per_query"
        },
        "variants": {
            key: {
                name: value
                for name, value in metrics.items()
                if name != "per_query"
            }
            for key, metrics in variants.items()
        },
        "decision": (
            "reject candidate-only pool integration for this fingerprint "
            "checkpoint; it did not preserve proxy coverage"
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
