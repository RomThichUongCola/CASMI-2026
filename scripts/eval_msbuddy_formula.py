"""Evaluate msbuddy molecular-formula ranking from precursor m/z and MS/MS.

The evaluator deliberately never reads ``neutral_mass``. Precursor m/z and the
declared adduct are the only mass inputs available to msbuddy; ``formula`` is
used after annotation solely to score the truth rank.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUERIES = {
    "proxy": ROOT / "artifacts/class3_proxy.parquet",
    "massbank_split_a": ROOT / "artifacts/massbank_class3_holdout.parquet",
    "massbank_split_b": ROOT / "artifacts/massbank_class3_holdout2.parquet",
    "timstof_seed0": ROOT / "artifacts/fp_decoder_100k_v1/timstof_seed0.parquet",
    "timstof_seed1": ROOT / "artifacts/fp_decoder_100k_v1/timstof_seed1.parquet",
    "test": ROOT / "data/raw/test.parquet",
}


def infer_adduct_charge(adduct: str) -> int:
    """Return the signed charge encoded by an adduct such as ``[M+CH3COO]-``."""
    match = re.search(r"(\d*)([+-])\s*$", str(adduct).strip())
    if match is None:
        raise ValueError(f"adduct has no trailing charge: {adduct!r}")
    magnitude = int(match.group(1) or "1")
    return magnitude if match.group(2) == "+" else -magnitude


def load_query_records(
    path: Path,
    dataset: str,
    *,
    limit: int | None = None,
) -> list[dict]:
    """Load either the Class-3 proxy or a compact timsTOF query table."""
    frame = pd.read_parquet(path)
    if dataset == "proxy" or dataset.startswith("massbank_"):
        mz_column = "ms2_mzs"
        intensity_column = "ms2_it"
        key_column = "key14"
    elif dataset.startswith("timstof"):
        mz_column = "mz"
        intensity_column = "intensity"
        key_column = "key14"
    elif dataset == "test":
        mz_column = "ms2_mzs"
        intensity_column = "ms2_normalized_intensities"
        key_column = "molecule_id"
    else:
        raise ValueError(f"unsupported dataset: {dataset!r}")

    required = {
        mz_column,
        intensity_column,
        key_column,
        "precursor_mz",
        "adduct",
    }
    if dataset != "test":
        required.add("formula")
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    if limit is not None:
        frame = frame.head(max(int(limit), 0)).copy()

    records = []
    for index, row in enumerate(frame.itertuples(index=False)):
        mz = np.asarray(getattr(row, mz_column), dtype=np.float64)
        intensity = np.asarray(getattr(row, intensity_column), dtype=np.float64)
        valid = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
        mz = mz[valid]
        intensity = intensity[valid]
        precursor_mz = float(getattr(row, "precursor_mz"))
        adduct = str(getattr(row, "adduct"))
        if not math.isfinite(precursor_mz) or precursor_mz <= 0:
            raise ValueError(f"row {index} has invalid precursor_mz={precursor_mz!r}")
        if not len(mz):
            raise ValueError(f"row {index} has no positive MS/MS peaks")
        truth_formula = (
            None
            if dataset == "test"
            else str(getattr(row, "formula")).strip()
        )
        records.append(
            {
                "query_id": f"{dataset}-{index:03d}",
                "source_key": str(getattr(row, key_column)),
                "truth_formula": truth_formula,
                "precursor_mz": precursor_mz,
                "adduct": adduct,
                "charge": infer_adduct_charge(adduct),
                "mz": mz,
                "intensity": intensity,
            }
        )
    if not records:
        raise ValueError(f"{path} contains no evaluable query rows")
    return records


def _mlflow_value(candidate, name: str):
    value = getattr(candidate, name, None)
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def annotate_with_msbuddy(
    records: list[dict],
    *,
    data_dir: Path,
    candidate_ppm: float,
    ms2_ppm: float,
    instrument: str | None,
    halogen: bool,
    batch_size: int,
) -> list[dict]:
    """Run full msbuddy formula annotation and return every ranked candidate."""
    from msbuddy import (
        Msbuddy,
        MsbuddyConfig,
        MetaFeature,
        Spectrum,
        formula_to_string,
    )

    meta_features = [
        MetaFeature(
            identifier=record["query_id"],
            mz=float(record["precursor_mz"]),
            charge=int(record["charge"]),
            adduct=str(record["adduct"]),
            ms2=Spectrum(record["mz"], record["intensity"]),
        )
        for record in records
    ]
    config = MsbuddyConfig(
        data_dir=str(data_dir),
        ms_instr=instrument,
        ppm=True,
        ms1_tol=float(candidate_ppm),
        ms2_tol=float(ms2_ppm),
        halogen=bool(halogen),
        parallel=False,
        batch_size=max(int(batch_size), 1),
        n_cpu=1,
    )
    engine = Msbuddy(config)
    engine.add_data(meta_features)
    engine.annotate_formula()
    if len(engine.data) != len(records):
        raise RuntimeError(
            f"msbuddy returned {len(engine.data)} rows for {len(records)} queries"
        )

    annotated = []
    for record, feature in zip(records, engine.data, strict=True):
        candidates = []
        for rank, candidate in enumerate(feature.candidate_formula_list or [], start=1):
            candidates.append(
                {
                    "rank": rank,
                    "formula": str(formula_to_string(candidate.formula.composition)),
                    "estimated_prob": _mlflow_value(candidate, "estimated_prob"),
                    "normalized_estimated_prob": _mlflow_value(
                        candidate, "normed_estimated_prob"
                    ),
                    "estimated_fdr": _mlflow_value(candidate, "estimated_fdr"),
                    "mz_error": _mlflow_value(candidate, "mz_error"),
                    "ms2_explained_intensity": _mlflow_value(
                        candidate, "exp_ms2_sum_int"
                    ),
                    "db_existed": bool(getattr(candidate, "db_existed", False)),
                }
            )
        annotated.append(dict(record, candidates=candidates))
    return annotated


def _formula_rank(candidates: list[dict], truth_formula: str) -> int | None:
    target = str(truth_formula).replace(" ", "")
    for candidate in candidates:
        if str(candidate["formula"]).replace(" ", "") == target:
            return int(candidate["rank"])
    return None


def summarize_annotations(
    annotated: list[dict],
    *,
    top_k: int = 25,
) -> tuple[dict, pd.DataFrame]:
    """Score formula coverage and rank without using structure candidates."""
    rows = []
    for record in annotated:
        candidates = list(record.get("candidates") or [])
        truth_rank = _formula_rank(candidates, record["truth_formula"])
        rows.append(
            {
                "query_id": record["query_id"],
                "source_key": record["source_key"],
                "truth_formula": record["truth_formula"],
                "n_candidates": len(candidates),
                "truth_rank": truth_rank,
                "top1": int(truth_rank == 1),
                f"top{top_k}": int(truth_rank is not None and truth_rank <= top_k),
                "rr": (
                    float(1.0 / truth_rank)
                    if truth_rank is not None and truth_rank <= top_k
                    else 0.0
                ),
                "formula_candidates": ";".join(
                    candidate["formula"] for candidate in candidates
                ),
            }
        )
    per_query = pd.DataFrame(rows)
    if per_query.empty:
        raise ValueError("cannot summarize an empty annotation set")

    ranks = per_query["truth_rank"]
    observed = ranks.dropna()
    n_queries = len(per_query)
    rank_counts = {
        str(rank): int((observed == rank).sum())
        for rank in range(1, top_k + 1)
        if int((observed == rank).sum())
    }
    summary = {
        "queries": n_queries,
        "formula_coverage": float(observed.size / n_queries),
        "top1": float((observed == 1).sum() / n_queries),
        "top3": float((observed <= 3).sum() / n_queries),
        "top5": float((observed <= 5).sum() / n_queries),
        "top10": float((observed <= 10).sum() / n_queries),
        f"top{top_k}": float(
            ((observed.notna()) & (observed <= top_k)).sum() / n_queries
        ),
        f"mrr@{top_k}": float(per_query["rr"].mean()),
        "median_truth_rank": (
            float(observed.median()) if not observed.empty else None
        ),
        "median_candidates": float(per_query["n_candidates"].median()),
        "max_candidates": int(per_query["n_candidates"].max()),
        "rank_counts": rank_counts,
    }
    return summary, per_query


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=sorted(DEFAULT_QUERIES),
        required=True,
    )
    parser.add_argument("--queries", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--candidate-ppm", type=float, default=10.0)
    parser.add_argument("--ms2-ppm", type=float, default=10.0)
    parser.add_argument(
        "--instrument",
        default=None,
        help="msbuddy instrument profile: qtof, orbitrap, fticr, or omitted",
    )
    parser.add_argument(
        "--halogen",
        action="store_true",
        help="include F/Cl/Br/I formula candidates",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    query_path = args.queries or DEFAULT_QUERIES[args.dataset]
    records = load_query_records(query_path, args.dataset, limit=args.limit)
    annotated = annotate_with_msbuddy(
        records,
        data_dir=args.data_dir,
        candidate_ppm=args.candidate_ppm,
        ms2_ppm=args.ms2_ppm,
        instrument=args.instrument,
        halogen=args.halogen,
        batch_size=args.batch_size,
    )
    summary, per_query = summarize_annotations(annotated)
    summary.update(
        {
            "dataset": args.dataset,
            "queries_path": str(query_path),
            "candidate_ppm": float(args.candidate_ppm),
            "ms2_ppm": float(args.ms2_ppm),
            "instrument": args.instrument,
            "halogen": bool(args.halogen),
            "uses_neutral_mass": False,
        }
    )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    per_query.to_csv(args.out / "per_query.csv", index=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
