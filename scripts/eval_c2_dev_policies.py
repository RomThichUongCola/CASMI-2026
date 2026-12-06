"""Evaluate Class-2 ranking policies on the leakage-controlled timsTOF dev set.

Reads the honest candidate table written by ``build_c2_timstof_dev.py`` plus a
predicted-fingerprint probability matrix from ``probe_c2_fp_dev.py``, and scores
several deployable policies with a paired bootstrap against the best baseline.

The fingerprint model must have been trained with every dev key excluded
(``--holdout-query``), otherwise ``fp_tanimoto`` is a leak, not a feature.

Usage:
    .venv/bin/python scripts/eval_c2_dev_policies.py \
        --candidates artifacts/c2_timstof_dev500/candidates.parquet \
        --pred-probs artifacts/c2_fpds/pred_probs_big.npy \
        --out artifacts/c2_dev_policies.json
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

from src.casmi.candidate_ranking import rank_metrics  # noqa: E402

TANIMOTO_NOTE = (
    "soft Tanimoto between the predicted bit probabilities and the candidate's "
    "binary Morgan fingerprint"
)


def assign_fingerprint_similarity(
    candidates: pd.DataFrame,
    prob: np.ndarray,
    candidate_fp: np.ndarray,
    row_index: np.ndarray,
) -> pd.Series:
    queries = list(dict.fromkeys(candidates["query"].astype(str)))
    position = {key: index for index, key in enumerate(queries)}
    query_rows = candidates["query"].astype(str).map(position).to_numpy()
    predicted = prob[query_rows].astype(np.float32)
    target = candidate_fp[row_index].astype(np.float32)
    intersection = (predicted * target).sum(axis=1)
    denominator = (predicted + target).sum(axis=1) - intersection
    return pd.Series(
        np.where(denominator > 0, intersection / np.maximum(denominator, 1e-9), 0.0),
        index=candidates.index,
    )


def zscore(values: np.ndarray) -> np.ndarray:
    return (values - values.mean()) / (values.std() + 1e-9)


POLICIES = (
    "ppm",
    "formula_ppm",
    "fp_tan",
    "formula_fp",
    "blend_fp",
    "formula_blend_fp",
)


def order(frame: pd.DataFrame, policy: str) -> list[str]:
    frame = frame.assign(
        _ppm=-zscore(frame["abs_ppm"].to_numpy(dtype=float)),
        _fp=zscore(frame["fp_tanimoto"].to_numpy(dtype=float)),
    )
    if policy == "ppm":
        ordered = frame.sort_values("abs_ppm", ascending=True)
    elif policy == "formula_ppm":
        ordered = frame.sort_values(
            ["formula_match", "abs_ppm"], ascending=[False, True]
        )
    elif policy == "fp_tan":
        ordered = frame.sort_values("fp_tanimoto", ascending=False)
    elif policy == "formula_fp":
        ordered = frame.sort_values(
            ["formula_match", "fp_tanimoto", "abs_ppm"], ascending=[False, False, True]
        )
    elif policy == "blend_fp":
        ordered = frame.assign(_s=frame["_ppm"] + frame["_fp"]).sort_values(
            ["_s", "abs_ppm"], ascending=[False, True]
        )
    elif policy == "formula_blend_fp":
        ordered = frame.assign(_s=frame["_ppm"] + frame["_fp"]).sort_values(
            ["formula_match", "_s", "abs_ppm"], ascending=[False, False, True]
        )
    else:
        raise ValueError(f"unknown policy {policy}")
    return ordered["candidate_key"].astype(str).tolist()


def reciprocal_rank_vector(
    lists: dict[str, list[str]], truth: dict[str, str], cutoff: int = 25
) -> np.ndarray:
    out = []
    for query, ordered in lists.items():
        answer = truth[query]
        try:
            rank = ordered.index(answer) + 1
        except ValueError:
            rank = None
        out.append(1.0 / rank if rank and rank <= cutoff else 0.0)
    return np.asarray(out)


def paired_bootstrap(
    baseline: np.ndarray, variant: np.ndarray, *, draws: int = 4000, seed: int = 0
) -> dict:
    delta = variant - baseline
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(draws, len(delta)))
    means = delta[indices].mean(axis=1)
    return {
        "delta": float(delta.mean()),
        "lo": float(np.quantile(means, 0.025)),
        "hi": float(np.quantile(means, 0.975)),
        "p_better": float((means > 0).mean()),
        "better": int((delta > 0).sum()),
        "worse": int((delta < 0).sum()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--pred-probs", required=True, type=Path)
    parser.add_argument(
        "--candidate-fp", type=Path, default=Path("artifacts/c2_fpds/candidate_fp.npz")
    )
    parser.add_argument(
        "--row-index",
        type=Path,
        default=Path("artifacts/c2_fpds/candidate_row_index.npy"),
    )
    parser.add_argument("--reference", default="formula_ppm")
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/c2_dev_policies.json")
    )
    parser.add_argument("--draws", type=int, default=4000)
    args = parser.parse_args()

    candidates = pd.read_parquet(args.candidates)
    prob = np.load(args.pred_probs)
    candidate_fp = np.load(args.candidate_fp)["fp"]
    row_index = np.load(args.row_index)
    if len(row_index) != len(candidates):
        raise ValueError(
            f"row index length {len(row_index)} != candidate rows {len(candidates)}"
        )
    candidates = candidates.assign(
        fp_tanimoto=assign_fingerprint_similarity(
            candidates, prob, candidate_fp, row_index
        )
    )

    truth = {query: query for query in candidates["query"].astype(str).unique()}
    grouped = list(candidates.groupby("query", sort=False))
    lists = {policy: {q: order(g, policy) for q, g in grouped} for policy in POLICIES}
    metrics = {
        policy: rank_metrics(lists[policy], truth, cutoff=25) for policy in POLICIES
    }
    vectors = {
        policy: reciprocal_rank_vector(lists[policy], truth) for policy in POLICIES
    }

    reference = args.reference
    paired = {
        policy: paired_bootstrap(vectors[reference], vectors[policy], draws=args.draws)
        for policy in POLICIES
        if policy != reference
    }

    print(f"reference = {reference} (MRR {metrics[reference]['mrr']:.4f})")
    for policy in POLICIES:
        m = metrics[policy]
        line = f"{policy:18s} MRR {m['mrr']:.4f}  top1 {m['top1']:.3f}  cov {m['coverage']:.3f}"
        if policy in paired:
            p = paired[policy]
            line += (
                f"  delta {p['delta']:+.4f} CI [{p['lo']:+.4f}, {p['hi']:+.4f}]"
                f" {p['better']}/{p['worse']}"
            )
        print(line)

    report = {
        "candidates": str(args.candidates),
        "pred_probs": str(args.pred_probs),
        "fp_tanimoto_definition": TANIMOTO_NOTE,
        "queries": int(len(truth)),
        "reference": reference,
        "metrics": metrics,
        "paired": paired,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
