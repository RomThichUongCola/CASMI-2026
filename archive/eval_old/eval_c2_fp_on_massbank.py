"""Does an honestly trained fingerprint scorer add on top of a strong Class-2 list?

The timsTOF dev set answered "does fp_tanimoto rank candidates" against a weak
baseline (mass window only, top-1 5%). The pipeline's own Class-2 baseline is
much stronger: 0.4509 MRR@25 and 34% top-1 on the fixed 248-query MassBank
domain. A scorer that only recovers what the pipeline already does would look
positive on the dev set and useless here.

This script trains nothing. It takes predicted fingerprint probabilities for the
248 queries (from a model trained with every one of those keys excluded) and
measures the marginal MRR of adding ``fp_tanimoto`` to:

  * the base list ordered by ``rrf_score``;
  * the selected tail-safe GLACIER rule (protect rank 1).

Usage:
    .venv/bin/python scripts/eval_c2_fp_on_massbank.py \
        --pred-probs artifacts/c2_fpds/massbank_pred_probs.npy \
        --out artifacts/c2_fpds/massbank_fp_marginal.json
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

WEIGHTS = (0.25, 0.5, 1.0)


def zscore(values: np.ndarray) -> np.ndarray:
    return (values - values.mean()) / (values.std() + 1e-9)


def morgan_fingerprints(
    smiles: list[str], *, bits: int = 2048, radius: int = 2
) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
    output = np.zeros((len(smiles), bits), dtype=np.uint8)
    for row, text in enumerate(smiles):
        molecule = Chem.MolFromSmiles(str(text))
        if molecule is not None:
            output[row] = generator.GetFingerprintAsNumPy(molecule)
    return output


def tanimoto_to_probabilities(
    prob: np.ndarray,
    query_index: np.ndarray,
    candidate_fp: np.ndarray,
) -> np.ndarray:
    predicted = prob[query_index].astype(np.float32)
    target = candidate_fp.astype(np.float32)
    intersection = (predicted * target).sum(axis=1)
    denominator = (predicted + target).sum(axis=1) - intersection
    return np.where(denominator > 0, intersection / np.maximum(denominator, 1e-9), 0.0)


def order_with_score(frame: pd.DataFrame, score: np.ndarray) -> list[str]:
    ordered = frame.assign(_score=score).sort_values(
        ["_score", "abs_ppm"] if "abs_ppm" in frame.columns else ["_score"],
        ascending=[False, True] if "abs_ppm" in frame.columns else [False],
    )
    return ordered["identity"].astype(str).tolist()


def rank_metrics_for(
    lists: dict[str, list[str]], truth: dict[str, str], cutoff: int = 25
) -> dict:
    return rank_metrics(lists, truth, cutoff=cutoff)


def reciprocal_rank_vector(
    lists: dict[str, list[str]], truth: dict[str, str], cutoff: int = 25
) -> np.ndarray:
    values = []
    for query, ordered in lists.items():
        answer = truth[query]
        try:
            rank = ordered.index(answer) + 1
        except ValueError:
            rank = None
        values.append(1.0 / rank if rank and rank <= cutoff else 0.0)
    return np.asarray(values)


def paired_bootstrap(
    baseline: np.ndarray, variant: np.ndarray, *, draws: int, seed: int = 0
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


def protect_first(base: list[str], other: list[str]) -> list[str]:
    if not base:
        return other
    leader = base[0]
    return [leader] + [key for key in other if key != leader]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candidates",
        type=Path,
        default=Path("artifacts/c2_ltr_ranker/candidate_rows.parquet"),
    )
    parser.add_argument("--pred-probs", required=True, type=Path)
    parser.add_argument("--glacier-weight", type=float, default=0.5)
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/c2_fpds/massbank_fp_marginal.json")
    )
    args = parser.parse_args()

    rows = pd.read_parquet(args.candidates)
    rows["query"] = rows["query"].astype(str)
    queries = list(dict.fromkeys(rows["query"]))
    position = {query: index for index, query in enumerate(queries)}
    query_index = rows["query"].map(position).to_numpy()

    prob = np.load(args.pred_probs)
    if len(queries) != len(prob):
        raise ValueError(f"prediction rows {len(prob)} != queries {len(queries)}")
    candidate_fp = morgan_fingerprints(rows["smiles"].astype(str).tolist())
    rows["fp_tanimoto"] = tanimoto_to_probabilities(prob, query_index, candidate_fp)

    truth = {
        query: str(rows.loc[rows["label"].astype(int) == 1, "identity"].iloc[0])
        if False
        else ""
        for query in []
    }
    truth = {}
    for query, group in rows.groupby("query", sort=False):
        labels = group.loc[group["label"].astype(int) == 1, "identity"]
        truth[query] = str(labels.iloc[0]) if len(labels) else "__none__"

    grouped = list(rows.groupby("query", sort=False))
    base_score = rows["rrf_score"].to_numpy(dtype=float)
    base_lists = {
        query: order_with_score(group, group["rrf_score"].to_numpy(dtype=float))
        for query, group in grouped
    }

    blends: dict[str, list[dict]] = {}

    def evaluate(name: str, lists: dict[str, list[str]], baseline: np.ndarray) -> dict:
        metrics = rank_metrics_for(lists, truth)
        vector = reciprocal_rank_vector(lists, truth)
        paired = paired_bootstrap(baseline, vector, draws=args.draws)
        return {"name": name, "metrics": metrics, "paired": paired, "vector": vector}

    base_vector = reciprocal_rank_vector(base_lists, truth)
    base_row = {
        "name": "base_rrf",
        "metrics": rank_metrics_for(base_lists, truth),
        "paired": None,
    }
    print(f"base_rrf: {base_row['metrics']}")

    plateau: list[dict] = [base_row]

    # tail-safe GLACIER baseline: z(rrf) + w * z(glacier_z), keep rank 1
    for label, use_glacier in (("tail_safe_glacier", True),):
        score = zscore(base_score) + (
            args.glacier_weight
            * zscore(
                rows["glacier_z"].fillna(rows["glacier_z"].mean()).to_numpy(dtype=float)
            )
            if use_glacier
            else 0.0
        )
        lists = {
            query: protect_first(
                base_lists[query], order_with_score(group, score[group.index])
            )
            for query, group in grouped
        }
        row = evaluate(label, lists, base_vector)
        print(f"{label}: {row['metrics']} delta {row['paired']['delta']:+.4f}")
        plateau.append(row)
        reference_lists = lists
        reference_vector = row["vector"]

    # add fp_tanimoto with several weights, both full and tail-safe
    for weight in WEIGHTS:
        score = (
            zscore(base_score)
            + args.glacier_weight
            * zscore(
                rows["glacier_z"].fillna(rows["glacier_z"].mean()).to_numpy(dtype=float)
            )
            + weight * zscore(rows["fp_tanimoto"].to_numpy(dtype=float))
        )
        full = {
            query: order_with_score(group, score[group.index])
            for query, group in grouped
        }
        tail = {
            query: protect_first(reference_lists[query], full[query])
            for query, _ in grouped
        }
        for label, lists, baseline_vector in (
            (f"glacier+fp_full_w{weight}", full, reference_vector),
            (f"glacier+fp_tailsafe_w{weight}", tail, reference_vector),
        ):
            row = evaluate(label, lists, baseline_vector)
            print(
                f"{label}: MRR {row['metrics']['mrr']:.4f} top1 {row['metrics']['top1']:.3f} "
                f"delta {row['paired']['delta']:+.4f} "
                f"[{row['paired']['lo']:+.4f}, {row['paired']['hi']:+.4f}]"
            )
            plateau.append(row)
            blends.setdefault(label, []).append(row["metrics"])

    report = {
        "candidates": str(args.candidates),
        "pred_probs": str(args.pred_probs),
        "queries": len(grouped),
        "coverage": int(sum(1 for q in truth if truth[q] != "__none__")),
        "rows": [{k: v for k, v in row.items() if k != "vector"} for row in plateau],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
