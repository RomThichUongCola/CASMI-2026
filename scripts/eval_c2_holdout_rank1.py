"""Rank-1 fingerprint rule on the real pipeline lists of the 400-molecule holdout.

The timsTOF dev set's lists are mass windows (truth at median rank 21 among ~136
candidates). The pipeline's own lists are far more favourable: 25 candidates with
the truth at rank 1 for 267/400 and rank 2-8 for the remaining 133. This script
measures the same promotion rule on that realistic shape.

Leak control: the fingerprint model must be trained with every holdout key
excluded (``artifacts/c2_fpds/fp_holdout_all.parquet`` includes all 400).

Reported separately:
  * all 400 queries;
  * the 133 whose leader is wrong — the only ones a promotion can help.

Usage:
    .venv/bin/python scripts/eval_c2_holdout_rank1.py \
        --pred-probs artifacts/c2_fpds/holdout400_pred_probs.npy \
        --submission artifacts/holdout_runs/apexfull-ds-pub/submission.csv \
        --truth holdout/truth.csv --spectra artifacts/c2_fpds/holdout400_query_spectra.parquet \
        --out artifacts/c2_fpds/holdout_rank1.json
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

from scripts.eval_c2_fp_on_massbank import morgan_fingerprints  # noqa: E402

TAUS = (0.0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30)


def identity_key14(smiles: str) -> str | None:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        return None
    try:
        return Chem.MolToInchiKey(molecule)[:14]
    except Exception:
        return None


def reciprocal_rank(rank: int | None, cutoff: int = 25) -> float:
    return 1.0 / rank if rank and rank <= cutoff else 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-probs", required=True, type=Path)
    parser.add_argument(
        "--submission",
        type=Path,
        default=Path("artifacts/holdout_runs/apexfull-ds-pub/submission.csv"),
    )
    parser.add_argument("--truth", type=Path, default=Path("holdout/truth.csv"))
    parser.add_argument(
        "--spectra",
        type=Path,
        default=Path("artifacts/c2_fpds/holdout400_query_spectra.parquet"),
    )
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/c2_fpds/holdout_rank1.json")
    )
    args = parser.parse_args()

    submission = pd.read_csv(args.submission)
    truth = pd.read_csv(args.truth)
    aligned = submission.merge(
        truth[["molecule_id", "inchikey14"]], on="molecule_id", how="inner"
    )
    if len(aligned) != len(submission):
        raise ValueError("submission and truth do not share the same molecules")
    submission = aligned
    spectra = pd.read_parquet(args.spectra)
    prob = np.load(args.pred_probs)

    if not (len(submission) == len(truth) == len(spectra) == len(prob)):
        raise ValueError("submission, truth, spectra and predictions must be aligned")
    position = {key: index for index, key in enumerate(spectra["key"].astype(str))}
    query_index = [position[str(k)] for k in aligned["inchikey14"].astype(str)]

    candidate_smiles: list[str] = []
    lists: list[list[str]] = []
    for value in submission["smiles"].astype(str):
        items = [s for s in value.split(";") if s][:25]
        lists.append(items)
        candidate_smiles.extend(items)
    unique = list(dict.fromkeys(candidate_smiles))
    fp_index = {s: i for i, s in enumerate(unique)}
    fp = morgan_fingerprints(unique)

    truth_keys = list(submission["inchikey14"].astype(str))
    base_ranks: list[int | None] = []
    fp_scores: list[dict[str, float]] = []
    for query, items in enumerate(lists):
        predicted = prob[query_index[query]].astype(np.float32)
        scores: dict[str, float] = {}
        rank = None
        for place, smiles in enumerate(items, start=1):
            target = fp[fp_index[smiles]].astype(np.float32)
            inter = float((predicted * target).sum())
            denom = float(predicted.sum() + target.sum()) - inter
            value = inter / denom if denom > 0 else 0.0
            identity = identity_key14(smiles) or smiles
            scores[identity] = max(scores.get(identity, 0.0), value)
            if rank is None and identity == truth_keys[query]:
                rank = place
        base_ranks.append(rank)
        fp_scores.append(scores)

    identities = [[identity_key14(s) or s for s in items] for items in lists]

    def evaluate(tau: float) -> dict:
        promoted = 0
        correct = 0
        demoted = 0
        ranks: list[int | None] = []
        for query, items in enumerate(lists):
            ordered = list(dict.fromkeys(identities[query]))
            leader = ordered[0]
            window = ordered[1 : 1 + args.window]
            best = None
            if window:
                best = max(window, key=lambda key: fp_scores[query].get(key, 0.0))
            if (
                best is not None
                and fp_scores[query].get(best, 0.0) - fp_scores[query].get(leader, 0.0)
                > tau
            ):
                ordered = [best] + [key for key in ordered if key != best]
                promoted += 1
                if best == truth_keys[query]:
                    correct += 1
                elif leader == truth_keys[query]:
                    demoted += 1
            try:
                ranks.append(ordered.index(truth_keys[query]) + 1)
            except ValueError:
                ranks.append(None)
        return {
            "promotions": promoted,
            "correct": correct,
            "precision": correct / promoted if promoted else 0.0,
            "demoted_correct_leaders": demoted,
            "ranks": ranks,
        }

    base_rr = np.array([reciprocal_rank(rank) for rank in base_ranks])
    hard = np.array([rank is not None and rank >= 2 for rank in base_ranks])

    def paired(variant: np.ndarray, mask: np.ndarray) -> dict:
        delta = variant[mask] - base_rr[mask]
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(delta), size=(args.draws, len(delta)))
        means = delta[idx].mean(axis=1)
        return {
            "delta": float(delta.mean()),
            "lo": float(np.quantile(means, 0.025)),
            "hi": float(np.quantile(means, 0.975)),
            "better": int((delta > 0).sum()),
            "worse": int((delta < 0).sum()),
        }

    rows = []
    print(
        f"queries {len(lists)} | truth at rank 1: {int((~hard).sum())} | at rank >=2: {int(hard.sum())}"
    )
    print(
        f"{'tau':>6} {'promo':>6} {'right':>6} {'prec':>5} {'MRR':>7} {'hard-MRR':>9}  delta(hard) CI"
    )
    for tau in TAUS:
        result = evaluate(tau)
        rrs = np.array([reciprocal_rank(rank) for rank in result["ranks"]])
        info = paired(rrs, hard)
        rows.append(
            {
                "tau": tau,
                "promotions": result["promotions"],
                "correct": result["correct"],
                "precision": result["precision"],
                "demoted_correct_leaders": result["demoted_correct_leaders"],
                "mrr": float(rrs.mean()),
                "hard_mrr": float(rrs[hard].mean()),
                "paired_hard": info,
            }
        )
        print(
            f"{tau:>6.2f} {result['promotions']:>6} {result['correct']:>6} "
            f"{result['precision']:>5.2f} {rrs.mean():>7.4f} {rrs[hard].mean():>9.4f}  "
            f"{info['delta']:+.4f} [{info['lo']:+.4f}, {info['hi']:+.4f}]"
        )

    report = {
        "queries": len(lists),
        "truth_at_rank1": int((~hard).sum()),
        "truth_at_rank2plus": int(hard.sum()),
        "base_mrr": float(base_rr.mean()),
        "base_hard_mrr": float(base_rr[hard].mean()),
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
