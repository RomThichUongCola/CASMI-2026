"""Can any fragment-scoring variant rank the truth above same-formula wrong structures?

Setup: on the Class-3 proxy, formula-matching COCONUT structures at +/-10 ppm score
0.55-0.99 on the default fragment score even when they are not the answer (11 of 14
high scorers are wrong). This asks whether a different cleavage/tolerance/weighting
setting separates them.

Pre-registered reading: a variant is a candidate discriminator only if it puts the
truth at rank 1 on the hard subset (cases where a wrong candidate already scores
>= 0.50 under the default) in a clear majority; anything at or below the default's
top-1 count is no improvement.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from casmi import frag_rescore

VARIANTS = {
    "default": None,
    "baseline": dict(frag_rescore.BASELINE_CFG),
    "tol_002": dict(tol=0.002),
    "breaks_1": dict(max_breaks=1),
    "breaks_3": dict(max_breaks=3),
    "sqrt_it": dict(intensity="sqrt"),
    "mz_power_1": dict(mz_power=1.0),
}


def query_spectrum(row) -> dict:
    return {
        "mz": np.asarray(row.ms2_mzs, dtype=float),
        "it": np.asarray(row.ms2_it, dtype=float),
        "prec": float(row.precursor_mz),
        "adduct": str(row.adduct),
        "mode": 1 if int(row.ion_mode) > 0 else -1,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proxy", default="artifacts/class3_proxy.parquet")
    parser.add_argument(
        "--pool", default="data/external/coconut/coconut_csv-11-2026.csv"
    )
    parser.add_argument("--ppm", type=float, default=10.0)
    parser.add_argument("--max-candidates", type=int, default=60)
    parser.add_argument(
        "--out", default="artifacts/c3_isomer_discriminator/report.json"
    )
    args = parser.parse_args()

    pool = pd.read_csv(
        args.pool,
        usecols=["canonical_smiles", "molecular_formula", "exact_molecular_weight"],
        dtype={"canonical_smiles": str, "molecular_formula": str},
        low_memory=False,
    ).dropna()
    proxy = pd.read_parquet(args.proxy)
    frag_rescore.warmup()

    cases = []
    for index in range(len(proxy)):
        row = proxy.iloc[index]
        formula, target = str(row.formula), float(row.neutral_mass)
        width = target * args.ppm * 1e-6
        subset = pool[pool.molecular_formula == formula]
        if not len(subset):
            continue
        delta = (subset.exact_molecular_weight - target).abs()
        subset = subset[delta <= width].assign(_d=delta).sort_values("_d")
        candidates = subset.canonical_smiles.head(args.max_candidates).tolist()
        candidates.append(str(row.smiles))  # truth always present, so rank is defined
        cases.append(
            {
                "accession": str(row.accession),
                "key14": str(row.key14),
                "spectra": [query_spectrum(row)],
                "candidates": candidates,
                "truth": str(row.smiles),
            }
        )

    print(f"cases {len(cases)}", flush=True)
    results = {}
    for name, cfg in VARIANTS.items():
        ranks, hard_ranks = [], []
        cache: dict = {}
        for case in cases:
            scores = frag_rescore.score_molecule(
                case["spectra"], case["candidates"], cfg=cfg, cache=cache
            )
            pairs = [
                (np.nan if s is None else float(s), i) for i, s in enumerate(scores)
            ]
            pairs.sort(key=lambda q: (-(q[0] if np.isfinite(q[0]) else -np.inf), q[1]))
            truth_index = len(case["candidates"]) - 1
            rank = next(
                (pos + 1 for pos, (_, i) in enumerate(pairs) if i == truth_index), None
            )
            ranks.append(rank)
            top_wrong = max((q[0] for q in pairs if q[1] != truth_index), default=0.0)
            if top_wrong >= 0.50:
                hard_ranks.append((rank, top_wrong))
        rr = [0.0 if r is None else 1.0 / r for r in ranks]
        results[name] = {
            "cases": len(ranks),
            "top1": int(sum(1 for r in ranks if r == 1)),
            "mrr": float(np.mean(rr)),
            "median_rank": float(np.median([r for r in ranks if r])),
            "hard_subset": len(hard_ranks),
            "hard_top1": int(sum(1 for r, _ in hard_ranks if r == 1)),
            "hard_mrr": float(
                np.mean([0.0 if r is None else 1.0 / r for r, _ in hard_ranks])
            )
            if hard_ranks
            else 0.0,
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(
        f"{'variant':14s} {'top1':>5s} {'MRR':>7s} {'hard n':>7s} {'hard top1':>10s} {'hard MRR':>9s}"
    )
    for name, r in results.items():
        print(
            f"{name:14s} {r['top1']:5d} {r['mrr']:7.3f} {r['hard_subset']:7d} "
            f"{r['hard_top1']:10d} {r['hard_mrr']:9.3f}"
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
