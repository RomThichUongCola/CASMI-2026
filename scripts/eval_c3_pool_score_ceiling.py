"""Is any formula-matching structure in a large pool even close on the fragment score?

Context: the proxy truths explain a median 0.84 of query intensity while a decoy
explains 0.009, so fragment scoring is a near-perfect verifier. What is unknown is
whether a *reachable* candidate can score highly: if every formula-matching pool
structure tops out near the decoy level, the pool is useless and the remaining
route is genuine generation.

Pre-registered reading:
  - any case with best share >= 0.50  -> recombination has a target to aim at
  - all cases below 0.20              -> pools do not contain buildable answers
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
    parser.add_argument("--max-candidates", type=int, default=200)
    parser.add_argument("--out", default="artifacts/c3_pool_score_ceiling/report.json")
    args = parser.parse_args()

    pool = pd.read_csv(
        args.pool,
        usecols=["canonical_smiles", "molecular_formula", "exact_molecular_weight"],
        dtype={"canonical_smiles": str, "molecular_formula": str},
        low_memory=False,
    ).dropna()
    pool = pool[pool.canonical_smiles.str.len() > 0]
    print(
        f"pool {len(pool):,} structures, {pool.molecular_formula.nunique():,} formulas",
        flush=True,
    )

    proxy = pd.read_parquet(args.proxy)
    frag_rescore.warmup()
    cache: dict = {}
    rows = []
    for index in range(len(proxy)):
        row = proxy.iloc[index]
        formula = str(row.formula)
        target = float(row.neutral_mass)
        width = target * args.ppm * 1e-6
        subset = pool[pool.molecular_formula == formula]
        if len(subset):
            delta = (subset.exact_molecular_weight - target).abs()
            subset = subset[delta <= width].assign(_delta=delta).sort_values("_delta")
        smiles = subset.canonical_smiles.head(args.max_candidates).tolist()
        best, best_smiles = 0.0, None
        if smiles:
            spectra = [query_spectrum(row)]
            scores = frag_rescore.score_molecule(spectra, smiles, cache=cache)
            pairs = [(s, m) for s, m in zip(scores, smiles) if s is not None]
            if pairs:
                best, best_smiles = max(pairs)
        rows.append(
            {
                "accession": str(row.accession),
                "key14": str(row.key14),
                "formula": formula,
                "pool_with_formula": int(len(subset)),
                "scored": len(smiles),
                "best_share": float(best),
                "best_smiles": best_smiles,
            }
        )

    frame = pd.DataFrame(rows)
    report = {
        "pool": args.pool,
        "n_cases": int(len(frame)),
        "cases_with_candidates": int((frame.scored > 0).sum()),
        "best_share_median": float(frame.best_share.median()),
        "best_share_max": float(frame.best_share.max()),
        "cases_at_least_0_50": int((frame.best_share >= 0.50).sum()),
        "cases_at_least_0_20": int((frame.best_share >= 0.20).sum()),
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"cases with candidates {report['cases_with_candidates']}/{len(frame)} | "
        f"median best {report['best_share_median']:.3f} | max {report['best_share_max']:.3f} | "
        f">=0.50: {report['cases_at_least_0_50']} | >=0.20: {report['cases_at_least_0_20']}"
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
