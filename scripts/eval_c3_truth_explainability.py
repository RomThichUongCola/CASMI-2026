"""Do the Class-3 proxy truths explain their own MS/MS at all?

Pre-registered gate (fixed before running): the fragment-assembly route is worth
building only if at least 15 of the 31 proxy truths explain >= 50% of the query
intensity. If the true structure is barely visible in its own spectrum, no
fragment-composition method can recover it and the route is closed.

A decoy from a different proxy case is scored on the same query as a control: a
method that cannot separate truth from decoy has nothing to rank.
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
    parser.add_argument("--gate-share", type=float, default=0.50)
    parser.add_argument("--gate-count", type=int, default=15)
    parser.add_argument(
        "--out", default="artifacts/c3_truth_explainability/report.json"
    )
    args = parser.parse_args()

    proxy = pd.read_parquet(args.proxy)
    frag_rescore.warmup()
    cache: dict = {}

    rows = []
    for index in range(len(proxy)):
        row = proxy.iloc[index]
        decoy_row = proxy.iloc[(index + 1) % len(proxy)]
        spectra = [query_spectrum(row)]
        truth_score = frag_rescore.score_molecule(
            spectra, [str(row.smiles)], cache=cache
        )[0]
        decoy_score = frag_rescore.score_molecule(
            spectra, [str(decoy_row.smiles)], cache=cache
        )[0]
        rows.append(
            {
                "accession": str(row.accession),
                "key14": str(row.key14),
                "n_peaks": int(row.n_peaks),
                "truth_share": None if truth_score is None else float(truth_score),
                "decoy_share": None if decoy_score is None else float(decoy_score),
            }
        )

    frame = pd.DataFrame(rows)
    valid = frame.dropna(subset=["truth_share"])
    above = valid[valid.truth_share >= args.gate_share]
    gaps = (valid.truth_share - valid.decoy_share.fillna(0.0)).to_numpy()

    report = {
        "n_cases": int(len(frame)),
        "n_scored": int(len(valid)),
        "gate_share": float(args.gate_share),
        "gate_count": int(args.gate_count),
        "above_gate": int(len(above)),
        "gate_passed": bool(len(above) >= args.gate_count),
        "truth_share": {
            "median": float(np.median(valid.truth_share)),
            "mean": float(valid.truth_share.mean()),
            "p25": float(np.percentile(valid.truth_share, 25)),
            "p75": float(np.percentile(valid.truth_share, 75)),
            "max": float(valid.truth_share.max()),
        },
        "decoy_share_median": float(np.median(valid.decoy_share.fillna(0.0))),
        "truth_beats_decoy": int((gaps > 0).sum()),
        "gap_median": float(np.median(gaps)),
        "rows": rows,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"scored {len(valid)}/{len(frame)} truths | median share "
        f"{report['truth_share']['median']:.3f} | above {args.gate_share:.2f}: "
        f"{len(above)}/{len(valid)} (gate {args.gate_count}) -> "
        f"{'PASS' if report['gate_passed'] else 'FAIL'}"
    )
    print(
        f"decoy median {report['decoy_share_median']:.3f} | truth beats decoy "
        f"{report['truth_beats_decoy']}/{len(valid)} | gap median {report['gap_median']:+.3f}"
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
