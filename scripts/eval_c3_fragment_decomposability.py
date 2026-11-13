"""Milestone-1 step A: can the proxy truths be decomposed into fragments whose
masses are actually visible in their own spectra?

This is the precondition for fragment assembly. If a truth's BRICS pieces do not
show up as peak masses, no assembler driven by observed fragments can rebuild it,
and milestone 1 is dead before any combinatorial search is written.

Pre-registered gate: assembly is worth building only if at least 15 of 31 truths
have >= 50% of their >=50 Da BRICS pieces matched to an observed peak mass.
"""

from __future__ import annotations

import argparse
import re
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS, Descriptors

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

RDLogger.DisableLog("rdApp.*")

PROTON = 1.007276
SODIUM = 22.989218
POTASSIUM = 38.963158
AMMONIUM = 18.033823
WATER = 18.010565

# Offsets from a neutral fragment mass to a plausible observed m/z.
OFFSETS = (
    0.0,
    PROTON,
    -PROTON,
    SODIUM,
    POTASSIUM,
    AMMONIUM,
    PROTON - WATER,
    PROTON - 2 * WATER,
)


def piece_masses(smiles: str, min_mass: float) -> list[float]:
    """Neutral monoisotopic masses of BRICS pieces, dummies replaced by hydrogen."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return []
    masses: list[float] = []
    for piece in BRICS.BRICSDecompose(molecule, minFragmentSize=6):
        # BRICS dummies carry isotope labels ([14*]); replacing only "*" leaves an
        # invalid atom spec and MolFromSmiles returns None for every piece.
        restored = re.sub(r"\[\d*\*\]", "[H]", piece)
        fragment = Chem.MolFromSmiles(restored)
        if fragment is None:
            continue
        mass = Descriptors.ExactMolWt(fragment)
        if mass >= min_mass:
            masses.append(float(mass))
    return masses


def matched(mass: float, peaks: np.ndarray, tol: float) -> bool:
    return any(np.abs(peaks - (mass + offset)).min() <= tol for offset in OFFSETS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proxy", default="artifacts/class3_proxy.parquet")
    parser.add_argument("--min-mass", type=float, default=50.0)
    parser.add_argument("--tol", type=float, default=0.02)
    parser.add_argument("--piece-share", type=float, default=0.50)
    parser.add_argument("--gate-count", type=int, default=15)
    parser.add_argument(
        "--out", default="artifacts/c3_fragment_decomposability/report.json"
    )
    args = parser.parse_args()

    proxy = pd.read_parquet(args.proxy)
    rows = []
    for _, row in proxy.iterrows():
        peaks = np.asarray(row.ms2_mzs, dtype=float)
        masses = piece_masses(str(row.smiles), args.min_mass)
        hits = [m for m in masses if matched(m, peaks, args.tol)]
        share = (len(hits) / len(masses)) if masses else 0.0
        rows.append(
            {
                "accession": str(row.accession),
                "key14": str(row.key14),
                "n_peaks": int(row.n_peaks),
                "n_pieces": len(masses),
                "n_matched": len(hits),
                "share": float(share),
            }
        )

    frame = pd.DataFrame(rows)
    usable = frame[frame.n_pieces > 0]
    passed = usable[usable.share >= args.piece_share]
    report = {
        "n_cases": int(len(frame)),
        "n_with_pieces": int(len(usable)),
        "piece_share_gate": float(args.piece_share),
        "gate_count": int(args.gate_count),
        "passed": int(len(passed)),
        "gate_passed": bool(len(passed) >= args.gate_count),
        "share_median": float(usable.share.median()) if len(usable) else 0.0,
        "n_pieces_median": float(usable.n_pieces.median()) if len(usable) else 0.0,
        "rows": rows,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"cases with pieces {len(usable)}/{len(frame)} | median piece share "
        f"{report['share_median']:.3f} | >= {args.piece_share:.2f}: {len(passed)}/"
        f"{len(usable)} (gate {args.gate_count}) -> "
        f"{'PASS' if report['gate_passed'] else 'FAIL'}"
    )
    worst = usable.sort_values("share").head(5)
    print(
        "yeu nhat:",
        ", ".join(
            f"{r.accession.split('-')[-1]}={r.share:.2f}" for r in worst.itertuples()
        ),
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
