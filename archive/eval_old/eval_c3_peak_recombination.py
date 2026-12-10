"""Peak-constrained recombination: only halves that explain an observed peak may pair.

Physical basis: the dominant MS/MS fragments are single-bond cleavages, which is
exactly the credit frag_rescore gives (w1=1.0 vs 0.6 for two bonds). So each observed
m/z is a hard constraint: some one-bond half of the true structure has that neutral
mass. Restricting the half library to peak-matching halves before pairing removes
orders of magnitude of structure space, which pure formula-complement pairing did
not (0/31).

Pre-registered reading (fixed before running):
  >= 3/31 truth in top-25 -> the constraint works, worth scaling the library
  0-2/31                   -> close generation on this family of methods
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from casmi import frag_rescore
from scripts.eval_c3_half_recombination import (
    dummy_index,
    formula_string,
    half_formula,
    halves_of,
    join,
    key14,
    parse_formula,
    query_spectrum,
)
from collections import Counter

RDLogger.DisableLog("rdApp.*")

PROTON = 1.007276


def half_mass(smiles: str) -> float | None:
    index_dummy = smiles
    molecule = Chem.MolFromSmiles(index_dummy)
    if molecule is None:
        return None
    idx = dummy_index(molecule)
    if idx is None:
        return None
    rw = Chem.RWMol(molecule)
    atom = rw.GetAtomWithIdx(idx)
    atom.SetAtomicNum(1)
    atom.SetNoImplicit(False)
    try:
        Chem.SanitizeMol(rw)
    except Exception:  # noqa: BLE001
        return None
    return float(Descriptors.ExactMolWt(rw.GetMol()))


def load_half_library(path: Path, pool: str, structures: int) -> pd.DataFrame:
    if path.exists():
        return pd.read_parquet(path)
    frame = (
        pd.read_csv(
            pool,
            usecols=["canonical_smiles"],
            dtype={"canonical_smiles": str},
            low_memory=False,
        )
        .dropna()
        .head(structures)
    )
    rows = []
    for smiles in frame.canonical_smiles:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            continue
        for formula, half in halves_of(molecule):
            mass = half_mass(half)
            if mass is not None:
                rows.append({"formula": formula, "smiles": half, "mass": mass})
    table = pd.DataFrame(rows).drop_duplicates(subset=["formula", "smiles"])
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proxy", default="artifacts/class3_proxy.parquet")
    parser.add_argument(
        "--pool", default="data/external/coconut/coconut_csv-11-2026.csv"
    )
    parser.add_argument("--library", default="artifacts/c3_half_library/halves.parquet")
    parser.add_argument("--index-structures", type=int, default=20000)
    parser.add_argument("--tol", type=float, default=0.02)
    parser.add_argument("--max-halves", type=int, default=400)
    parser.add_argument("--max-products", type=int, default=4000)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--gate", type=int, default=3)
    parser.add_argument("--out", default="artifacts/c3_peak_recombination/report.json")
    args = parser.parse_args()

    table = load_half_library(Path(args.library), args.pool, args.index_structures)
    print(
        f"half library: {len(table):,} halves, {table.formula.nunique():,} formulas",
        flush=True,
    )
    order = np.argsort(table.mass.to_numpy())
    masses = table.mass.to_numpy()[order]
    by_formula = {}
    for formula, smiles in zip(table.formula.to_numpy(), table.smiles.to_numpy()):
        by_formula.setdefault(formula, []).append(smiles)

    proxy = pd.read_parquet(args.proxy)
    if args.max_cases:
        proxy = proxy.head(args.max_cases)
    frag_rescore.warmup()
    cache: dict = {}
    rows = []
    for number in range(len(proxy)):
        row = proxy.iloc[number]
        target = parse_formula(str(row.formula))
        peaks = np.asarray(row.ms2_mzs, dtype=float)

        matched: list[str] = []
        seen: set[str] = set()
        if target is not None:
            for peak in peaks:
                for offset in (PROTON, -PROTON, 0.0):
                    centre = peak - offset
                    lo = np.searchsorted(masses, centre - args.tol, "left")
                    hi = np.searchsorted(masses, centre + args.tol, "right")
                    for position in order[lo:hi]:
                        smiles = table.smiles.iat[position]
                        if smiles in seen:
                            continue
                        seen.add(smiles)
                        matched.append(smiles)
                        if len(matched) >= args.max_halves:
                            break
                    if len(matched) >= args.max_halves:
                        break
                if len(matched) >= args.max_halves:
                    break

        products: set[str] = set()
        if matched and target is not None:
            formulas = {}
            for smiles in matched:
                molecule = Chem.MolFromSmiles(smiles)
                if molecule is None:
                    continue
                formula = half_formula(molecule)
                if formula is not None:
                    formulas.setdefault(formula, []).append(smiles)
            needed = Counter(target) + Counter({"H": 2})
            for left_formula, left_list in formulas.items():
                left_counts = parse_formula(left_formula)
                if left_counts is None:
                    continue
                right_key = formula_string(needed - left_counts)
                if right_key is None or right_key not in formulas:
                    continue
                for left_smiles in left_list[:3]:
                    left_mol = Chem.MolFromSmiles(left_smiles)
                    if left_mol is None:
                        continue
                    for right_smiles in formulas[right_key][:3]:
                        right_mol = Chem.MolFromSmiles(right_smiles)
                        if right_mol is None:
                            continue
                        product = join(left_mol, right_mol)
                        if product is None:
                            continue
                        if rdMolDescriptors.CalcMolFormula(product) != str(row.formula):
                            continue
                        products.add(Chem.MolToSmiles(product))
                        if len(products) >= args.max_products:
                            break
                    if len(products) >= args.max_products:
                        break
                if len(products) >= args.max_products:
                    break

        ranked: list[tuple[float, str]] = []
        if products:
            smiles = sorted(products)
            scores = frag_rescore.score_molecule(
                [query_spectrum(row)], smiles, cache=cache
            )
            ranked = sorted(
                ((float(s), m) for s, m in zip(scores, smiles) if s is not None),
                key=lambda q: -q[0],
            )[:25]
        hit = any(key14(m) == str(row.key14) for _, m in ranked)
        rows.append(
            {
                "accession": str(row.accession),
                "key14": str(row.key14),
                "peaks": int(len(peaks)),
                "peak_matched_halves": len(matched),
                "products": len(products),
                "truth_in_top25": bool(hit),
            }
        )
        print(
            f"{number + 1}/{len(proxy)} {str(row.accession).split('-')[-1]:14s} "
            f"halves={len(matched):4d} products={len(products):5d} hit={hit}",
            flush=True,
        )

    frame = pd.DataFrame(rows)
    hits = int(frame.truth_in_top25.sum())
    report = {
        "n_cases": int(len(frame)),
        "cases_with_products": int((frame.products > 0).sum()),
        "median_products": float(frame.products.median()),
        "truth_in_top25": hits,
        "gate": int(args.gate),
        "gate_passed": bool(hits >= args.gate),
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"cases with products {report['cases_with_products']}/{len(frame)} | "
        f"truth in top25 {hits}/{len(frame)} (gate {args.gate}) -> "
        f"{'PASS' if report['gate_passed'] else 'FAIL'}"
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
