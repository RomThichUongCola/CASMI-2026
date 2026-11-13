"""Formula-constrained recombination for Class 3, with fragment-score selection.

Method: take same-formula donor structures from a structure pool, cut one acyclic
bond in each of two donors, swap the tails, and keep every resulting fragment whose
molecular formula equals the query formula exactly. All chemistry is enforced by
RDKit sanitisation and the formula check; nothing is generated as free text.

Pre-registered gate: the route is worth pursuing only if the truth lands in the
top-25 on at least 12 of 31 proxy cases (best current channel: 8/31).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from casmi import frag_rescore

RDLogger.DisableLog("rdApp.*")


def acyclic_single_bonds(mol) -> list[tuple[int, int]]:
    return [
        (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        for bond in mol.GetBonds()
        if bond.GetBondType() == Chem.BondType.SINGLE
        and not bond.IsInRing()
        and bond.GetBeginAtom().GetDegree() > 1
        and bond.GetEndAtom().GetDegree() > 1
    ]


def crossover(m1, m2, bond1, bond2, target_formula, limit_fragments=4):
    """Swap tails at one acyclic bond each; return fragments matching target_formula."""
    try:
        combined = Chem.RWMol(Chem.CombineMols(m1, m2))
        a, b = bond1
        n1 = m1.GetNumAtoms()
        c, d = n1 + bond2[0], n1 + bond2[1]
        combined.RemoveBond(a, b)
        combined.RemoveBond(c, d)
        combined.AddBond(a, c, Chem.BondType.SINGLE)
        combined.AddBond(b, d, Chem.BondType.SINGLE)
        molecule = combined.GetMol()
        Chem.SanitizeMol(molecule)
    except Exception:  # noqa: BLE001 - invalid valences are an expected outcome
        return []
    hits = []
    fragments = Chem.GetMolFrags(molecule, asMols=True, sanitizeFrags=True)
    for fragment in fragments[:limit_fragments]:
        try:
            if rdMolDescriptors.CalcMolFormula(fragment) != target_formula:
                continue
            hits.append(Chem.MolToSmiles(fragment))
        except Exception:  # noqa: BLE001
            continue
    return hits


def query_spectrum(row) -> dict:
    return {
        "mz": np.asarray(row.ms2_mzs, dtype=float),
        "it": np.asarray(row.ms2_it, dtype=float),
        "prec": float(row.precursor_mz),
        "adduct": str(row.adduct),
        "mode": 1 if int(row.ion_mode) > 0 else -1,
    }


def key14(smiles: str) -> str | None:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    Chem.RemoveStereochemistry(molecule)
    return Chem.MolToInchiKey(molecule)[:14]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proxy", default="artifacts/class3_proxy.parquet")
    parser.add_argument(
        "--pool", default="data/external/coconut/coconut_csv-11-2026.csv"
    )
    parser.add_argument("--ppm", type=float, default=10.0)
    parser.add_argument("--donors", type=int, default=40)
    parser.add_argument("--max-products", type=int, default=4000)
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--gate-count", type=int, default=12)
    parser.add_argument(
        "--out", default="artifacts/c3_formula_recombination/report.json"
    )
    args = parser.parse_args()

    pool = pd.read_csv(
        args.pool,
        usecols=["canonical_smiles", "molecular_formula", "exact_molecular_weight"],
        dtype={"canonical_smiles": str, "molecular_formula": str},
        low_memory=False,
    ).dropna()
    proxy = pd.read_parquet(args.proxy)
    if args.max_cases:
        proxy = proxy.head(args.max_cases)
    frag_rescore.warmup()
    cache: dict = {}
    rng = np.random.default_rng(0)

    rows = []
    for index in range(len(proxy)):
        row = proxy.iloc[index]
        formula, target = str(row.formula), float(row.neutral_mass)
        width = target * args.ppm * 1e-6
        subset = pool[pool.molecular_formula == formula]
        if len(subset):
            delta = (subset.exact_molecular_weight - target).abs()
            subset = subset[delta <= width].assign(_d=delta).sort_values("_d")
        donors = [
            Chem.MolFromSmiles(s) for s in subset.canonical_smiles.head(args.donors)
        ]
        donors = [m for m in donors if m is not None]
        bonds = [acyclic_single_bonds(m) for m in donors]

        products: set[str] = set()
        tried = 0
        for i in range(len(donors)):
            for j in range(i + 1, len(donors)):
                if not bonds[i] or not bonds[j] or len(products) >= args.max_products:
                    continue
                for _ in range(3):
                    b1 = bonds[i][int(rng.integers(len(bonds[i])))]
                    b2 = bonds[j][int(rng.integers(len(bonds[j])))]
                    tried += 1
                    products.update(crossover(donors[i], donors[j], b1, b2, formula))
                if len(products) >= args.max_products:
                    break

        ranked: list[tuple[float, str]] = []
        if products:
            smiles = sorted(products)
            spectra = [query_spectrum(row)]
            scores = frag_rescore.score_molecule(spectra, smiles, cache=cache)
            ranked = sorted(
                ((float(s), m) for s, m in zip(scores, smiles) if s is not None),
                key=lambda q: -q[0],
            )[: args.top_k]

        truth_key = str(row.key14)
        hit = any(key14(m) == truth_key for _, m in ranked)
        rows.append(
            {
                "accession": str(row.accession),
                "key14": truth_key,
                "donors": len(donors),
                "crossovers_tried": tried,
                "formula_valid_products": len(products),
                "truth_in_topk": bool(hit),
                "top1_share": ranked[0][0] if ranked else None,
            }
        )
        print(
            f"{index + 1}/{len(proxy)} {str(row.accession).split('-')[-1]:14s} "
            f"donors={len(donors):3d} tried={tried:5d} products={len(products):5d} hit={hit}",
            flush=True,
        )

    frame = pd.DataFrame(rows)
    report = {
        "n_cases": int(len(frame)),
        "cases_with_donors": int((frame.donors > 1).sum()),
        "cases_with_products": int((frame.formula_valid_products > 0).sum()),
        "median_products": float(frame.formula_valid_products.median()),
        "truth_in_topk": int(frame.truth_in_topk.sum()),
        "gate_count": int(args.gate_count),
        "gate_passed": bool(int(frame.truth_in_topk.sum()) >= args.gate_count),
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"cases with products {report['cases_with_products']}/{len(frame)} | "
        f"truth in top{args.top_k}: {report['truth_in_topk']}/{len(frame)} "
        f"(gate {args.gate_count}) -> {'PASS' if report['gate_passed'] else 'FAIL'}"
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
