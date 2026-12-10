"""Half-fragment recombination: build candidates from halves of real molecules.

Idea: a cut through an acyclic single bond yields two "halves". If two halves from
different molecules add up to the query's formula, joining them at the cut gives a
chemically valid structure whose formula is exact by construction. Chemistry is
enforced by RDKit sanitisation and the formula identity check; nothing is generated
as free text.

Half formulas are taken with the cut dummy replaced by hydrogen, so a join consumes
one H2: formula(h1) + formula(h2) = target + H2.

Pre-registered gate: truth in top-25 on at least 12 of 31 proxy cases.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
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
TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse_formula(text: str) -> Counter | None:
    if not text or not isinstance(text, str):
        return None
    counts: Counter = Counter()
    for element, number in TOKEN.findall(text):
        counts[element] += int(number) if number else 1
    return counts if counts else None


def formula_string(counts: Counter) -> str | None:
    if any(v < 0 for v in counts.values()):
        return None
    return "".join(
        f"{el}{counts[el] if counts[el] > 1 else ''}" for el in sorted(counts)
    )


def dummy_index(mol) -> int | None:
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            return atom.GetIdx()
    return None


def half_formula(mol) -> str | None:
    index = dummy_index(mol)
    if index is None:
        return None
    rw = Chem.RWMol(mol)
    atom = rw.GetAtomWithIdx(index)
    atom.SetAtomicNum(1)
    atom.SetNoImplicit(False)
    try:
        Chem.SanitizeMol(rw)
    except Exception:  # noqa: BLE001
        return None
    return rdMolDescriptors.CalcMolFormula(rw.GetMol())


def halves_of(mol, min_atoms: int = 4) -> list[tuple[str, str]]:
    """(formula_with_H, smiles_with_dummy) for each cut through an acyclic single bond."""
    out: list[tuple[str, str]] = []
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        if bond.GetBeginAtom().GetDegree() <= 1 or bond.GetEndAtom().GetDegree() <= 1:
            continue
        try:
            cut = Chem.FragmentOnBonds(mol, [bond.GetIdx()], addDummies=True)
            pieces = Chem.GetMolFrags(cut, asMols=True, sanitizeFrags=True)
        except Exception:  # noqa: BLE001
            continue
        for piece in pieces:
            if piece.GetNumAtoms() - 1 < min_atoms or dummy_index(piece) is None:
                continue
            formula = half_formula(piece)
            if formula is None:
                continue
            out.append((formula, Chem.MolToSmiles(piece)))
    return out


def join(h1, h2):
    """Bond the two attachment atoms, then drop the dummies.

    Bonding the dummies first and removing them afterwards deletes the new bond
    along with the dummy atoms, which silently produced zero products.
    """
    i1 = dummy_index(h1)
    i2 = dummy_index(h2)
    if i1 is None or i2 is None:
        return None
    n1 = h1.GetAtomWithIdx(i1).GetNeighbors()[0].GetIdx()
    n2 = h2.GetAtomWithIdx(i2).GetNeighbors()[0].GetIdx() + h1.GetNumAtoms()
    j2 = h1.GetNumAtoms() + i2
    removed = sorted((i1, j2))
    try:
        combined = Chem.RWMol(Chem.CombineMols(h1, h2))
        for index in reversed(removed):
            combined.RemoveAtom(index)
        shift = lambda k: k - sum(1 for r in removed if r < k)
        combined.AddBond(shift(n1), shift(n2), Chem.BondType.SINGLE)
        molecule = combined.GetMol()
        Chem.SanitizeMol(molecule)
        return molecule
    except Exception:  # noqa: BLE001 - invalid valence is an expected outcome
        return None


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
    parser.add_argument("--index-structures", type=int, default=20000)
    parser.add_argument("--per-formula", type=int, default=40)
    parser.add_argument("--max-products", type=int, default=3000)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--pair-budget", type=int, default=2000)
    parser.add_argument("--gate-count", type=int, default=12)
    parser.add_argument("--out", default="artifacts/c3_half_recombination/report.json")
    args = parser.parse_args()

    pool = (
        pd.read_csv(
            args.pool,
            usecols=["canonical_smiles"],
            dtype={"canonical_smiles": str},
            low_memory=False,
        )
        .dropna()
        .head(args.index_structures)
    )
    index: dict[str, list[str]] = defaultdict(list)
    for smiles in pool.canonical_smiles:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            continue
        for formula, half in halves_of(molecule):
            bucket = index[formula]
            if len(bucket) < args.per_formula and half not in bucket:
                bucket.append(half)
    print(
        f"half index: {sum(len(v) for v in index.values()):,} halves over {len(index):,} formulas",
        flush=True,
    )

    water = {"H": 2}
    proxy = pd.read_parquet(args.proxy)
    if args.max_cases:
        proxy = proxy.head(args.max_cases)
    frag_rescore.warmup()
    cache: dict = {}
    rows = []
    for number in range(len(proxy)):
        row = proxy.iloc[number]
        target = parse_formula(str(row.formula))
        products: set[str] = set()
        if target is not None:
            needed = Counter(target) + Counter(water)
            pairs_used = 0
            for left_formula in index:
                if pairs_used >= args.pair_budget:
                    break
                left = parse_formula(left_formula)
                if left is None:
                    continue
                right = needed - left
                if any(v < 0 for v in right.values()):
                    continue
                right_key = formula_string(right)
                if right_key not in index:
                    continue
                pairs_used += 1
                for left_smiles in index[left_formula][:2]:
                    left_mol = Chem.MolFromSmiles(left_smiles)
                    if left_mol is None:
                        continue
                    for right_smiles in index[right_key][:2]:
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
                "formula": str(row.formula),
                "products": len(products),
                "truth_in_top25": bool(hit),
                "top1_share": ranked[0][0] if ranked else None,
            }
        )
        print(
            f"{number + 1}/{len(proxy)} {str(row.accession).split('-')[-1]:14s} "
            f"products={len(products):5d} hit={hit}",
            flush=True,
        )

    frame = pd.DataFrame(rows)
    report = {
        "index_formulas": len(index),
        "n_cases": int(len(frame)),
        "cases_with_products": int((frame.products > 0).sum()),
        "median_products": float(frame.products.median()),
        "truth_in_top25": int(frame.truth_in_top25.sum()),
        "gate_count": int(args.gate_count),
        "gate_passed": bool(int(frame.truth_in_top25.sum()) >= args.gate_count),
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"cases with products {report['cases_with_products']}/{len(frame)} | "
        f"truth in top25: {report['truth_in_top25']}/{len(frame)} "
        f"(gate {args.gate_count}) -> {'PASS' if report['gate_passed'] else 'FAIL'}"
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
