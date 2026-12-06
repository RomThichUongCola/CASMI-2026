"""Controlled graph edits from spectral analogs toward a target mass."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations_with_replacement
import math

from .chem import ELEMENT_MASS


@dataclass(frozen=True)
class EditRule:
    name: str
    smarts: str
    formula_delta: dict[str, int]


@dataclass(frozen=True)
class DerivedCandidate:
    smiles: str
    formula: str
    mass: float
    steps: int
    transforms: tuple[str, ...]


EDIT_RULES: tuple[EditRule, ...] = (
    EditRule("hydroxyl_arom", "[c;H1:1]>>[c:1]O", {"O": 1}),
    EditRule("hydroxyl_aliph", "[C;H2,H3;!$(C=O):1]>>[C:1]O", {"O": 1}),
    EditRule("hydroxyl_ch", "[C;H1;!$(C=O):1]>>[C:1]O", {"O": 1}),
    EditRule("methyl_O", "[O;H1;!$(OC=O):1]>>[O:1]C", {"C": 1, "H": 2}),
    EditRule("methyl_N", "[N;H1,H2:1]>>[N:1]C", {"C": 1, "H": 2}),
    EditRule("methyl_c", "[c;H1:1]>>[c:1]C", {"C": 1, "H": 2}),
    EditRule(
        "methoxy_arom",
        "[c;H1:1]>>[c:1]OC",
        {"C": 1, "H": 2, "O": 1},
    ),
    EditRule(
        "acetyl_O",
        "[O;H1;!$(OC=O):1]>>[O:1]C(C)=O",
        {"C": 2, "H": 2, "O": 1},
    ),
    EditRule(
        "acetyl_N",
        "[N;H1,H2;!$(NC=O):1]>>[N:1]C(C)=O",
        {"C": 2, "H": 2, "O": 1},
    ),
    EditRule(
        "malonyl_O",
        "[O;H1;!$(OC=O):1]>>[O:1]C(=O)CC(=O)O",
        {"C": 3, "H": 2, "O": 3},
    ),
    EditRule(
        "hexose_O",
        "[O;H1;!$(OC=O):1]>>[O:1]C1OC(CO)C(O)C(O)C1O",
        {"C": 6, "H": 10, "O": 5},
    ),
    EditRule(
        "pentose_O",
        "[O;H1;!$(OC=O):1]>>[O:1]C1OCC(O)C(O)C1O",
        {"C": 5, "H": 8, "O": 4},
    ),
    EditRule(
        "deoxyhexose_O",
        "[O;H1;!$(OC=O):1]>>[O:1]C1OC(C)C(O)C(O)C1O",
        {"C": 6, "H": 10, "O": 4},
    ),
    EditRule(
        "glucuronyl_O",
        "[O;H1;!$(OC=O):1]>>[O:1]C1OC(C(=O)O)C(O)C(O)C1O",
        {"C": 6, "H": 8, "O": 6},
    ),
    EditRule(
        "hexose_C",
        "[c;H1:1]>>[c:1]C1OC(CO)C(O)C(O)C1O",
        {"C": 6, "H": 10, "O": 5},
    ),
    EditRule(
        "sulfate_O",
        "[O;H1;!$(OC=O):1]>>[O:1]S(=O)(=O)O",
        {"S": 1, "O": 3},
    ),
    EditRule("prenyl_c", "[c;H1:1]>>[c:1]CC=C(C)C", {"C": 5, "H": 8}),
    EditRule(
        "prenyl_O",
        "[O;H1;!$(OC=O):1]>>[O:1]CC=C(C)C",
        {"C": 5, "H": 8},
    ),
    EditRule(
        "ethyl_O",
        "[O;H1;!$(OC=O):1]>>[O:1]CC",
        {"C": 2, "H": 4},
    ),
    EditRule("hydrogenate_CC", "[C:1]=[C:2]>>[C:1][C:2]", {"H": 2}),
    EditRule("hydrogenate_CO", "[C:1]=[O:2]>>[C:1][O:2]", {"H": 2}),
    EditRule(
        "dehydrogenate",
        "[C;H1,H2:1][C;H1,H2:2]>>[C:1]=[C:2]",
        {"H": -2},
    ),
    EditRule(
        "oxidize_CHOH",
        "[C;H1:1][O;H1:2]>>[C:1]=[O:2]",
        {"H": -2},
    ),
    EditRule("carboxyl_c", "[c;H1:1]>>[c:1]C(=O)O", {"C": 1, "O": 2}),
    EditRule("carboxyl_CH3", "[C;H3:1]>>[C:1](=O)O", {"O": 2}),
    EditRule("amine_c", "[c;H1:1]>>[c:1]N", {"N": 1, "H": 1}),
    EditRule("chloro_c", "[c;H1:1]>>[c:1]Cl", {"Cl": 1, "H": -1}),
    EditRule(
        "coumaroyl_O",
        "[O;H1;!$(OC=O):1]>>[O:1]C(=O)C=Cc1ccc(O)cc1",
        {"C": 9, "H": 6, "O": 2},
    ),
    EditRule(
        "feruloyl_O",
        "[O;H1;!$(OC=O):1]>>[O:1]C(=O)C=Cc1ccc(O)c(OC)c1",
        {"C": 10, "H": 8, "O": 3},
    ),
    EditRule(
        "caffeoyl_O",
        "[O;H1;!$(OC=O):1]>>[O:1]C(=O)C=Cc1ccc(O)c(O)c1",
        {"C": 9, "H": 6, "O": 3},
    ),
    EditRule(
        "galloyl_O",
        "[O;H1;!$(OC=O):1]>>[O:1]C(=O)c1cc(O)c(O)c(O)c1",
        {"C": 7, "H": 4, "O": 4},
    ),
    EditRule(
        "benzoyl_O",
        "[O;H1;!$(OC=O):1]>>[O:1]C(=O)c1ccccc1",
        {"C": 7, "H": 4, "O": 1},
    ),
    EditRule("demethyl_O", "[O:1][CH3]>>[O:1]", {"C": -1, "H": -2}),
    EditRule("demethyl_N", "[N:1][CH3]>>[N:1]", {"C": -1, "H": -2}),
    EditRule("dehydroxyl_arom", "[c:1][OH]>>[c:1]", {"O": -1}),
    EditRule(
        "dehydroxyl_aliph",
        "[C;!$(C=O):1][OH]>>[C:1]",
        {"O": -1},
    ),
    EditRule(
        "deacetyl_O",
        "[O:1]C(=O)[CH3]>>[O:1]",
        {"C": -2, "H": -2, "O": -1},
    ),
    EditRule(
        "dehexose",
        "[O:1]C1OC(CO)C(O)C(O)C1O>>[O:1]",
        {"C": -6, "H": -10, "O": -5},
    ),
    EditRule(
        "dehexose2",
        "[O:1]C1OC(CO)C(O)C(O)C1O>>[O:1]",
        {"C": -6, "H": -10, "O": -5},
    ),
    EditRule(
        "depentose",
        "[O:1]C1OCC(O)C(O)C1O>>[O:1]",
        {"C": -5, "H": -8, "O": -4},
    ),
    EditRule(
        "dedeoxyhexose",
        "[O:1]C1OC(C)C(O)C(O)C1O>>[O:1]",
        {"C": -6, "H": -10, "O": -4},
    ),
    EditRule(
        "demalonyl",
        "[O:1]C(=O)CC(=O)O>>[O:1]",
        {"C": -3, "H": -2, "O": -3},
    ),
    EditRule(
        "desulfate",
        "[O:1]S(=O)(=O)O>>[O:1]",
        {"S": -1, "O": -3},
    ),
    EditRule("deprenyl", "[c:1]CC=C(C)C>>[c:1]", {"C": -5, "H": -8}),
    EditRule("decarboxyl", "[C,c:1]C(=O)[OH]>>[C,c:1]", {"C": -1, "O": -2}),
    EditRule(
        "demethoxy",
        "[c:1]O[CH3]>>[c:1]",
        {"C": -1, "H": -2, "O": -1},
    ),
)

_RULES_BY_NAME = {rule.name: rule for rule in EDIT_RULES}


def _formula_delta_mass(formula_delta: dict[str, int]) -> float:
    return sum(ELEMENT_MASS[element] * count for element, count in formula_delta.items())


@lru_cache(maxsize=4)
def _edit_combinations(
    max_steps: int,
) -> tuple[tuple[tuple[str, ...], float], ...]:
    names = tuple(rule.name for rule in EDIT_RULES)
    combinations: list[tuple[tuple[str, ...], float]] = []
    for name in names:
        rule = _RULES_BY_NAME[name]
        combinations.append(((name,), _formula_delta_mass(rule.formula_delta)))
    if max_steps >= 2:
        for left_name, right_name in combinations_with_replacement(names, 2):
            delta: dict[str, int] = {}
            for name in (left_name, right_name):
                for element, count in _RULES_BY_NAME[name].formula_delta.items():
                    delta[element] = delta.get(element, 0) + count
            combinations.append(
                (
                    (left_name, right_name),
                    _formula_delta_mass(delta),
                )
            )
    return tuple(combinations)


def matching_edit_combinations(
    delta_da: float,
    tol_da: float,
    max_steps: int = 2,
) -> list[tuple[tuple[str, ...], float]]:
    """Return formula edits whose monoisotopic mass is within tolerance."""
    if not math.isfinite(delta_da):
        raise ValueError("delta_da must be finite")
    if not math.isfinite(tol_da) or tol_da < 0:
        raise ValueError("tol_da must be finite and non-negative")
    if max_steps not in (1, 2):
        raise ValueError("max_steps must be 1 or 2")

    matches = [
        (names, mass_delta)
        for names, mass_delta in _edit_combinations(max_steps)
        if abs(mass_delta - delta_da) <= tol_da + 1e-9
    ]
    return sorted(matches, key=lambda item: abs(item[1] - delta_da))


@lru_cache(maxsize=512)
def _reaction(name: str):
    from rdkit.Chem import AllChem

    return AllChem.ReactionFromSmarts(_RULES_BY_NAME[name].smarts)


def _canonicalize_products(products, max_products: int) -> list[str]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    out: list[str] = []
    seen: set[str] = set()
    for product in products:
        try:
            molecule = product[0]
            Chem.SanitizeMol(molecule)
            smiles = Chem.MolToSmiles(molecule, canonical=True)
        except Exception:
            continue
        if smiles in seen:
            continue
        seen.add(smiles)
        out.append(smiles)
        if len(out) >= max_products:
            break
    return out


def _apply_edit(
    parent_smiles: str,
    transform_name: str,
    max_products: int,
) -> list[str]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(parent_smiles)
    if molecule is None:
        return []
    try:
        products = _reaction(transform_name).RunReactants((molecule,))
    except Exception:
        return []
    return _canonicalize_products(products, max_products)


def derive_analogs(
    parent_smiles: str,
    target_mass: float,
    *,
    tol_da: float,
    max_steps: int = 2,
    max_candidates: int = 60,
    target_formula: str | None = None,
) -> list[DerivedCandidate]:
    """Apply mass-compatible SMARTS edits and return unique valid products."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    if not math.isfinite(target_mass) or target_mass <= 0:
        raise ValueError("target_mass must be finite and positive")
    if not math.isfinite(tol_da) or tol_da < 0:
        raise ValueError("tol_da must be finite and non-negative")
    if max_steps not in (1, 2):
        raise ValueError("max_steps must be 1 or 2")
    if max_candidates <= 0:
        raise ValueError("max_candidates must be positive")

    parent = Chem.MolFromSmiles(parent_smiles)
    if parent is None:
        return []
    parent_mass = float(Descriptors.ExactMolWt(parent))
    parent_canonical = Chem.MolToSmiles(parent, canonical=True)
    combinations = matching_edit_combinations(
        target_mass - parent_mass,
        tol_da,
        max_steps,
    )

    found: dict[str, DerivedCandidate] = {}
    for transform_names, _ in combinations:
        current = [parent]
        for depth, transform_name in enumerate(transform_names):
            next_molecules = []
            product_cap = 32 if depth == 0 else 16
            for molecule in current[:24]:
                smiles = Chem.MolToSmiles(molecule, canonical=True)
                products = _apply_edit(smiles, transform_name, product_cap)
                for product_smiles in products:
                    product = Chem.MolFromSmiles(product_smiles)
                    if product is not None:
                        next_molecules.append(product)
                if len(next_molecules) >= product_cap * 8:
                    break
            if not next_molecules:
                current = []
                break
            current = next_molecules

        for molecule in current:
            smiles = Chem.MolToSmiles(molecule, canonical=True)
            if smiles == parent_canonical or smiles in found:
                continue
            formula = CalcMolFormula(molecule)
            if target_formula is not None and formula != target_formula:
                continue
            mass = float(Descriptors.ExactMolWt(molecule))
            if abs(mass - target_mass) > tol_da + 1e-9:
                continue
            found[smiles] = DerivedCandidate(
                smiles=smiles,
                formula=formula,
                mass=mass,
                steps=len(transform_names),
                transforms=transform_names,
            )
            if len(found) >= max_candidates:
                return list(found.values())
    return list(found.values())
