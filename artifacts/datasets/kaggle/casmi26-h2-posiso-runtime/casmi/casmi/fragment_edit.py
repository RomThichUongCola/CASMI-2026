"""Matched molecular-pair fragments for context-aware analog editing."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable


MMPA_CUT_PATTERN = "[#6+0;!$(*=,#[!#6])]!@!=!#[*]"


@dataclass(frozen=True)
class FragmentSplit:
    core: str
    substituent: str
    context: str
    core_heavy_atoms: int
    substituent_heavy_atoms: int


@dataclass(frozen=True)
class FragmentSubstituent:
    smiles: str
    support: int


@dataclass(frozen=True)
class FragmentVocabulary:
    contexts: dict[str, tuple[FragmentSubstituent, ...]]
    metadata: dict

    def to_dict(self) -> dict:
        return {
            "contexts": {
                context: [
                    {
                        "smiles": substituent.smiles,
                        "support": substituent.support,
                    }
                    for substituent in substituents
                ]
                for context, substituents in self.contexts.items()
            },
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict) -> FragmentVocabulary:
        contexts = {
            str(context): tuple(
                FragmentSubstituent(
                    smiles=str(item["smiles"]),
                    support=int(item["support"]),
                )
                for item in items
            )
            for context, items in data.get("contexts", {}).items()
        }
        return cls(
            contexts=contexts,
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class FragmentCandidate:
    smiles: str
    formula: str
    mass: float
    steps: int
    transforms: tuple[str, ...]
    support: int
    core: str
    from_substituent: str
    to_substituent: str


def attachment_context(core_smiles: str) -> str | None:
    """Describe the atom and bond used to attach a substituent to a core."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(str(core_smiles))
    if molecule is None:
        return None
    dummies = [
        atom for atom in molecule.GetAtoms() if atom.GetAtomicNum() == 0
    ]
    if len(dummies) != 1:
        return None
    bonds = list(dummies[0].GetBonds())
    neighbors = list(dummies[0].GetNeighbors())
    if len(bonds) != 1 or len(neighbors) != 1:
        return None
    neighbor = neighbors[0]
    bond = bonds[0]
    return (
        f"{neighbor.GetSymbol()}|{int(neighbor.GetIsAromatic())}|"
        f"{bond.GetBondTypeAsDouble():.1f}|{neighbor.GetDegree()}|"
        f"{neighbor.GetFormalCharge()}"
    )


def _fragment_has_one_dummy(molecule) -> bool:
    return sum(
        atom.GetAtomicNum() == 0 for atom in molecule.GetAtoms()
    ) == 1


def single_cut_splits(
    smiles: str,
    *,
    min_core_heavy_atoms: int = 5,
    max_substituent_heavy_atoms: int = 8,
) -> list[FragmentSplit]:
    """Return one-cut core/substituent splits in both orientations."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMMPA

    RDLogger.DisableLog("rdApp.*")
    if min_core_heavy_atoms < 1:
        raise ValueError("min_core_heavy_atoms must be positive")
    if max_substituent_heavy_atoms < 1:
        raise ValueError("max_substituent_heavy_atoms must be positive")

    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        return []

    splits: dict[tuple[str, str, str, int, int], FragmentSplit] = {}
    for _, side in rdMMPA.FragmentMol(
        molecule,
        1,
        20,
        MMPA_CUT_PATTERN,
        True,
    ):
        if side is None:
            continue
        parts = Chem.GetMolFrags(side, asMols=True, sanitizeFrags=True)
        if len(parts) != 2:
            continue
        for core_index, substituent_index in ((0, 1), (1, 0)):
            core = parts[core_index]
            substituent = parts[substituent_index]
            if not _fragment_has_one_dummy(core):
                continue
            if not _fragment_has_one_dummy(substituent):
                continue
            core_heavy = core.GetNumHeavyAtoms()
            substituent_heavy = substituent.GetNumHeavyAtoms()
            if core_heavy < min_core_heavy_atoms:
                continue
            if substituent_heavy > max_substituent_heavy_atoms:
                continue
            core_smiles = Chem.MolToSmiles(core, canonical=True)
            substituent_smiles = Chem.MolToSmiles(
                substituent,
                canonical=True,
            )
            context = attachment_context(core_smiles)
            if context is None:
                continue
            fragment_split = FragmentSplit(
                core=core_smiles,
                substituent=substituent_smiles,
                context=context,
                core_heavy_atoms=core_heavy,
                substituent_heavy_atoms=substituent_heavy,
            )
            splits[
                (
                    fragment_split.core,
                    fragment_split.substituent,
                    fragment_split.context,
                    fragment_split.core_heavy_atoms,
                    fragment_split.substituent_heavy_atoms,
                )
            ] = fragment_split
    return sorted(
        splits.values(),
        key=lambda item: (
            item.context,
            item.core,
            item.substituent,
        ),
    )


def count_fragment_substituents(
    smiles: str | Iterable[str],
    *,
    min_core_heavy_atoms: int = 5,
    max_substituent_heavy_atoms: int = 8,
) -> dict[str, Counter[str]]:
    """Count each context/substituent pair once per input molecule."""
    values = [smiles] if isinstance(smiles, str) else smiles
    counts: dict[str, Counter[str]] = {}
    for value in values:
        seen: set[tuple[str, str]] = set()
        for split in single_cut_splits(
            str(value),
            min_core_heavy_atoms=min_core_heavy_atoms,
            max_substituent_heavy_atoms=max_substituent_heavy_atoms,
        ):
            key = (split.context, split.substituent)
            if key in seen:
                continue
            seen.add(key)
            counts.setdefault(split.context, Counter())[
                split.substituent
            ] += 1
    return counts


def merge_fragment_counts(
    parts: list[dict[str, Counter[str]]],
) -> dict[str, Counter[str]]:
    """Additively merge vocabulary counts from worker chunks."""
    merged: dict[str, Counter[str]] = {}
    for part in parts:
        for context, counts in part.items():
            merged.setdefault(context, Counter()).update(counts)
    return merged


def build_fragment_vocabulary(
    counts: dict[str, Counter[str]],
    *,
    min_support: int,
    top_k_per_context: int,
    metadata: dict,
) -> FragmentVocabulary:
    """Filter raw counts into a deterministic context vocabulary."""
    if min_support < 1:
        raise ValueError("min_support must be positive")
    if top_k_per_context < 1:
        raise ValueError("top_k_per_context must be positive")

    filtered: dict[str, tuple[FragmentSubstituent, ...]] = {}
    for context in sorted(counts):
        entries = [
            FragmentSubstituent(smiles=smiles, support=int(support))
            for smiles, support in counts[context].items()
            if support >= min_support
        ]
        entries.sort(key=lambda item: (-item.support, item.smiles))
        if entries:
            filtered[context] = tuple(entries[:top_k_per_context])
    return FragmentVocabulary(
        contexts=filtered,
        metadata=dict(metadata),
    )


def derive_fragment_candidates(
    parent_smiles: str,
    target_mass: float,
    vocabulary: FragmentVocabulary,
    *,
    tol_da: float,
    max_candidates: int = 100,
    target_formula: str | None = None,
) -> list[FragmentCandidate]:
    """Replace a parent substituent with compatible vocabulary fragments."""
    import math

    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    if not math.isfinite(target_mass) or target_mass <= 0:
        raise ValueError("target_mass must be finite and positive")
    if not math.isfinite(tol_da) or tol_da < 0:
        raise ValueError("tol_da must be finite and non-negative")
    if max_candidates <= 0:
        raise ValueError("max_candidates must be positive")
    parent = Chem.MolFromSmiles(str(parent_smiles))
    if parent is None:
        return []

    found: dict[str, FragmentCandidate] = {}
    for split in single_cut_splits(parent_smiles):
        core = Chem.MolFromSmiles(split.core)
        if core is None:
            continue
        for replacement in vocabulary.contexts.get(split.context, ()):
            if replacement.smiles == split.substituent:
                continue
            substituent = Chem.MolFromSmiles(replacement.smiles)
            if substituent is None:
                continue
            try:
                product = Chem.molzip(Chem.Mol(core), substituent)
                Chem.SanitizeMol(product)
                smiles = Chem.MolToSmiles(product, canonical=True)
            except Exception:
                continue
            formula = CalcMolFormula(product)
            if target_formula is not None and formula != target_formula:
                continue
            mass = float(Descriptors.ExactMolWt(product))
            if abs(mass - target_mass) > tol_da + 1e-9:
                continue
            previous = found.get(smiles)
            if previous is not None and previous.support >= replacement.support:
                continue
            found[smiles] = FragmentCandidate(
                smiles=smiles,
                formula=formula,
                mass=mass,
                steps=1,
                transforms=(
                    f"fragment:{split.substituent}->{replacement.smiles}",
                ),
                support=replacement.support,
                core=split.core,
                from_substituent=split.substituent,
                to_substituent=replacement.smiles,
            )

    ranked = sorted(
        found.values(),
        key=lambda item: (
            -item.support,
            abs(item.mass - target_mass),
            item.smiles,
        ),
    )
    return ranked[:max_candidates]
