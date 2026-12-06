"""Conservative tail-only candidate injection for Class-3 lists.

The helper deliberately changes only the movable tail of a ranked list.  It
recomputes the metric identity from SMILES, enforces the requested mass shell,
and combines donor ranks with reciprocal-rank fusion.  The frozen prefix is
returned unchanged in order and is never displaced by a donor candidate.
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import math
from typing import Any, Iterable, Sequence


@lru_cache(maxsize=1)
def _tautomer_enumerator():
    from rdkit.Chem.MolStandardize import rdMolStandardize

    return rdMolStandardize.TautomerEnumerator()


@lru_cache(maxsize=200_000)
def standardized_key14(smiles: str) -> str | None:
    """Return the evaluator-style tautomer-standardized InChIKey14."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        return None
    try:
        Chem.RemoveStereochemistry(molecule)
        try:
            molecule = _tautomer_enumerator().Canonicalize(molecule)
        except Exception:
            # Older RDKit builds can expose an incompatible binding.
            pass
        key = Chem.MolToInchiKey(molecule)
    except Exception:
        return None
    return key[:14] if key else None


@lru_cache(maxsize=200_000)
def _exact_mass(smiles: str) -> float | None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors

    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        return None
    try:
        value = float(Descriptors.ExactMolWt(molecule))
    except Exception:
        return None
    return value if math.isfinite(value) else None


def _prepare_candidate(
    candidate: dict[str, Any],
    *,
    target_mass: float | None,
    ppm: float,
) -> tuple[dict[str, Any] | None, str | None]:
    """Copy one candidate after identity and mass validation."""
    if not isinstance(candidate, dict):
        return None, "invalid"
    smiles = candidate.get("smiles")
    if not isinstance(smiles, str) or not smiles:
        return None, "invalid"
    key = standardized_key14(smiles)
    if key is None:
        return None, "invalid"
    if target_mass is not None:
        mass = _exact_mass(smiles)
        if mass is None or mass <= 0:
            return None, "invalid"
        tolerance = float(target_mass) * float(ppm) * 1e-6
        if abs(mass - float(target_mass)) > tolerance + 1e-9:
            return None, "mass"
    prepared = dict(candidate)
    prepared["key"] = key
    return prepared, None


def inject_tail_candidates(
    base_candidates: Sequence[dict[str, Any]],
    donor_lists: Iterable[Sequence[dict[str, Any]]],
    target_mass: float | None,
    *,
    preserve_top: int = 19,
    tail_size: int = 6,
    ppm: float = 10.0,
    donor_weight: float = 0.8,
    rank_constant: float = 2.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Merge donor candidates into slots after ``preserve_top``.

    ``target_mass=None`` is intended for ordering unit tests or callers that
    validate mass separately.  Production callers should pass the neutral mass
    and keep ``ppm`` at the empirical gate value.
    """
    if preserve_top < 0:
        raise ValueError("preserve_top must be non-negative")
    if tail_size < 0:
        raise ValueError("tail_size must be non-negative")
    if preserve_top + tail_size > 25:
        raise ValueError("preserve_top + tail_size must not exceed 25")
    if not math.isfinite(float(ppm)) or ppm < 0:
        raise ValueError("ppm must be finite and non-negative")
    if not math.isfinite(float(donor_weight)) or donor_weight < 0:
        raise ValueError("donor_weight must be finite and non-negative")
    if not math.isfinite(float(rank_constant)) or rank_constant < 0:
        raise ValueError("rank_constant must be finite and non-negative")

    base = list(base_candidates)
    frozen: list[dict[str, Any]] = []
    frozen_keys: set[str] = set()
    audit = {
        "frozen": 0,
        "injected": 0,
        "base_tail": 0,
        "rejected_invalid": 0,
        "rejected_mass": 0,
        "deduplicated": 0,
    }

    for index, candidate in enumerate(base[:preserve_top]):
        prepared, reason = _prepare_candidate(
            candidate,
            target_mass=target_mass,
            ppm=ppm,
        )
        if prepared is None:
            if reason == "mass":
                raise ValueError(f"frozen candidate {index} is outside mass shell")
            raise ValueError(f"frozen candidate {index} is invalid")
        key = prepared["key"]
        if key in frozen_keys:
            raise ValueError(f"duplicate identity in frozen prefix at index {index}")
        frozen_keys.add(key)
        frozen.append(prepared)
    audit["frozen"] = len(frozen)

    candidates: dict[str, dict[str, Any]] = {}
    base_scores: dict[str, float] = {}
    base_tail_keys: set[str] = set()

    def add_candidate(
        candidate: dict[str, Any],
        score: float,
        score_map: dict[str, float],
    ) -> None:
        prepared, reason = _prepare_candidate(
            candidate,
            target_mass=target_mass,
            ppm=ppm,
        )
        if prepared is None:
            audit[f"rejected_{reason}"] += 1
            return
        key = prepared["key"]
        if key in frozen_keys:
            audit["deduplicated"] += 1
            return
        if key not in candidates:
            candidates[key] = prepared
        score_map[key] = max(score_map.get(key, 0.0), float(score))

    for rank, candidate in enumerate(base[preserve_top:], start=preserve_top + 1):
        add_candidate(
            candidate,
            1.0 / (rank_constant + rank),
            base_scores,
        )
    base_tail_keys = set(base_scores)
    audit["base_tail"] = len(base_tail_keys)

    donor_scores: dict[str, float] = defaultdict(float)
    for donor in donor_lists:
        seen_in_donor: set[str] = set()
        for rank, candidate in enumerate(donor, start=1):
            prepared, reason = _prepare_candidate(
                candidate,
                target_mass=target_mass,
                ppm=ppm,
            )
            if prepared is None:
                audit[f"rejected_{reason}"] += 1
                continue
            key = prepared["key"]
            if key in frozen_keys:
                audit["deduplicated"] += 1
                continue
            if key in seen_in_donor:
                audit["deduplicated"] += 1
                continue
            seen_in_donor.add(key)
            donor_scores[key] += 1.0 / (rank_constant + rank)
            if key not in candidates:
                candidates[key] = prepared

    combined_scores: dict[str, float] = {}
    for key, candidate in candidates.items():
        combined_scores[key] = max(
            base_scores.get(key, 0.0),
            float(donor_weight) * float(donor_scores.get(key, 0.0)),
        )

    ordered = sorted(
        candidates,
        key=lambda key: (-combined_scores[key], key),
    )
    selected = ordered[:tail_size]
    result = list(frozen)
    for key in selected:
        candidate = dict(candidates[key])
        candidate["score"] = combined_scores[key]
        result.append(candidate)
    audit["injected"] = sum(key not in base_tail_keys for key in selected)
    return result, audit

