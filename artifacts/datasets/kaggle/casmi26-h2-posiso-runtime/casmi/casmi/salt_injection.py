"""Tail-only injection of sodium-salt candidates.

The spectrum-to-structure channel is trained mostly on neutral, single-component
molecules.  Sodium salts can therefore be absent from its formula candidates
even when the precursor mass is accurate.  This helper adds a small number of
public sodium-salt structures to the movable tail while leaving the high-rank
prefix untouched.
"""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

from .chem import FormulaError, monoisotopic_mass, parse_formula
from .tail_injection import standardized_key14

__all__ = [
    "inject_sodium_salts",
    "sodium_formula_count",
    "standardized_key14",
]


def sodium_formula_count(formula: Any) -> int:
    """Return the number of sodium atoms in a flat molecular formula."""
    if not isinstance(formula, str) or not formula.strip():
        return 0
    try:
        return int(parse_formula(formula).get("Na", 0))
    except (FormulaError, TypeError, ValueError):
        return 0


def _candidate_mass(candidate: dict[str, Any]) -> float | None:
    value = candidate.get("exact_mass")
    if value is None:
        formula = candidate.get("formula")
        if isinstance(formula, str):
            value = monoisotopic_mass(formula)
    try:
        mass = float(value)
    except (TypeError, ValueError):
        return None
    return mass if math.isfinite(mass) and mass > 0 else None


def _base_key(candidate: dict[str, Any]) -> str | None:
    precomputed = _precomputed_key(candidate)
    if precomputed is not None:
        return precomputed
    smiles = candidate.get("smiles")
    if isinstance(smiles, str) and smiles:
        key = standardized_key14(smiles)
        if key is not None:
            return key
    value = candidate.get("key")
    return str(value) if value is not None and str(value) else None


_INCHI14 = re.compile(r"^[A-Z0-9]{14}$")


def _precomputed_key(candidate: dict[str, Any]) -> str | None:
    for field in ("key", "candidate_key", "metric_key"):
        value = candidate.get(field)
        if isinstance(value, str) and _INCHI14.fullmatch(value):
            return value
    return None


def inject_sodium_salts(
    base_candidates: Sequence[dict[str, Any]],
    salt_candidates: Sequence[dict[str, Any]],
    target_mass: float,
    *,
    preserve_top: int = 19,
    max_candidates: int = 2,
    ppm: float = 2.0,
    limit: int = 25,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Insert at most two accurate sodium-salt candidates into the list tail.

    The first ``preserve_top`` entries are copied unchanged.  Eligible sodium
    candidates must contain exactly one sodium atom and fall within ``ppm`` of
    the query-derived neutral mass.  Existing candidates are retained in their
    original order until ``limit`` is reached.
    """
    if preserve_top < 0:
        raise ValueError("preserve_top must be non-negative")
    if max_candidates < 0:
        raise ValueError("max_candidates must be non-negative")
    if limit < 1:
        raise ValueError("limit must be positive")
    if preserve_top > limit:
        raise ValueError("preserve_top must not exceed limit")
    if not math.isfinite(float(ppm)) or ppm < 0:
        raise ValueError("ppm must be finite and non-negative")
    try:
        target = float(target_mass)
    except (TypeError, ValueError) as exc:
        raise ValueError("target_mass must be finite") from exc
    if not math.isfinite(target) or target <= 0:
        raise ValueError("target_mass must be finite and positive")

    base = list(base_candidates)
    prefix = base[:preserve_top]
    audit = {
        "sodium_pool": len(salt_candidates),
        "eligible": 0,
        "selected": 0,
        "injected": 0,
        "rejected_formula": 0,
        "rejected_mass": 0,
        "rejected_invalid": 0,
        "deduplicated": 0,
        "dropped_base": 0,
        "prefix_changed": 0,
    }

    eligible: list[tuple[float, str, dict[str, Any]]] = []
    seen_donors: set[str] = set()
    tolerance = target * float(ppm) * 1e-6 + 1e-12
    for candidate in salt_candidates:
        if not isinstance(candidate, dict):
            audit["rejected_invalid"] += 1
            continue
        if sodium_formula_count(candidate.get("formula")) != 1:
            audit["rejected_formula"] += 1
            continue
        smiles = candidate.get("smiles")
        if not isinstance(smiles, str) or not smiles:
            audit["rejected_invalid"] += 1
            continue
        key = _precomputed_key(candidate) or standardized_key14(smiles)
        mass = _candidate_mass(candidate)
        if key is None or mass is None:
            audit["rejected_invalid"] += 1
            continue
        error = abs(mass - target)
        if error > tolerance:
            audit["rejected_mass"] += 1
            continue
        if key in seen_donors:
            audit["deduplicated"] += 1
            continue
        seen_donors.add(key)
        prepared = dict(candidate)
        prepared["key"] = key
        prepared["mass_error_ppm"] = error / target * 1e6
        eligible.append((error, key, prepared))

    audit["eligible"] = len(eligible)
    eligible.sort(key=lambda item: (item[0], item[1]))

    used_keys = {
        key
        for candidate in base
        if isinstance(candidate, dict)
        for key in [_base_key(candidate)]
        if key is not None
    }
    selected: list[dict[str, Any]] = []
    for _error, key, candidate in eligible:
        if key in used_keys:
            audit["deduplicated"] += 1
            continue
        selected.append(candidate)
        used_keys.add(key)
        if len(selected) >= max_candidates:
            break
    audit["selected"] = len(selected)
    audit["injected"] = len(selected)

    result = list(prefix)
    result.extend(selected)
    for candidate in base[preserve_top:]:
        if len(result) >= limit:
            audit["dropped_base"] += 1
            continue
        key = _base_key(candidate) if isinstance(candidate, dict) else None
        if key is not None and key in {
            item.get("key") for item in result[len(prefix) :] if item.get("key")
        }:
            audit["deduplicated"] += 1
            continue
        result.append(candidate)
        if key is not None:
            used_keys.add(key)

    audit["prefix_changed"] = int(result[: len(prefix)] != prefix)
    return result, audit
