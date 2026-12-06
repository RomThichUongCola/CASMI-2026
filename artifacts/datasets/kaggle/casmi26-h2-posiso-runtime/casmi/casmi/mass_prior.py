"""Conservative precursor-mass rank-1 correction.

The rule is intentionally small: when the current leader is outside a
precursor-mass window, a candidate at rank 2 or 3 that is close to the
instrument's observed neutral mass may take the lead.  The old leader moves to
the candidate's former slot, so the candidate set is unchanged.

This is a physical prior, not a learned ranker.  It is used only when the
pipeline has no strong spectral-library answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math


@dataclass(frozen=True)
class MassPriorConfig:
    center_ppm: float = -1.5
    free_ppm: float = 3.0
    leader_off_ppm: float = 5.0
    library_tau: float = 0.9
    search_ranks: int = 3
    min_sources: int = 0


@lru_cache(maxsize=200_000)
def exact_mass(smiles: str) -> float | None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors

    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        return None
    try:
        return float(Descriptors.ExactMolWt(molecule))
    except Exception:
        return None


def ppm_error(
    smiles: str,
    neutral_mass: float,
) -> float | None:
    mass = exact_mass(smiles)
    if mass is None or not math.isfinite(float(neutral_mass)):
        return None
    if float(neutral_mass) <= 0:
        return None
    return (mass - float(neutral_mass)) / float(neutral_mass) * 1e6


def apply_from_ppm(
    candidates: list[str],
    mass_ppm: list[float | None],
    library_max: float | None,
    config: MassPriorConfig = MassPriorConfig(),
    source_counts: list[int] | None = None,
) -> tuple[list[str], dict]:
    """Apply the mass rule using precomputed signed ppm values."""
    if source_counts is not None and len(source_counts) != len(candidates):
        raise ValueError("source_counts must align with candidates")
    if len(candidates) < 2:
        return list(candidates), {
            "status": "too_short",
            "leader_move": False,
            "leader_ppm": mass_ppm[0] if mass_ppm else None,
            "source_count": source_counts[0] if source_counts else None,
        }
    if library_max is not None and float(library_max) >= config.library_tau:
        return list(candidates), {
            "status": "library_gate",
            "leader_move": False,
            "leader_ppm": mass_ppm[0] if mass_ppm else None,
            "source_count": source_counts[0] if source_counts else None,
        }
    leader_ppm = mass_ppm[0]
    if leader_ppm is None or not math.isfinite(float(leader_ppm)):
        return list(candidates), {
            "status": "invalid_leader",
            "leader_move": False,
            "leader_ppm": leader_ppm,
            "source_count": source_counts[0] if source_counts else None,
        }
    leader_error = abs(float(leader_ppm) - config.center_ppm)
    if leader_error <= config.leader_off_ppm:
        return list(candidates), {
            "status": "leader_close",
            "leader_move": False,
            "leader_ppm": leader_ppm,
            "source_count": source_counts[0] if source_counts else None,
        }
    choices: list[tuple[float, int, float]] = []
    upper = min(config.search_ranks, len(candidates))
    for zero_based in range(1, upper):
        value = mass_ppm[zero_based]
        if value is None or not math.isfinite(float(value)):
            continue
        if (
            source_counts is not None
            and int(source_counts[zero_based]) < config.min_sources
        ):
            continue
        error = abs(float(value) - config.center_ppm)
        if error <= config.free_ppm:
            choices.append((error, zero_based, float(value)))
    if not choices:
        return list(candidates), {
            "status": "no_close_tail_candidate",
            "leader_move": False,
            "leader_ppm": leader_ppm,
            "source_count": source_counts[0] if source_counts else None,
        }
    _error, swap_index, swap_ppm = min(choices)
    output = list(candidates)
    output[0], output[swap_index] = output[swap_index], output[0]
    return output, {
        "status": "moved",
        "leader_move": True,
        "leader_ppm": leader_ppm,
        "replacement_ppm": swap_ppm,
        "swap_index": swap_index,
        "leader_error_ppm": leader_error,
        "source_count": int(source_counts[swap_index]) if source_counts else None,
    }


def apply_mass_prior(
    candidates: list[str],
    neutral_mass: float,
    library_max: float | None = None,
    config: MassPriorConfig = MassPriorConfig(),
    source_counts: list[int] | None = None,
) -> tuple[list[str], dict]:
    values = [
        ppm_error(candidate, float(neutral_mass))
        for candidate in candidates
    ]
    return apply_from_ppm(
        candidates,
        values,
        library_max,
        config,
        source_counts=source_counts,
    )
