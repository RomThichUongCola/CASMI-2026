"""Runtime-safe fusion of a generated Class-3 report into a submission.

The report is produced from the live test spectra, so the function never
depends on a molecule-id lookup table. It protects the existing leader,
revalidates candidate identity and mass with the active RDKit build, and
fuses the generated tail with reciprocal-rank fusion.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from functools import lru_cache
import math

import pandas as pd


@lru_cache(maxsize=200_000)
def _metric_key(smiles: str) -> str | None:
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.MolStandardize import rdMolStandardize

        RDLogger.DisableLog("rdApp.*")
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            return None
        Chem.RemoveStereochemistry(molecule)
        try:
            molecule = rdMolStandardize.TautomerEnumerator().Canonicalize(
                molecule
            )
        except Exception:
            # Older RDKit deployments can expose a broken enumerator binding.
            pass
        key = Chem.MolToInchiKey(molecule)
        return key[:14] if key else None
    except Exception:
        return None


@lru_cache(maxsize=200_000)
def _exact_mass(smiles: str) -> float | None:
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors

        RDLogger.DisableLog("rdApp.*")
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            return None
        value = float(Descriptors.ExactMolWt(molecule))
        return value if math.isfinite(value) and value > 0 else None
    except Exception:
        return None


def _valid_mass(smiles: str, target_mass: float, ppm: float) -> bool:
    mass = _exact_mass(smiles)
    if mass is None:
        return False
    return abs(mass - target_mass) / target_mass * 1e6 <= ppm + 1e-9


def _coerce_library_scores(values: Mapping | None) -> dict[str, float]:
    if not isinstance(values, Mapping):
        return {}
    output: dict[str, float] = {}
    for molecule_id, value in values.items():
        try:
            score = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(score):
            output[str(molecule_id)] = score
    return output


def _report_rows(report: Mapping) -> dict[str, Mapping]:
    output: dict[str, Mapping] = {}
    for row in report.get("rows", []) if isinstance(report, Mapping) else []:
        if not isinstance(row, Mapping):
            continue
        molecule_id = row.get("molecule_id", row.get("key"))
        if molecule_id is None or not str(molecule_id):
            continue
        output[str(molecule_id)] = row
    return output


def _fuse(
    original: list[str],
    channel_candidates: list[Mapping],
    *,
    target_mass: float,
    base_weight: float,
    rank_constant: float,
    ppm: float,
    preserve_top: int,
    limit: int,
) -> tuple[list[str], dict]:
    if not 0.0 <= base_weight <= 1.0:
        raise ValueError("base_weight must be between 0 and 1")
    if rank_constant < 0:
        raise ValueError("rank_constant must be non-negative")
    if ppm < 0 or not math.isfinite(ppm):
        raise ValueError("ppm must be finite and non-negative")
    if limit < 1 or limit > 25:
        raise ValueError("limit must be between 1 and 25")
    if preserve_top < 0 or preserve_top > limit:
        raise ValueError("preserve_top must be within the limit")

    scores: dict[str, float] = defaultdict(float)
    smiles_by_key: dict[str, str] = {}
    base_keys: list[str] = []
    base_rank_by_key: dict[str, int] = {}
    for rank, smiles in enumerate(original, start=1):
        key = _metric_key(smiles)
        if key is None:
            continue
        if key not in base_rank_by_key:
            base_rank_by_key[key] = rank
            base_keys.append(key)
            smiles_by_key.setdefault(key, smiles)
        scores[key] += base_weight / (rank_constant + rank)

    channel_keys: list[str] = []
    rejected_identity = 0
    rejected_mass = 0
    for rank, candidate in enumerate(channel_candidates, start=1):
        smiles = str(candidate.get("smiles", ""))
        key = _metric_key(smiles)
        if key is None:
            rejected_identity += 1
            continue
        if key in channel_keys:
            continue
        if not _valid_mass(smiles, target_mass, ppm):
            rejected_mass += 1
            continue
        channel_keys.append(key)
        smiles_by_key.setdefault(key, smiles)
        scores[key] += (1.0 - base_weight) / (rank_constant + rank)

    prefix_keys = base_keys[:preserve_top]
    output_keys = list(prefix_keys)
    used = set(prefix_keys)
    for key in sorted(scores, key=lambda item: (-scores[item], item)):
        if key in used:
            continue
        used.add(key)
        output_keys.append(key)
        if len(output_keys) >= limit:
            break
    output = [smiles_by_key[key] for key in output_keys if key in smiles_by_key]
    return output, {
        "base_keys": len(base_keys),
        "channel_keys": len(channel_keys),
        "new_keys": len(set(channel_keys) - set(base_keys)),
        "rejected_identity": rejected_identity,
        "rejected_mass": rejected_mass,
        "output": len(output),
    }


def apply_report(
    submission: pd.DataFrame,
    report: Mapping,
    *,
    library_scores: Mapping | None,
    library_tau: float = 0.9,
    base_weight: float = 0.5,
    rank_constant: float = 2.0,
    preserve_top: int = 1,
    ppm: float = 10.0,
    limit: int = 25,
) -> tuple[pd.DataFrame, list[dict]]:
    """Fuse generated report candidates into weak-library submission rows."""
    if list(submission.columns) != ["molecule_id", "smiles"]:
        raise ValueError("submission must contain molecule_id and smiles")
    scores = _coerce_library_scores(library_scores)
    rows_by_id = _report_rows(report)

    revised: list[str] = []
    audits: list[dict] = []
    for row in submission.itertuples(index=False):
        molecule_id = str(row.molecule_id)
        original = [value for value in str(row.smiles).split(";") if value]
        audit = {
            "molecule_id": molecule_id,
            "library_max": scores.get(molecule_id),
            "status": "not_applied",
        }
        library_value = scores.get(molecule_id)
        if library_value is None:
            audit["status"] = "missing_base"
            revised.append(";".join(original))
            audits.append(audit)
            continue
        if not math.isfinite(float(library_value)):
            audit["status"] = "invalid_library"
            revised.append(";".join(original))
            audits.append(audit)
            continue
        if float(library_value) >= library_tau:
            audit["status"] = "library_gate"
            revised.append(";".join(original))
            audits.append(audit)
            continue

        report_row = rows_by_id.get(molecule_id)
        if report_row is None:
            audit["status"] = "no_channel"
            revised.append(";".join(original))
            audits.append(audit)
            continue
        try:
            target_mass = float(report_row["neutral_mass"])
        except (KeyError, TypeError, ValueError):
            target_mass = float("nan")
        candidates = report_row.get("generated_top25") or []
        if (
            not math.isfinite(target_mass)
            or target_mass <= 0
            or not isinstance(candidates, list)
        ):
            audit["status"] = "invalid_mass"
            revised.append(";".join(original))
            audits.append(audit)
            continue

        output, fusion = _fuse(
            original,
            candidates,
            target_mass=target_mass,
            base_weight=base_weight,
            rank_constant=rank_constant,
            ppm=ppm,
            preserve_top=preserve_top,
            limit=limit,
        )
        audit.update(fusion)
        if not output:
            output = original
            audit["status"] = "empty_fallback"
        elif output != original:
            audit["status"] = "changed"
        revised.append(";".join(output))
        audits.append(audit)

    result = submission.copy()
    result["smiles"] = revised
    return result, audits

