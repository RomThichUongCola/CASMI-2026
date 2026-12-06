"""Guarded Class-2 rank-1 mass correction using honest source support.

Only the base submission and engine2 candidate lists may support a rank-2/3
candidate. The overlay changes no candidate identity and requires
``library_max < 0.9``. Prefusion, PubChem, base-tail, and fusion-overflow
membership are deliberately excluded from the source count.
"""

from __future__ import annotations

from functools import lru_cache
import glob
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd


C2_HONEST_CENTER_PPM = float(globals().get("C2_HONEST_CENTER_PPM", -1.5))
C2_HONEST_FREE_PPM = float(globals().get("C2_HONEST_FREE_PPM", 3.0))
C2_HONEST_LEADER_OFF_PPM = float(
    globals().get("C2_HONEST_LEADER_OFF_PPM", 5.0)
)
C2_HONEST_LIBRARY_TAU = float(
    globals().get("C2_HONEST_LIBRARY_TAU", 0.9)
)
C2_HONEST_SEARCH_RANKS = int(
    globals().get("C2_HONEST_SEARCH_RANKS", 3)
)
C2_HONEST_MIN_SOURCES = int(
    globals().get("C2_HONEST_MIN_SOURCES", 2)
)
C2_HONEST_SOURCE_NAMES = ("base", "engine2")
_HONEST_TAUTOMER = None


def _honest_tautomer_enumerator():
    """Build the RDKit enumerator once; creating it per candidate is very slow."""
    global _HONEST_TAUTOMER
    if _HONEST_TAUTOMER is None:
        from rdkit.Chem.MolStandardize import rdMolStandardize

        _HONEST_TAUTOMER = rdMolStandardize.TautomerEnumerator()
    return _HONEST_TAUTOMER


@lru_cache(maxsize=200_000)
def _honest_metric_key(smiles):
    try:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            return None
        Chem.RemoveStereochemistry(molecule)
        molecule = _honest_tautomer_enumerator().Canonicalize(molecule)
        key = Chem.MolToInchiKey(molecule)
        return key[:14] if key else None
    except Exception:
        return None


@lru_cache(maxsize=200_000)
def _honest_quick_key(smiles):
    """Return a cheap canonical identity used for the common exact-match case."""
    try:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            return None
        Chem.RemoveStereochemistry(molecule)
        return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=False)
    except Exception:
        return None


@lru_cache(maxsize=200_000)
def _honest_exact_mass(smiles):
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors

        RDLogger.DisableLog("rdApp.*")
        molecule = Chem.MolFromSmiles(str(smiles))
        return float(Descriptors.ExactMolWt(molecule)) if molecule is not None else None
    except Exception:
        return None


def _rank_map(values):
    output = {}
    for rank, smiles in enumerate(values or [], start=1):
        identity = _honest_metric_key(smiles)
        if identity is not None and identity not in output:
            output[identity] = rank
    return output


def _source_contains(identity, quick_identity, values):
    """Check source membership without tautomerizing every source candidate."""
    if identity is None:
        return False
    if quick_identity is not None:
        for smiles in values or []:
            if _honest_quick_key(smiles) == quick_identity:
                return True
    for smiles in values or []:
        if _honest_metric_key(smiles) == identity:
            return True
    return False


def _apply_honest_mass_prior(
    original,
    source_lists,
    neutral_mass,
    *,
    library_max=None,
    center_ppm=None,
    free_ppm=None,
    leader_off_ppm=None,
    library_tau=None,
    search_ranks=None,
    min_sources=None,
):
    output = list(original or [])
    config = {
        "center_ppm": (
            C2_HONEST_CENTER_PPM if center_ppm is None else float(center_ppm)
        ),
        "free_ppm": C2_HONEST_FREE_PPM if free_ppm is None else float(free_ppm),
        "leader_off_ppm": (
            C2_HONEST_LEADER_OFF_PPM
            if leader_off_ppm is None
            else float(leader_off_ppm)
        ),
        "library_tau": (
            C2_HONEST_LIBRARY_TAU if library_tau is None else float(library_tau)
        ),
        "search_ranks": (
            C2_HONEST_SEARCH_RANKS if search_ranks is None else int(search_ranks)
        ),
        "min_sources": (
            C2_HONEST_MIN_SOURCES if min_sources is None else int(min_sources)
        ),
    }
    audit = {
        "status": "not_applied",
        "leader_move": False,
        "source_count": None,
        "source_names": list(C2_HONEST_SOURCE_NAMES),
        **config,
    }
    if len(output) < 2:
        audit["status"] = "too_short"
        return output, audit
    try:
        neutral_mass = float(neutral_mass)
    except (TypeError, ValueError):
        audit["status"] = "invalid_neutral_mass"
        return output, audit
    if not math.isfinite(neutral_mass) or neutral_mass <= 0:
        audit["status"] = "invalid_neutral_mass"
        return output, audit
    if library_max is not None:
        try:
            library_max = float(library_max)
        except (TypeError, ValueError):
            library_max = None
    if library_max is not None and library_max >= config["library_tau"]:
        audit["status"] = "library_gate"
        return output, audit

    upper = min(config["search_ranks"], len(output))
    candidate_ppm = []
    for index, smiles in enumerate(output[:upper]):
        mass = _honest_exact_mass(smiles)
        ppm = (
            (mass - neutral_mass) / neutral_mass * 1e6
            if mass is not None
            else None
        )
        candidate_ppm.append(ppm)
    leader_ppm = candidate_ppm[0]
    audit["leader_ppm"] = leader_ppm
    if leader_ppm is None or not math.isfinite(float(leader_ppm)):
        audit["status"] = "invalid_leader_mass"
        return output, audit
    leader_error = abs(float(leader_ppm) - config["center_ppm"])
    if leader_error <= config["leader_off_ppm"]:
        audit["status"] = "leader_close"
        return output, audit

    source_values = {
        name: list((source_lists or {}).get(name, []) or [])
        for name in C2_HONEST_SOURCE_NAMES
    }
    candidates = []
    for smiles, ppm in zip(output[:upper], candidate_ppm, strict=True):
        identity = _honest_metric_key(smiles)
        quick_identity = _honest_quick_key(smiles)
        sources = sum(
            _source_contains(identity, quick_identity, values)
            for values in source_values.values()
        )
        candidates.append((ppm, sources))
    leader_sources = candidates[0][1]
    audit["source_count"] = int(leader_sources)

    choices = []
    for index in range(1, upper):
        ppm, sources = candidates[index]
        if sources < config["min_sources"]:
            continue
        if ppm is None or not math.isfinite(float(ppm)):
            continue
        error = abs(float(ppm) - config["center_ppm"])
        if error <= config["free_ppm"]:
            choices.append((error, index, float(ppm), int(sources)))
    if not choices:
        audit["status"] = "no_supported_close_candidate"
        return output, audit
    _error, index, ppm, sources = min(choices)
    output[0], output[index] = output[index], output[0]
    audit.update(
        {
            "status": "moved",
            "leader_move": True,
            "swap_index": index,
            "replacement_ppm": ppm,
            "leader_error_ppm": leader_error,
            "source_count": sources,
        }
    )
    return output, audit


def _ratio(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def apply_c2_honest_mass_prior(
    *,
    submission_path,
    payload_path,
    feature_path,
    neutral_masses,
    audit_path,
    **config,
):
    submission_path = Path(submission_path)
    payload_path = Path(payload_path)
    feature_path = Path(feature_path)
    audit_path = Path(audit_path)
    submission = pd.read_csv(
        submission_path,
        dtype=str,
        keep_default_na=False,
    )
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    features = pd.read_parquet(
        feature_path,
        columns=["molecule_id", "library_max"],
    )
    library_max = {
        str(mid): float(value)
        for mid, value in features.groupby(
            "molecule_id",
            sort=False,
        ).library_max.max().items()
    }
    rows = []
    revised = []
    for row in submission.itertuples(index=False):
        molecule_id = str(row.molecule_id)
        original = [value for value in str(row.smiles).split(";") if value]
        engine2 = payload.get("engine2", {}).get(molecule_id, [])
        if isinstance(engine2, dict):
            engine2 = engine2.get("smiles", [])
        source_lists = {
            "base": original,
            "engine2": list(engine2 or []),
        }
        output, audit = _apply_honest_mass_prior(
            original,
            source_lists,
            neutral_masses.get(molecule_id),
            library_max=library_max.get(molecule_id),
            **config,
        )
        if sorted(output) != sorted(original):
            output = original
            audit.update(
                {
                    "status": "rejected_candidate_set_change",
                    "leader_move": False,
                }
            )
        rows.append({"molecule_id": molecule_id, **audit})
        revised.append(";".join(output))
    submission["smiles"] = revised
    assert list(submission.columns) == ["molecule_id", "smiles"]
    assert submission.molecule_id.is_unique
    assert submission.smiles.map(
        lambda value: 1 <= len(value.split(";")) <= 25
    ).all()
    report = {
        "experiment": "class2_honest_mass_prior",
        "rows": int(len(submission)),
        "leader_moves": int(sum(row["leader_move"] for row in rows)),
        "status_counts": {
            status: sum(row["status"] == status for row in rows)
            for status in sorted({row["status"] for row in rows})
        },
        "source_names": list(C2_HONEST_SOURCE_NAMES),
        "center_ppm": C2_HONEST_CENTER_PPM,
        "free_ppm": C2_HONEST_FREE_PPM,
        "leader_off_ppm": C2_HONEST_LEADER_OFF_PPM,
        "search_ranks": C2_HONEST_SEARCH_RANKS,
        "min_sources": C2_HONEST_MIN_SOURCES,
        "library_tau": C2_HONEST_LIBRARY_TAU,
        "candidate_set_unchanged": True,
    }
    temporary = submission_path.with_suffix(submission_path.suffix + ".tmp")
    submission.to_csv(temporary, index=False)
    os.replace(temporary, submission_path)
    audit_path.write_text(
        json.dumps({"report": report, "rows": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    print("CLASS2_HONEST_MASS", json.dumps(report))
    return report


def _neutral_masses_from_test(path):
    delta = {
        "[M+H]+": 1.007276466,
        "[M-H]-": -1.007276466,
        "[M+Na]+": 22.989221,
        "[M+NH4]+": 18.033828,
        "[M+K]+": 38.963161,
        "[M+CH2O2-H]-": 44.998206,
        "[M+HCOO]-": 44.998206,
        "[M+FA-H]-": 44.998206,
        "[M+Cl]-": 34.969396,
        "[M+H2O+H]+": 19.01839,
        "[M+H-H2O]+": -17.003289,
        "[M-H2O+H]+": -17.003289,
        "[M+CH3COO]-": 59.013851,
        "[M+Li]+": 7.015456,
        "[M]+": 0.0,
        "[M]-": 0.0,
    }
    frame = pd.read_parquet(
        path,
        columns=["molecule_id", "precursor_mz", "adduct"],
    )
    masses = pd.to_numeric(frame.precursor_mz, errors="coerce") - frame.adduct.map(
        delta
    )
    usable = masses.notna() & masses.gt(0)
    table = pd.DataFrame(
        {
            "molecule_id": frame.loc[usable, "molecule_id"].astype(str),
            "neutral_mass": masses.loc[usable],
        }
    )
    return {
        str(mid): float(value)
        for mid, value in table.groupby("molecule_id", sort=False)
        .neutral_mass.median()
        .items()
    }


def _apply_from_kaggle():
    submission = Path("/kaggle/working/submission.csv")
    payload = Path("/kaggle/working/e004_candidate_inputs.json")
    if not submission.is_file() or not payload.is_file():
        print("[class2-honest] submission or candidate payload missing; skipped")
        return
    feature_candidates = (
        "/kaggle/working/neural_candidate_features.parquet",
        "/kaggle/working/frozen_candidate_evidence.parquet",
    )
    feature = next(
        (Path(path) for path in feature_candidates if os.path.exists(path)),
        None,
    )
    if feature is None:
        print("[class2-honest] library feature artifact missing; skipped")
        return
    tests = glob.glob(
        "/kaggle/input/**/enveda-CASMI26-molecule-id-mass-spectra/test.parquet",
        recursive=True,
    )
    if not tests:
        tests = glob.glob("/kaggle/input/**/test.parquet", recursive=True)
    if not tests:
        print("[class2-honest] test.parquet missing; skipped")
        return
    apply_c2_honest_mass_prior(
        submission_path=submission,
        payload_path=payload,
        feature_path=feature,
        neutral_masses=_neutral_masses_from_test(tests[0]),
        audit_path="/kaggle/working/class2_honest_mass_audit.json",
    )


if Path("/kaggle/working").is_dir():
    try:
        _apply_from_kaggle()
    except Exception as exc:
        print(
            "[class2-honest] overlay failed; submission preserved:",
            repr(exc),
        )
