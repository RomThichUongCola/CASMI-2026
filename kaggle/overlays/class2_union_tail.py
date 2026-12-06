"""Tail-safe Class-2 candidate union and GLACIER rerank overlay.

Keeps the original rank 1. The remaining slots are rebuilt from every candidate
source already present in the notebook, then fused with reciprocal ranks and a
small GLACIER contribution. The overlay is gated to molecules with
``library_max < 0.90`` and degrades to the original submission on any failure.
"""

import json
import math
import os
from functools import lru_cache

import numpy as np
import pandas as pd


UNION_WEIGHTS = globals().get(
    "UNION_WEIGHTS",
    {
        "base": 3.0,
        "pref": 1.0,
        "eng": 1.0,
        "pc": 2.0,
        "tail": 1.0,
        "overflow": 1.0,
    },
)
UNION_GLACIER_WEIGHT = float(globals().get("UNION_GLACIER_WEIGHT", 0.5))
UNION_REQUIRE_GLACIER = bool(globals().get("UNION_REQUIRE_GLACIER", True))
UNION_LIBRARY_TAU = float(globals().get("UNION_LIBRARY_TAU", 0.90))
UNION_RANK_CONSTANT = float(globals().get("UNION_RANK_CONSTANT", 10.0))
UNION_MASS_CENTER = float(globals().get("UNION_MASS_CENTER", -1.5))
UNION_MASS_FREE = float(globals().get("UNION_MASS_FREE", 3.0))
UNION_MASS_LEADER_OFF = float(globals().get("UNION_MASS_LEADER_OFF", 3.0))
UNION_MASS_SEARCH_RANKS = int(globals().get("UNION_MASS_SEARCH_RANKS", 3))
UNION_MASS_MIN_SOURCES = int(globals().get("UNION_MASS_MIN_SOURCES", 2))
UNION_MASS_SOURCE_NAMES = tuple(
    globals().get("UNION_MASS_SOURCE_NAMES", ("base", "eng"))
)


def _union_identity(smiles):
    try:
        from rdkit import Chem

        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is not None:
            Chem.RemoveStereochemistry(molecule)
            key = Chem.MolToInchiKey(molecule)
            if key:
                return key[:14]
    except Exception:
        pass
    return str(smiles) if smiles else None


def _union_rank_map(values):
    ranks = {}
    for index, smiles in enumerate(values or [], start=1):
        identity = _union_identity(smiles)
        if identity is not None and identity not in ranks:
            ranks[identity] = index
    return ranks


def _union_zscore(values):
    finite = [value for value in values.values() if value is not None]
    if not finite:
        return {key: 0.0 for key in values}
    mean = float(np.mean(finite))
    scale = float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0
    if scale <= 1e-12:
        return {key: 0.0 for key in values}
    return {
        key: (float(value) - mean) / scale if value is not None else 0.0
        for key, value in values.items()
    }


def _union_clean_score(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


@lru_cache(maxsize=200_000)
def _union_exact_mass(smiles):
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors

        RDLogger.DisableLog("rdApp.*")
        molecule = Chem.MolFromSmiles(str(smiles))
        return float(Descriptors.ExactMolWt(molecule)) if molecule is not None else None
    except Exception:
        return None


def _class2_source_lists(molecule_id, original):
    """Return the six candidate sources in the same order as the offline rig."""
    mid = str(molecule_id)
    payload = globals().get("UNION_PAYLOAD")
    if not isinstance(payload, dict):
        path = "/kaggle/working/e004_candidate_inputs.json"
        payload = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    return {
        "base": list(original or []),
        "pref": list((payload.get("prefusion", {}).get(mid) or [])),
        "eng": list(
            ((payload.get("engine2", {}).get(mid) or {}).get("smiles") or [])
        ),
        "pc": list(((payload.get("pubchem", {}).get(mid) or {}).get("pc") or [])),
        "tail": list((payload.get("base_tail", {}).get(mid) or [])),
        "overflow": list((payload.get("fusion_overflow", {}).get(mid) or [])),
    }


def _class2_mass_source_prior(
    candidates,
    source_lists,
    neutral_mass,
    *,
    library_max=None,
):
    """Move a source-supported rank-2 candidate only after a bad leader."""
    output = list(candidates or [])
    audit = {
        "status": "not_applied",
        "leader_move": False,
        "leader_ppm": None,
        "source_count": None,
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
        if library_max is not None and math.isfinite(library_max):
            if library_max >= UNION_LIBRARY_TAU:
                audit["status"] = "library_gate"
                return output, audit

    source_maps = {
        name: _union_rank_map((source_lists or {}).get(name, []))
        for name in UNION_MASS_SOURCE_NAMES
    }
    search_ranks = max(2, min(int(UNION_MASS_SEARCH_RANKS), len(output)))
    candidates_ppm = []
    candidates_sources = []
    for smiles in output[:search_ranks]:
        identity = _union_identity(smiles)
        mass = _union_exact_mass(smiles)
        candidates_ppm.append(
            (float(mass) - neutral_mass) / neutral_mass * 1e6
            if mass is not None
            else None
        )
        candidates_sources.append(
            sum(
                identity is not None and identity in rank_map
                for rank_map in source_maps.values()
            )
        )
    audit["leader_ppm"] = candidates_ppm[0]
    audit["source_count"] = candidates_sources[0]
    leader_ppm = candidates_ppm[0]
    if leader_ppm is None or not math.isfinite(float(leader_ppm)):
        audit["status"] = "invalid_leader_mass"
        return output, audit
    leader_error = abs(float(leader_ppm) - UNION_MASS_CENTER)
    if leader_error <= UNION_MASS_LEADER_OFF:
        audit["status"] = "leader_close"
        return output, audit

    choices = []
    for index in range(1, search_ranks):
        ppm = candidates_ppm[index]
        if ppm is None or not math.isfinite(float(ppm)):
            continue
        if int(candidates_sources[index]) < UNION_MASS_MIN_SOURCES:
            continue
        error = abs(float(ppm) - UNION_MASS_CENTER)
        if error <= UNION_MASS_FREE:
            choices.append((error, index, float(ppm)))
    if not choices:
        audit["status"] = "no_supported_close_candidate"
        return output, audit

    _error, swap_index, swap_ppm = min(choices)
    output[0], output[swap_index] = output[swap_index], output[0]
    audit.update(
        {
            "status": "moved",
            "leader_move": True,
            "replacement_ppm": swap_ppm,
            "swap_index": swap_index,
            "leader_error_ppm": leader_error,
            "source_count": int(candidates_sources[swap_index]),
        }
    )
    return output, audit


def _class2_union_rank(
    molecule_id,
    original,
    glacier_scores,
    *,
    neutral_mass=None,
    library_max=None,
    return_audit=False,
):
    """Return a tail-safe union ranking for one molecule."""
    source_lists = _class2_source_lists(molecule_id, original)
    source_maps = {
        name: _union_rank_map(values) for name, values in source_lists.items()
    }
    smiles_by_identity = {}
    source_order = {}
    for values in source_lists.values():
        for smiles in values:
            identity = _union_identity(smiles)
            if identity is None:
                continue
            source_order.setdefault(identity, len(source_order))
            smiles_by_identity.setdefault(identity, smiles)
    if not smiles_by_identity:
        fallback = list(original or [])
        audit = {"status": "no_candidates", "leader_move": False}
        return (fallback, audit) if return_audit else fallback

    base_score = {
        identity: sum(
            float(UNION_WEIGHTS.get(name, 0.0))
            / (UNION_RANK_CONSTANT + rank)
            for name, rank_map in source_maps.items()
            if (rank := rank_map.get(identity)) is not None
        )
        for identity in smiles_by_identity
    }
    glacier = {}
    for smiles, value in (glacier_scores or {}).items():
        identity = _union_identity(smiles)
        score = _union_clean_score(value)
        if identity is None or score is None:
            continue
        glacier[identity] = max(score, glacier.get(identity, -math.inf))
    if UNION_REQUIRE_GLACIER and not glacier:
        fallback = list(original or [])
        audit = {"status": "glacier_missing", "leader_move": False}
        return (fallback, audit) if return_audit else fallback
    base_z = _union_zscore(base_score)
    glacier_z = _union_zscore(
        {identity: glacier.get(identity) for identity in smiles_by_identity}
    )
    fused = {
        identity: base_z[identity] + UNION_GLACIER_WEIGHT * glacier_z[identity]
        for identity in smiles_by_identity
    }
    ordered = sorted(
        smiles_by_identity,
        key=lambda identity: (-fused[identity], source_order[identity]),
    )
    reranked = [smiles_by_identity[identity] for identity in ordered]

    output = []
    seen = set()
    for smiles in list(original[:1]) + reranked:
        identity = _union_identity(smiles)
        if identity is None or identity in seen:
            continue
        seen.add(identity)
        output.append(smiles)
        if len(output) >= 25:
            break
    output = output or list(original or [])
    mass_audit = {"status": "disabled", "leader_move": False}
    if neutral_mass is not None:
        output, mass_audit = _class2_mass_source_prior(
            output,
            source_lists,
            neutral_mass,
            library_max=library_max,
        )
    if return_audit:
        return output, mass_audit
    return output


def _class2_neutral_masses():
    """Load one neutral-mass estimate per molecule from precursor and adduct."""
    configured = globals().get("UNION_NEUTRAL_MASS")
    if isinstance(configured, dict):
        output = {}
        for key, value in configured.items():
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value) and value > 0:
                output[str(key)] = value
        return output

    paths = (
        "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet",
        "/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet",
    )
    test_path = next((path for path in paths if os.path.exists(path)), None)
    if test_path is None:
        return {}
    fallback_delta = {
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
        "[M+H-H2O]+": 1.007276466 - 18.010565,
        "[M-H2O+H]+": 1.007276466 - 18.010565,
        "[M+CH3COO]-": 59.013851,
        "[M+Li]+": 7.015456,
        "[M]+": 0.0,
        "[M]-": 0.0,
    }
    delta = globals().get("ADDUCT_DELTA")
    if not isinstance(delta, dict):
        delta = fallback_delta
    frame = pd.read_parquet(
        test_path,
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


def _class2_union_apply():
    path = globals().get("UNION_SUBMISSION_PATH", "submission.csv")
    if not os.path.exists(path):
        print("CLASS2_UNION: no submission.csv; skipped")
        return None
    library_max = {}
    configured_feature_path = globals().get("UNION_FEATURE_PATH")
    feature_path = (
        configured_feature_path
        if configured_feature_path and os.path.exists(configured_feature_path)
        else next(
            (
                candidate
                for candidate in (
                    "/kaggle/working/neural_candidate_features.parquet",
                    "/kaggle/working/frozen_candidate_evidence.parquet",
                )
                if os.path.exists(candidate)
            ),
            None,
        )
    )
    if feature_path is None:
        print("CLASS2_UNION: library_max artifact missing; skipped")
        return None
    features = pd.read_parquet(
        feature_path,
        columns=["molecule_id", "library_max"],
    )
    library_max = {
        str(mid): float(value)
        for mid, value in features.groupby("molecule_id", sort=False).library_max.max().items()
    }
    neutral_mass = _class2_neutral_masses()
    submission = pd.read_csv(path, dtype=str, keep_default_na=False)
    original_by_id = {
        str(row.molecule_id): [x for x in str(row.smiles).split(";") if x]
        for row in submission.itertuples(index=False)
    }
    audit = []
    for index, row in enumerate(submission.itertuples(index=False)):
        mid = str(row.molecule_id)
        original = original_by_id[mid]
        if not original or library_max.get(mid, 1.0) >= UNION_LIBRARY_TAU:
            audit.append({"molecule_id": mid, "active": False})
            continue
        scores = globals().get("GL_SCORES", {})
        glacier_values = scores.get(mid, {}) if isinstance(scores, dict) else {}
        revised, mass_audit = _class2_union_rank(
            mid,
            original,
            glacier_values,
            neutral_mass=neutral_mass.get(mid),
            library_max=library_max.get(mid),
            return_audit=True,
        )
        submission.at[index, "smiles"] = ";".join(revised[:25])
        audit.append(
            {
                "molecule_id": mid,
                "active": True,
                "changed": revised != original,
                "changed_tail": revised[1:] != original[1:],
                "changed_top1": revised[:1] != original[:1],
                "mass_prior": mass_audit,
            }
        )
    assert list(submission.columns) == ["molecule_id", "smiles"]
    assert submission.molecule_id.is_unique
    assert submission.smiles.map(lambda value: 1 <= len(value.split(";")) <= 25).all()
    submission.to_csv(path, index=False)
    report = {
        "experiment": "class2_union_tail",
        "weights": dict(UNION_WEIGHTS),
        "glacier_weight": UNION_GLACIER_WEIGHT,
        "library_tau": UNION_LIBRARY_TAU,
        "rows": len(submission),
        "active": sum(row.get("active", False) for row in audit),
        "changed_tail": sum(row.get("changed_tail", False) for row in audit),
        "changed_top1": sum(row.get("changed_top1", False) for row in audit),
        "mass_prior_moves": sum(
            bool(row.get("mass_prior", {}).get("leader_move"))
            for row in audit
        ),
        "neutral_mass_rows": len(neutral_mass),
        "mass_prior": {
            "center_ppm": UNION_MASS_CENTER,
            "free_ppm": UNION_MASS_FREE,
            "leader_off_ppm": UNION_MASS_LEADER_OFF,
            "search_ranks": UNION_MASS_SEARCH_RANKS,
            "min_sources": UNION_MASS_MIN_SOURCES,
            "source_names": list(UNION_MASS_SOURCE_NAMES),
            "library_tau": UNION_LIBRARY_TAU,
        },
    }
    audit_path = globals().get(
        "UNION_AUDIT_PATH",
        os.path.join(os.path.dirname(path) or ".", "class2_union_audit.json"),
    )
    with open(audit_path, "w", encoding="utf-8") as handle:
        json.dump({"report": report, "rows": audit}, handle, indent=1)
    print("CLASS2_UNION", json.dumps(report))
    return report


try:
    CLASS2_UNION_REPORT = _class2_union_apply()
except Exception as exc:
    print("CLASS2_UNION failed; submission unchanged:", repr(exc))
    CLASS2_UNION_REPORT = None
