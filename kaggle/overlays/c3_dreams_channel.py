"""Apply a precomputed DreaMS base+adapter RRF channel to weak-library rows."""

from __future__ import annotations

from collections.abc import Mapping
from collections import defaultdict
from functools import lru_cache
import glob
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd


C3_DREAMS_BASE_WEIGHT = float(
    globals().get("C3_DREAMS_BASE_WEIGHT", 0.5)
)
C3_DREAMS_RANK_CONSTANT = float(
    globals().get("C3_DREAMS_RANK_CONSTANT", 2.0)
)
C3_DREAMS_LIBRARY_TAU = float(
    globals().get("C3_DREAMS_LIBRARY_TAU", 0.9)
)
C3_DREAMS_MASS_PPM = float(globals().get("C3_DREAMS_MASS_PPM", 10.0))
C3_DREAMS_LIMIT = int(globals().get("C3_DREAMS_LIMIT", 25))

_DREAMS_TAUTOMER = None


def _dreams_tautomer_enumerator():
    global _DREAMS_TAUTOMER
    if _DREAMS_TAUTOMER is None:
        from rdkit.Chem.MolStandardize import rdMolStandardize

        _DREAMS_TAUTOMER = rdMolStandardize.TautomerEnumerator()
    return _DREAMS_TAUTOMER


@lru_cache(maxsize=200_000)
def _dreams_metric_key(smiles):
    try:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            return None
        Chem.RemoveStereochemistry(molecule)
        molecule = _dreams_tautomer_enumerator().Canonicalize(molecule)
        key = Chem.MolToInchiKey(molecule)
        return key[:14] if key else None
    except Exception:
        return None


@lru_cache(maxsize=200_000)
def _dreams_exact_mass(smiles):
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


def _valid_mass(smiles, target_mass, ppm):
    mass = _dreams_exact_mass(str(smiles))
    if mass is None:
        return False
    return abs(mass - target_mass) / target_mass * 1e6 <= ppm + 1e-9


def _coerce_library_scores(values):
    if not isinstance(values, Mapping):
        return {}
    output = {}
    for molecule_id, value in values.items():
        try:
            score = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(score):
            output[str(molecule_id)] = score
    return output


def _load_library_scores():
    """Load the base library score from the live notebook or its evidence file."""
    scores = _coerce_library_scores(globals().get("LIB_MAX"))
    if scores:
        return scores, "LIB_MAX"

    base = globals().get("BASE")
    if isinstance(base, Mapping):
        values = {}
        for molecule_id, entry in base.items():
            if isinstance(entry, (list, tuple)) and len(entry) >= 3:
                values[molecule_id] = entry[2]
        scores = _coerce_library_scores(values)
        if scores:
            return scores, "BASE"

    for path in (
        Path("/kaggle/working/neural_candidate_features.parquet"),
        Path("/kaggle/working/frozen_candidate_evidence.parquet"),
    ):
        if not path.is_file():
            continue
        frame = pd.read_parquet(
            path,
            columns=["molecule_id", "library_max"],
        )
        values = pd.to_numeric(frame.library_max, errors="coerce")
        usable = pd.DataFrame(
            {
                "molecule_id": frame.molecule_id.astype(str),
                "library_max": values,
            }
        )
        usable = usable[
            usable.library_max.notna() & np.isfinite(usable.library_max)
        ]
        if usable.empty:
            continue
        scores = {
            str(molecule_id): float(value)
            for molecule_id, value in usable.groupby(
                "molecule_id",
                sort=False,
            ).library_max.max().items()
        }
        if scores:
            return scores, str(path)
    return {}, None


def _fuse_candidates(
    base_smiles,
    channel_rows,
    *,
    target_mass,
    base_weight=C3_DREAMS_BASE_WEIGHT,
    rank_constant=C3_DREAMS_RANK_CONSTANT,
    ppm=C3_DREAMS_MASS_PPM,
    limit=C3_DREAMS_LIMIT,
):
    """Return RRF-fused SMILES and a compact audit."""
    if target_mass is None or not math.isfinite(float(target_mass)):
        return list(base_smiles), {"status": "invalid_mass"}
    target_mass = float(target_mass)
    if target_mass <= 0:
        return list(base_smiles), {"status": "invalid_mass"}
    if not 0.0 <= base_weight <= 1.0 or rank_constant < 0 or limit < 1:
        raise ValueError("invalid DreaMS fusion settings")

    scores = defaultdict(float)
    smiles_by_key = {}
    base_keys = []
    for rank, smiles in enumerate(base_smiles, start=1):
        key = _dreams_metric_key(smiles)
        if key is None or key in base_keys:
            continue
        base_keys.append(key)
        smiles_by_key.setdefault(key, smiles)
        scores[key] += base_weight / (rank_constant + rank)

    channel_keys = []
    rejected_mass = 0
    rejected_identity = 0
    for row in channel_rows:
        key = str(getattr(row, "candidate_key", "") or "")[:14]
        smiles = str(getattr(row, "smiles", "") or "")
        rank = int(getattr(row, "rank", 0))
        if not key or not smiles or rank < 1 or key in channel_keys:
            continue
        if _dreams_metric_key(smiles) != key:
            rejected_identity += 1
            continue
        if not _valid_mass(smiles, target_mass, ppm):
            rejected_mass += 1
            continue
        channel_keys.append(key)
        smiles_by_key.setdefault(key, smiles)
        scores[key] += (1.0 - base_weight) / (rank_constant + rank)

    order = sorted(scores, key=lambda key: (-scores[key], key))[:limit]
    output = [smiles_by_key[key] for key in order if key in smiles_by_key]
    return output, {
        "status": "applied" if output else "empty",
        "base_keys": len(base_keys),
        "channel_keys": len(channel_keys),
        "new_keys": len(set(channel_keys) - set(base_keys)),
        "rejected_identity": rejected_identity,
        "rejected_mass": rejected_mass,
        "output": len(output),
    }


def _apply_frame(submission, channel, query_masses, library_scores):
    channel_groups = {
        str(molecule_id): group.sort_values("rank", kind="stable")
        for molecule_id, group in channel.groupby("molecule_id", sort=False)
    }
    revised = []
    rows = []
    for row in submission.itertuples(index=False):
        molecule_id = str(row.molecule_id)
        original = [value for value in str(row.smiles).split(";") if value]
        library_max = library_scores.get(molecule_id)
        audit = {
            "molecule_id": molecule_id,
            "library_max": library_max,
            "status": "not_applied",
        }
        if library_max is None:
            audit["status"] = "missing_base"
            revised.append(";".join(original))
            rows.append(audit)
            continue
        try:
            library_value = float(library_max)
        except (TypeError, ValueError):
            library_value = float("nan")
        if not math.isfinite(library_value):
            audit["status"] = "invalid_library"
            revised.append(";".join(original))
            rows.append(audit)
            continue
        if library_value >= C3_DREAMS_LIBRARY_TAU:
            audit["status"] = "library_gate"
            revised.append(";".join(original))
            rows.append(audit)
            continue
        selected = channel_groups.get(molecule_id)
        if selected is None or selected.empty:
            audit["status"] = "no_channel"
            revised.append(";".join(original))
            rows.append(audit)
            continue
        output, fusion = _fuse_candidates(
            original,
            list(selected.itertuples(index=False)),
            target_mass=query_masses.get(molecule_id),
        )
        if len(output) > C3_DREAMS_LIMIT:
            output = output[:C3_DREAMS_LIMIT]
        if not output:
            output = original
            fusion["status"] = "empty_fallback"
        audit.update(fusion)
        if output != original:
            audit["status"] = "changed"
        revised.append(";".join(output))
        rows.append(audit)
    result = submission.copy()
    result["smiles"] = revised
    return result, rows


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
        # Adduct nhị phân: ion mang HAI phân tử, nên khối lượng trung hòa phải CHIA 2.
        # Bộ test hiện tại chỉ có adduct đơn phân tử (đo trên data/raw/test.parquet: 7 giá trị,
        # 0% nhị phân), nên các dòng này là phòng hờ cho tập ẩn — không có tác dụng trên LB
        # hiện tại và không thể làm hỏng gì: adduct vắng mặt thì không dòng nào khớp.
        "[2M+H]+": 1.007276466,
        "[2M-H]-": -1.007276466,
        "[2M+Na]+": 22.989221,
        "[2M+NH4]+": 18.033828,
        "[2M+K]+": 38.963161,
        "[2M+CH2O2-H]-": 44.998206,
        "[2M+HCOO]-": 44.998206,
        "[2M+FA-H]-": 44.998206,
        "[2M+Cl]-": 34.969396,
    }
    frame = pd.read_parquet(
        path,
        columns=["molecule_id", "precursor_mz", "adduct"],
    )
    multimer = {a: 2 for a in delta if a.startswith("[2M")}
    masses = (
        pd.to_numeric(frame.precursor_mz, errors="coerce") - frame.adduct.map(delta)
    ) / frame.adduct.map(multimer).fillna(1.0)
    table = pd.DataFrame(
        {
            "molecule_id": frame.molecule_id.astype(str),
            "neutral_mass": masses,
        }
    )
    table = table[
        table.neutral_mass.notna()
        & np.isfinite(table.neutral_mass)
        & table.neutral_mass.gt(0)
    ]
    output = {}
    for molecule_id, values in table.groupby("molecule_id", sort=False):
        array = values.neutral_mass.to_numpy(dtype=float)
        if len(array) and float(array.max() - array.min()) <= 0.02:
            output[str(molecule_id)] = float(np.median(array))
    return output


def _apply_from_kaggle():
    submission_path = Path("/kaggle/working/submission.csv")
    if not submission_path.is_file():
        print("[c3-dreams] submission.csv missing; skipped")
        return
    channel_paths = glob.glob(
        "/kaggle/input/**/c3_dreams_channel.parquet",
        recursive=True,
    )
    if not channel_paths:
        print("[c3-dreams] channel parquet missing; skipped")
        return
    test_paths = (
        "/kaggle/input/competitions/"
        "enveda-CASMI26-molecule-id-mass-spectra/test.parquet",
        "/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet",
    )
    test_path = next((path for path in test_paths if os.path.exists(path)), None)
    if test_path is None:
        print("[c3-dreams] competition test.parquet missing; skipped")
        return
    control = submission_path.read_bytes()
    report = {"status": "started", "rows": 0, "changed": 0}
    try:
        submission = pd.read_csv(
            submission_path,
            dtype=str,
            keep_default_na=False,
        )
        channel = pd.read_parquet(channel_paths[0])
        masses = _neutral_masses_from_test(test_path)
        library_scores, library_source = _load_library_scores()
        if not library_scores:
            report.update(
                {
                    "status": "fallback",
                    "error": "library evidence missing",
                }
            )
            Path(
                "/kaggle/working/c3_dreams_channel_audit.json"
            ).write_text(
                json.dumps(report, indent=2) + "\n",
                encoding="utf-8",
            )
            print("[c3-dreams] library evidence missing; skipped")
            return
        revised, rows = _apply_frame(
            submission,
            channel,
            masses,
            library_scores,
        )
        assert list(revised.columns) == ["molecule_id", "smiles"]
        assert revised.molecule_id.is_unique
        assert revised.smiles.map(
            lambda value: 1 <= len(value.split(";")) <= 25
        ).all()
        before_smiles = submission.smiles.astype(str)
        after_smiles = revised.smiles.astype(str)
        temporary = submission_path.with_suffix(".csv.tmp")
        revised.to_csv(temporary, index=False)
        os.replace(temporary, submission_path)
        report.update(
            {
                "status": "applied",
                "rows": int(len(revised)),
                "changed": int(
                    sum(
                        before != after
                        for before, after in zip(before_smiles, after_smiles, strict=True)
                    )
                ),
                "top1_changed": int(
                    sum(
                        before.split(";", 1)[0] != after.split(";", 1)[0]
                        for before, after in zip(
                            before_smiles,
                            after_smiles,
                            strict=True,
                        )
                    )
                ),
                "status_counts": {
                    status: sum(row["status"] == status for row in rows)
                    for status in sorted({row["status"] for row in rows})
                },
                "channel": channel_paths[0],
                "test": test_path,
                "library_source": library_source,
                "config": {
                    "base_weight": C3_DREAMS_BASE_WEIGHT,
                    "rank_constant": C3_DREAMS_RANK_CONSTANT,
                    "library_tau": C3_DREAMS_LIBRARY_TAU,
                    "mass_ppm": C3_DREAMS_MASS_PPM,
                    "limit": C3_DREAMS_LIMIT,
                },
                "rows_detail": rows,
            }
        )
        report["submission_sha256"] = hashlib.sha256(
            submission_path.read_bytes()
        ).hexdigest()
    except Exception as exc:
        submission_path.write_bytes(control)
        report.update(
            {
                "status": "fallback",
                "error": f"{type(exc).__name__}: {exc}"[:500],
            }
        )
    Path("/kaggle/working/c3_dreams_channel_audit.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print("[c3-dreams]", json.dumps({
        key: value for key, value in report.items() if key != "rows_detail"
    }))


if Path("/kaggle/working").is_dir():
    _apply_from_kaggle()
