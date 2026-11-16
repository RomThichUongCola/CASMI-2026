"""Tail-only Class-3 rescue for sodium salts absent from the formula channel.

The overlay preserves ranks 1-19, inserts at most two public COCONUT sodium
salt structures within 2 ppm of the query-derived neutral mass, then keeps the
original tail in order. It is a no-op when the compact salt pool is missing or
when no candidate passes the formula and mass gates.
"""

from __future__ import annotations

import glob
import json
import math
import os
from functools import lru_cache
from pathlib import Path
import re

import numpy as np
import pandas as pd


C3_SALT_PRESERVE_TOP = int(globals().get("C3_SALT_PRESERVE_TOP", 19))
C3_SALT_MAX_CANDIDATES = int(globals().get("C3_SALT_MAX_CANDIDATES", 2))
C3_SALT_PPM = float(globals().get("C3_SALT_PPM", 2.0))
C3_SALT_LIMIT = int(globals().get("C3_SALT_LIMIT", 25))

_INCHI14 = re.compile(r"^[A-Z0-9]{14}$")
_SODIUM = re.compile(r"Na(\d*)")


@lru_cache(maxsize=200_000)
def c3_metric_key(smiles):
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.MolStandardize import rdMolStandardize

        RDLogger.DisableLog("rdApp.*")
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            return str(smiles) if smiles else None
        Chem.RemoveStereochemistry(molecule)
        molecule = rdMolStandardize.TautomerEnumerator().Canonicalize(molecule)
        key = Chem.MolToInchiKey(molecule)
        return key[:14] if key else str(smiles)
    except Exception:
        return str(smiles) if smiles else None


def c3_sodium_formula_count(formula):
    if not isinstance(formula, str) or not formula.strip():
        return 0
    return sum(int(count) if count else 1 for count in _SODIUM.findall(formula))


def _salt_records(salt_frame):
    records = []
    for row in salt_frame.to_dict("records"):
        formula = str(row.get("formula", ""))
        if c3_sodium_formula_count(formula) != 1:
            continue
        smiles = str(row.get("smiles", "") or "")
        try:
            mass = float(row.get("exact_mass"))
        except (TypeError, ValueError):
            continue
        if not smiles or not math.isfinite(mass) or mass <= 0:
            continue
        key = str(row.get("candidate_key", "") or "")
        if not _INCHI14.fullmatch(key):
            key = c3_metric_key(smiles)
        if key:
            records.append(
                {
                    "key": key,
                    "smiles": smiles,
                    "formula": formula,
                    "exact_mass": mass,
                }
            )
    return records


def _rank_sodium_salts(salt_records, target_mass, *, ppm, max_candidates):
    tolerance = float(target_mass) * float(ppm) * 1e-6 + 1e-12
    eligible = []
    seen = set()
    for candidate in salt_records:
        error = abs(float(candidate["exact_mass"]) - float(target_mass))
        if error > tolerance or candidate["key"] in seen:
            continue
        seen.add(candidate["key"])
        eligible.append((error, candidate["key"], candidate))
    eligible.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in eligible[: int(max_candidates)]]


def apply_c3_salt_tail(
    submission,
    query_masses,
    salt_frame,
    *,
    preserve_top=None,
    max_candidates=None,
    ppm=None,
    limit=None,
):
    preserve_top = (
        C3_SALT_PRESERVE_TOP if preserve_top is None else int(preserve_top)
    )
    max_candidates = (
        C3_SALT_MAX_CANDIDATES
        if max_candidates is None
        else int(max_candidates)
    )
    ppm = C3_SALT_PPM if ppm is None else float(ppm)
    limit = C3_SALT_LIMIT if limit is None else int(limit)
    if preserve_top < 0 or max_candidates < 0 or limit < 1:
        raise ValueError("invalid salt-tail limits")
    if preserve_top > limit:
        raise ValueError("preserve_top must not exceed limit")
    if not math.isfinite(ppm) or ppm < 0:
        raise ValueError("ppm must be finite and non-negative")

    result = submission.copy()
    salt_records = _salt_records(salt_frame)
    audit = {
        "molecules": int(len(result)),
        "changed_molecules": 0,
        "salt_queries": 0,
        "eligible": 0,
        "injected": 0,
        "dropped_original": 0,
        "deduplicated": 0,
        "prefix_changed": 0,
        "missing_mass": 0,
    }
    revised_lists = []
    for row in result.itertuples(index=False):
        molecule_id = str(row.molecule_id)
        original = [
            value
            for value in str(row.smiles).split(";")
            if value
        ]
        try:
            target_mass = float(query_masses[molecule_id])
        except (KeyError, TypeError, ValueError):
            target_mass = float("nan")
        if not math.isfinite(target_mass) or target_mass <= 0:
            audit["missing_mass"] += 1
            revised_lists.append(";".join(original))
            continue

        selected = _rank_sodium_salts(
            salt_records,
            target_mass,
            ppm=ppm,
            max_candidates=max_candidates,
        )
        if not selected:
            revised_lists.append(";".join(original))
            continue
        audit["salt_queries"] += 1
        audit["eligible"] += len(selected)

        prefix = original[:preserve_top]
        used = {c3_metric_key(smiles) for smiles in prefix}
        revised = list(prefix)
        for candidate in selected:
            if candidate["key"] in used:
                audit["deduplicated"] += 1
                continue
            revised.append(candidate["smiles"])
            used.add(candidate["key"])
            audit["injected"] += 1
        for smiles in original[preserve_top:]:
            if len(revised) >= limit:
                audit["dropped_original"] += 1
                continue
            key = c3_metric_key(smiles)
            if key in used:
                audit["deduplicated"] += 1
                continue
            revised.append(smiles)
            if key:
                used.add(key)
        revised = revised[:limit]
        if revised[: len(prefix)] != prefix:
            audit["prefix_changed"] += 1
        if revised != original:
            audit["changed_molecules"] += 1
        revised_lists.append(";".join(revised))

    result["smiles"] = revised_lists
    return result, audit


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
        values = values.neutral_mass.to_numpy(dtype=float)
        if len(values) and float(values.max() - values.min()) <= 0.02:
            output[str(molecule_id)] = float(np.median(values))
    return output


def _apply_from_kaggle():
    submission_path = Path("/kaggle/working/submission.csv")
    if not submission_path.is_file():
        print("[c3-salt] submission.csv missing; skipped")
        return
    pool_paths = glob.glob(
        "/kaggle/input/**/salt_candidates.parquet",
        recursive=True,
    )
    if not pool_paths:
        print("[c3-salt] salt candidate pool missing; skipped")
        return
    test_paths = (
        "/kaggle/input/competitions/"
        "enveda-CASMI26-molecule-id-mass-spectra/test.parquet",
        "/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet",
    )
    test_path = next((path for path in test_paths if os.path.exists(path)), None)
    if test_path is None:
        print("[c3-salt] competition test.parquet missing; skipped")
        return
    submission = pd.read_csv(submission_path, dtype=str, keep_default_na=False)
    salts = pd.read_parquet(pool_paths[0])
    masses = _neutral_masses_from_test(test_path)
    revised, audit = apply_c3_salt_tail(submission, masses, salts)
    if audit["changed_molecules"]:
        temporary = submission_path.with_suffix(".csv.tmp")
        revised.to_csv(temporary, index=False)
        os.replace(temporary, submission_path)
    audit["pool"] = pool_paths[0]
    audit["test"] = test_path
    Path("/kaggle/working/c3_salt_tail_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n",
        encoding="utf-8",
    )
    print("[c3-salt]", json.dumps(audit))


if Path("/kaggle/working").is_dir():
    try:
        _apply_from_kaggle()
    except Exception as exc:
        print("[c3-salt] overlay failed; submission preserved:", repr(exc))
