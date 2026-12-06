"""Stable msBuddy top-k formula partition for Class-3 candidate lists."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import glob
import hashlib
import json
from pathlib import Path

import pandas as pd


C3_FORMULA_TOP_K = int(globals().get("C3_FORMULA_TOP_K", 5))
C3_FORMULA_LIMIT = int(globals().get("C3_FORMULA_LIMIT", 25))


def _canonical_formula(value):
    return str(value).replace(" ", "").replace("·", ".").strip("+-")


def _candidate_multiset_unchanged(before, after):
    return Counter(before) == Counter(after)


def _top1_changed(before, after):
    before_top = before[0] if before else None
    after_top = after[0] if after else None
    return before_top != after_top


@lru_cache(maxsize=200_000)
def _smiles_formula(smiles):
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdMolDescriptors

        RDLogger.DisableLog("rdApp.*")
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            return None
        value = rdMolDescriptors.CalcMolFormula(molecule)
        return _canonical_formula(value) if value else None
    except Exception:
        return None


def _formula_groups(frame, top_k):
    if top_k < 1:
        raise ValueError("top_k must be positive")
    required = {"molecule_id", "formula_rank", "formula"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"formula partition is missing columns: {missing}")
    work = frame.loc[:, ["molecule_id", "formula_rank", "formula"]].copy()
    work["molecule_id"] = work["molecule_id"].astype(str)
    work["formula_rank"] = pd.to_numeric(
        work["formula_rank"],
        errors="coerce",
    )
    work["formula"] = work["formula"].map(_canonical_formula)
    work = work[
        work["formula_rank"].notna()
        & (work["formula_rank"] >= 1)
        & (work["formula_rank"] <= top_k)
        & work["formula"].ne("")
    ]
    groups = {}
    for molecule_id, group in work.groupby("molecule_id", sort=False):
        ordered = group.sort_values("formula_rank", kind="stable")
        groups[str(molecule_id)] = tuple(dict.fromkeys(ordered["formula"]))
    return groups


def _apply_frame(submission, formula_frame, *, top_k=C3_FORMULA_TOP_K):
    if "molecule_id" not in submission.columns or "smiles" not in submission.columns:
        raise ValueError("submission needs molecule_id and smiles")
    formula_groups = _formula_groups(formula_frame, top_k)
    revised = []
    audits = []
    for row in submission.itertuples(index=False):
        molecule_id = str(row.molecule_id)
        original = [value for value in str(row.smiles).split(";") if value]
        allowed = set(formula_groups.get(molecule_id, ()))
        audit = {
            "molecule_id": molecule_id,
            "status": "no_formula",
            "top_k": int(top_k),
            "allowed_formulas": len(allowed),
            "n_before": len(original),
            "n_after": len(original),
            "matched": 0,
            "candidate_multiset_unchanged": True,
            "top1_changed": False,
        }
        if not allowed or not original:
            revised.append(";".join(original))
            audits.append(audit)
            continue

        formulas = [_smiles_formula(smiles) for smiles in original]
        if any(value is None for value in formulas):
            audit["status"] = "invalid_candidate"
            revised.append(";".join(original))
            audits.append(audit)
            continue
        matched = [
            smiles
            for smiles, formula in zip(original, formulas)
            if formula in allowed
        ]
        unmatched = [
            smiles
            for smiles, formula in zip(original, formulas)
            if formula not in allowed
        ]
        output = (matched + unmatched)[:C3_FORMULA_LIMIT]
        if len(output) != len(original):
            output = original
            audit["status"] = "length_mismatch"
        elif output != original:
            audit["status"] = "changed"
        else:
            audit["status"] = "unchanged"
        audit["candidate_multiset_unchanged"] = _candidate_multiset_unchanged(
            original,
            output,
        )
        audit["top1_changed"] = _top1_changed(original, output)
        audit["n_after"] = len(output)
        audit["matched"] = len(matched)
        revised.append(";".join(output))
        audits.append(audit)
    result = submission.copy()
    result["smiles"] = revised
    return result, audits


def _locate_formula_frame(path):
    frame = pd.read_parquet(path)
    if frame.empty:
        raise ValueError("formula partition is empty")
    return frame


def _apply_from_kaggle(
    *,
    submission_path=None,
    formula_paths=None,
    audit_path=None,
):
    submission_path = Path(
        submission_path or "/kaggle/working/submission.csv"
    )
    if not submission_path.is_file():
        print("[c3-formula] submission.csv missing; skipped")
        return None
    if formula_paths is None:
        paths = glob.glob(
            "/kaggle/input/**/formula_partition.parquet",
            recursive=True,
        )
    else:
        paths = [str(Path(path)) for path in formula_paths]
    if not paths:
        print("[c3-formula] formula partition missing; skipped")
        return None
    control = submission_path.read_bytes()
    control_sha256 = hashlib.sha256(control).hexdigest()
    report = {"status": "started", "rows": 0, "changed": 0}
    try:
        submission = pd.read_csv(submission_path)
        formula_frame = _locate_formula_frame(paths[0])
        revised, audits = _apply_frame(
            submission,
            formula_frame,
            top_k=C3_FORMULA_TOP_K,
        )
        if len(revised) != len(submission):
            raise AssertionError("formula partition changed submission row count")
        if not all(row["candidate_multiset_unchanged"] for row in audits):
            raise AssertionError("formula partition changed a candidate multiset")
        revised.to_csv(submission_path, index=False)
        submission_bytes = submission_path.read_bytes()
        submission_sha256 = hashlib.sha256(submission_bytes).hexdigest()
        counts = {}
        for row in audits:
            counts[row["status"]] = counts.get(row["status"], 0) + 1
        report = {
            "status": "applied",
            "source": paths[0],
            "top_k": int(C3_FORMULA_TOP_K),
            "rows": int(len(revised)),
            "changed": int(counts.get("changed", 0)),
            "top1_changed": int(
                sum(row["top1_changed"] for row in audits)
            ),
            "candidate_multiset_unchanged": True,
            "control_sha256": control_sha256,
            "submission_sha256": submission_sha256,
            "status_counts": counts,
        }
    except Exception as exc:
        submission_path.write_bytes(control)
        submission_sha256 = hashlib.sha256(
            submission_path.read_bytes()
        ).hexdigest()
        report = {
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "candidate_multiset_unchanged": False,
            "rolled_back": True,
            "control_sha256": control_sha256,
            "submission_sha256": submission_sha256,
        }
    output = Path(
        audit_path or "/kaggle/working/c3_formula_partition_audit.json"
    )
    output.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    _apply_from_kaggle()
