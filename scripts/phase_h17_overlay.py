"""Phase H17 overlays: ICE+GL same-formula fusion and AN2 rank-2 insertion.

Stage A (``run_phase_h17_overlay``) reranks only same-formula groups in the
current top-25 using already-generated GLACIER and ICEBERG forward scores.  It
keeps rank 1 absolutely fixed and preserves the candidate multiset.

Stage B (``run_phase_h17_an2``) consumes the runtime-report candidates from the
expanded Class-3 channel and optionally inserts one analog at rank 2 for weak
library matches.  It never changes rank 1.

Both stages write atomically and fail closed: the original submission bytes are
restored if any exception occurs.
"""

from __future__ import annotations

import importlib
import inspect
import json
import math
import os
import sys
import traceback
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

_AUDIT_ICEGL = Path("/kaggle/working/h17_icegl_audit.json")
_AUDIT_AN2 = Path("/kaggle/working/h17_an2_audit.json")
_RUNTIME_REPORT = Path("/kaggle/working/c3_runtime_expanded/runtime_report.json")


@lru_cache(maxsize=200_000)
def _metric_key(smiles: str) -> str | None:
    try:
        from rdkit.Chem.MolStandardize import rdMolStandardize

        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            return None
        Chem.RemoveStereochemistry(molecule)
        try:
            molecule = rdMolStandardize.TautomerEnumerator().Canonicalize(molecule)
        except Exception:
            pass
        key = Chem.MolToInchiKey(molecule)
        return key[:14] if key else None
    except Exception:
        return None


@lru_cache(maxsize=200_000)
def _formula(smiles: str) -> str | None:
    try:
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            return None
        value = rdMolDescriptors.CalcMolFormula(molecule)
        return str(value) if value else None
    except Exception:
        return None


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _default_audit_path(
    path: Path | None,
    fallback: Path,
    work_dir: Path,
) -> Path:
    if path is not None:
        return Path(path)
    return fallback if Path("/kaggle/working").is_dir() else work_dir / fallback.name


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_submission_atomic(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(path.name + ".h17.tmp")
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _z_scores(values: Sequence[float | None]) -> list[float]:
    array = np.asarray(
        [np.nan if value is None else float(value) for value in values],
        dtype=float,
    )
    valid = np.isfinite(array)
    output = np.zeros(len(array), dtype=float)
    if int(valid.sum()) < 2:
        return output.tolist()
    mean = float(np.mean(array[valid]))
    std = float(np.std(array[valid], ddof=1))
    if std < 1e-6:
        return output.tolist()
    output[valid] = (array[valid] - mean) / std
    return output.tolist()


def _score_lookup(
    scores: Mapping[str, Any] | None,
    smiles: str,
    key: str | None,
) -> float | None:
    if not isinstance(scores, Mapping):
        return None
    for candidate_key in (smiles, key):
        if candidate_key is None:
            continue
        value = _finite(scores.get(candidate_key))
        if value is not None:
            return value
    return None


def _count_finite_scores(scores: Any) -> int:
    if not isinstance(scores, Mapping):
        return 0
    total = 0
    for per_molecule in scores.values():
        if isinstance(per_molecule, Mapping):
            total += sum(_finite(value) is not None for value in per_molecule.values())
    return total


def _find_package_file(
    package: Path | str,
    filename: str,
    needle: str,
) -> Path:
    path = Path(package)
    if path.is_file():
        if path.name == filename:
            return path
        raise FileNotFoundError(f"{filename} not found under {path}")
    if not path.is_dir():
        raise FileNotFoundError(path)
    direct = path / filename
    if direct.is_file():
        return direct
    hits = sorted(
        path.rglob(filename),
        key=lambda item: (len(str(item)), str(item)),
    )
    hits = [item for item in hits if needle in str(item).lower()]
    if not hits:
        raise FileNotFoundError(f"{filename} with {needle!r} not found under {path}")
    return hits[0]


def _shim_packages(ice_pkg: Path, gl_pkg: Path, work: Path) -> tuple[Path, Path]:
    """Build shim package dirs whose wheels dir excludes wheels pip cannot
    install on the current interpreter (e.g. cp312 wheels on Kaggle's py3.13
    image — the image ships rdkit itself, so dropping it is safe). Both
    runners share one wheels dir via run_gl's wheels= parameter, so a single
    shimmed iceberg package serves both.

    Returns (ice_pkg_shim, gl_pkg_unshimmed) — gl needs no own shim because
    its wheels come from the ice shim.
    """
    wheels = ice_pkg / "wheels"
    if not wheels.is_dir():
        return ice_pkg, gl_pkg  # nothing to shim
    try:
        current = (
            "cp" if sys.implementation.name == "cpython" else sys.implementation.name
        ) + f"{sys.version_info.major}{sys.version_info.minor}"
    except Exception:
        current = None
    keep, dropped = [], []
    for wheel in sorted(wheels.iterdir()):
        name = wheel.name
        if not (name.endswith(".whl") or name.endswith(".whl.ice")):
            continue
        if current and "cp" in name:
            # e.g. rdkit-2025.3.6-cp312-cp312-... — only drop wheels whose
            # interpreter tag does not match this python
            if f"-{current}-" not in name and f"-{current}." not in name:
                dropped.append(name)
                continue
        keep.append(wheel)
    if not dropped:
        return ice_pkg, gl_pkg
    shim = work / "ice_pkg_shim"
    if shim.exists():
        import shutil as _shutil

        _shutil.rmtree(shim)
    shim.mkdir(parents=True, exist_ok=True)
    import shutil as _shutil

    # copy the package tree except wheels/, then write the filtered wheels
    for item in ice_pkg.iterdir():
        if item.name == "wheels":
            continue
        dest = shim / item.name
        if item.is_dir():
            _shutil.copytree(item, dest, dirs_exist_ok=True)
        else:
            _shutil.copy2(item, dest)
    shim_wheels = shim / "wheels"
    shim_wheels.mkdir(exist_ok=True)
    for wheel in keep:
        _shutil.copy2(wheel, shim_wheels / wheel.name)
    print(
        f"[H17-ICEGL] wheel shim: kept {len(keep)}, dropped {len(dropped)}: {dropped}",
        flush=True,
    )
    return shim, gl_pkg


def _load_forward_modules(
    ice_pkg: Path | str,
    gl_pkg: Path | str,
):
    ice_file = _find_package_file(ice_pkg, "fuse.py", "iceberg")
    gl_file = _find_package_file(gl_pkg, "gl_fuse.py", "glacier")
    _find_package_file(gl_pkg, "gl_runner.py", "glacier")

    ice_dir = ice_file.parent
    gl_dir = gl_file.parent
    for module_name in ("fuse", "gl_fuse"):
        sys.modules.pop(module_name, None)

    old_path = list(sys.path)
    sys.path.insert(0, str(gl_dir))
    sys.path.insert(0, str(ice_dir))
    try:
        importlib.invalidate_caches()
        ice_module = importlib.import_module("fuse")
        gl_module = importlib.import_module("gl_fuse")
    finally:
        sys.path[:] = old_path
    return ice_module, gl_module, ice_dir, gl_dir


def _call_forward(
    function: Any,
    package_dir: Path,
    items: Any,
    **kwargs: Any,
) -> Any:
    signature = inspect.signature(function)
    if any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    ):
        accepted = kwargs
    else:
        accepted = {
            name: value
            for name, value in kwargs.items()
            if name in signature.parameters
        }
    return function(str(package_dir), items, **accepted)


def _resolve_device(device: str | None) -> str:
    if device is not None:
        return str(device)
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _rerank_same_formula(
    smiles: Sequence[str],
    ice_scores: Mapping[str, Any] | None,
    gl_scores: Mapping[str, Any] | None,
    *,
    top_n: int,
    min_covered: int,
    lambdas: Sequence[float],
) -> tuple[list[str], int]:
    top = list(smiles[:top_n])
    tail = list(smiles[top_n:])
    if len(top) < 2:
        return list(smiles), 0

    positions: dict[str, list[int]] = defaultdict(list)
    for index, candidate in enumerate(top):
        formula = _formula(candidate)
        if formula:
            positions[formula].append(index)

    result = list(top)
    processed_groups = 0
    for group_positions in positions.values():
        if len(group_positions) < 2:
            continue
        ice_values = [
            _score_lookup(
                ice_scores,
                top[position],
                _metric_key(top[position]),
            )
            for position in group_positions
        ]
        gl_values = [
            _score_lookup(
                gl_scores,
                top[position],
                _metric_key(top[position]),
            )
            for position in group_positions
        ]
        covered = sum(
            ice is not None and gl is not None
            for ice, gl in zip(ice_values, gl_values, strict=True)
        )
        if covered < min_covered:
            continue
        processed_groups += 1

        # Match gl_fuse.rerank_multi: z-normalize the ranker score too.
        # FUSE_KEEP1 leaves slot 0 untouched; the remaining slots use the
        # exp355 base 1/(rank+1) with the explicit +1 offset.
        movable = [position for position in group_positions if position != 0]
        if len(movable) < 2:
            continue
        z_ice = _z_scores(ice_values)
        z_gl = _z_scores(gl_values)
        z_base = _z_scores([1.0 / (position + 2.0) for position in movable])
        fused = [
            z_base[index]
            + lambdas[0] * z_ice[group_positions.index(position)]
            + lambdas[1] * z_gl[group_positions.index(position)]
            for index, position in enumerate(movable)
        ]
        # gl_fuse uses a 1e-9 tie grid when multiple re-scorers contribute.
        fused = [round(value / 1e-9) for value in fused]
        order = sorted(
            range(len(movable)),
            key=lambda index: (-fused[index], movable[index]),
        )
        values = [top[movable[index]] for index in order]
        for slot, value in zip(sorted(movable), values, strict=True):
            result[slot] = value

    if result and top and result[0] != top[0]:
        raise AssertionError("H17-ICEGL moved rank 1")
    combined = result + tail
    if sorted(combined) != sorted(smiles):
        raise AssertionError("H17-ICEGL changed the candidate multiset")
    return combined, processed_groups


def run_phase_h17_overlay(
    work_dir: Path | str,
    test_parquet: Path | str,
    sub_csv: Path | str,
    ice_pkg: Path | str,
    gl_pkg: Path | str,
    *,
    top_n: int = 25,
    min_covered: int = 2,
    lambdas: Sequence[float] = (0.5, 0.5),
    budget_s: float = 1500.0,
    grace_s: float = 300.0,
    device: str | None = None,
    audit_path: Path | str | None = None,
) -> dict[str, Any]:
    """Stage A: rerank same-formula groups with GLACIER + ICEBERG scores."""
    work = Path(work_dir)
    submission_path = Path(sub_csv)
    audit_file = _default_audit_path(
        Path(audit_path) if audit_path is not None else None,
        _AUDIT_ICEGL,
        work,
    )
    control = submission_path.read_bytes()
    audit: dict[str, Any] = {
        "stage": "h17_icegl",
        "status": "started",
        "reranked": 0,
        "groups": 0,
        "r1_moved": 0,
        "molecules": 0,
        "scored_ice": 0,
        "scored_gl": 0,
    }
    print("[H17-ICEGL] start", flush=True)
    try:
        if top_n < 2 or top_n > 25:
            raise ValueError("top_n must be between 2 and 25")
        if min_covered < 2:
            raise ValueError("min_covered must be at least 2")
        if len(lambdas) != 2 or any(
            not math.isfinite(float(value)) for value in lambdas
        ):
            raise ValueError("lambdas must contain two finite values")

        sub = pd.read_csv(
            submission_path,
            dtype=str,
            keep_default_na=False,
        )
        if list(sub.columns[:2]) != ["molecule_id", "smiles"]:
            raise ValueError("submission needs molecule_id and smiles columns")
        test = pd.read_parquet(Path(test_parquet))
        candidates_by_mid = {
            str(row.molecule_id): [
                value for value in str(row.smiles).split(";") if value
            ][:top_n]
            for row in sub.itertuples(index=False)
        }

        # Wheel shim: the shipped wheels include rdkit-2025.3.6-cp312, which pip
        # cannot install on Kaggle's py3.13 image (both runners die inside
        # setup_env). The image itself ships rdkit, so a shim package dir that
        # excludes the incompatible cp312 wheels lets install_site succeed and
        # ms_pred import the system rdkit. Both runners share this shim because
        # run_gl re-uses ice_pkg's wheels dir.
        ice_pkg, gl_pkg = _shim_packages(Path(ice_pkg), Path(gl_pkg), work)
        ice_module, gl_module, ice_dir, gl_dir = _load_forward_modules(
            ice_pkg,
            gl_pkg,
        )
        build_items = getattr(ice_module, "build_ice_input", None)
        run_ice = getattr(ice_module, "run_ice", None)
        run_gl = getattr(gl_module, "run_gl", None)
        if not callable(build_items) or not callable(run_ice) or not callable(run_gl):
            raise AttributeError("forward package is missing required functions")

        items = build_items(
            test,
            candidates_by_mid,
            covered_only=True,
        )
        gl_items = items
        forward_device = _resolve_device(device)
        site = work / "ice_site"
        ice_work = work / "ice_work"
        gl_work = work / "gl_work"
        ice_scores = _call_forward(
            run_ice,
            ice_dir,
            items,
            workdir=str(ice_work),
            device=forward_device,
            budget_s=float(budget_s),
            site=str(site),
            grace_s=float(grace_s),
        )
        gl_scores = _call_forward(
            run_gl,
            gl_dir,
            gl_items,
            workdir=str(gl_work),
            device=forward_device,
            budget_s=float(budget_s),
            site=str(site),
            wheels=str(ice_dir / "wheels"),
            grace_s=float(grace_s),
        )
        if not isinstance(ice_scores, dict):
            ice_scores = {}
        if not isinstance(gl_scores, dict):
            gl_scores = {}

        revised_lists: list[str] = []
        changed = 0
        groups = 0
        for row in sub.itertuples(index=False):
            mid = str(row.molecule_id)
            original = [value for value in str(row.smiles).split(";") if value]
            revised, n_groups = _rerank_same_formula(
                original,
                ice_scores.get(mid),
                gl_scores.get(mid),
                top_n=top_n,
                min_covered=min_covered,
                lambdas=lambdas,
            )
            groups += n_groups
            if revised != original:
                changed += 1
            revised_lists.append(";".join(revised))

        revised_frame = sub.copy()
        revised_frame["smiles"] = revised_lists
        if (
            revised_frame.molecule_id.astype(str).tolist()
            != sub.molecule_id.astype(str).tolist()
        ):
            raise AssertionError("H17-ICEGL changed molecule order")
        for before, after in zip(
            sub.smiles.astype(str),
            revised_frame.smiles.astype(str),
            strict=True,
        ):
            if sorted(value for value in before.split(";") if value) != sorted(
                value for value in after.split(";") if value
            ):
                raise AssertionError("H17-ICEGL changed a candidate multiset")

        _write_submission_atomic(revised_frame, submission_path)
        audit.update(
            {
                "status": "applied" if changed else "noop",
                "reranked": int(changed),
                "groups": int(groups),
                "r1_moved": 0,
                "molecules": int(len(sub)),
                "scored_ice": _count_finite_scores(ice_scores),
                "scored_gl": _count_finite_scores(gl_scores),
            }
        )
        _write_json(audit_file, audit)
        print(
            f"[H17-ICEGL] status={audit['status']} reranked={changed} groups={groups}",
            flush=True,
        )
        return audit
    except Exception as exc:
        traceback.print_exc()
        submission_path.write_bytes(control)
        audit.update(
            {
                "status": "fallback",
                "error": f"{type(exc).__name__}: {exc}"[:500],
                "control_restored": True,
                "r1_moved": 0,
            }
        )
        try:
            _write_json(audit_file, audit)
        except Exception:
            traceback.print_exc()
        print(
            f"[H17-ICEGL] fallback; submission preserved: {exc!r}",
            flush=True,
        )
        return audit


def _report_rows(report: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    output: dict[str, Mapping[str, Any]] = {}
    rows = report.get("rows", []) if isinstance(report, Mapping) else []
    if not isinstance(rows, list):
        return output
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        molecule_id = row.get("molecule_id", row.get("key"))
        if molecule_id is not None and str(molecule_id):
            output[str(molecule_id)] = row
    return output


def _library_maxima(work_dir: Path) -> dict[str, float]:
    evidence = work_dir / "frozen_candidate_evidence.parquet"
    if not evidence.is_file():
        raise FileNotFoundError(evidence)
    frame = pd.read_parquet(
        evidence,
        columns=["molecule_id", "library_max"],
    )
    values = pd.to_numeric(frame.library_max, errors="coerce")
    usable = pd.DataFrame(
        {
            "molecule_id": frame.molecule_id.astype(str),
            "library_max": values,
        }
    )
    usable = usable[usable.library_max.notna() & np.isfinite(usable.library_max)]
    grouped = usable.groupby("molecule_id", sort=False).library_max.max()
    return {str(key): float(value) for key, value in grouped.items()}


def run_phase_h17_an2(
    work_dir: Path | str,
    sub_csv: Path | str,
    report_path: Path | str | None = None,
    *,
    library_gate: float = 0.80,
    score_threshold: float = 0.0,
    audit_path: Path | str | None = None,
) -> dict[str, Any]:
    """Stage B: insert at most one weak-library analog at rank 2."""
    work = Path(work_dir)
    submission_path = Path(sub_csv)
    report_file = Path(report_path) if report_path is not None else _RUNTIME_REPORT
    if not report_file.is_absolute():
        report_file = work / report_file
    audit_file = _default_audit_path(
        Path(audit_path) if audit_path is not None else None,
        _AUDIT_AN2,
        work,
    )
    control = submission_path.read_bytes()
    audit: dict[str, Any] = {
        "stage": "h17_an2",
        "status": "started",
        "inserted": 0,
        "eligible": 0,
        "gated_out": 0,
        "dedup_dropped": 0,
        "library_gate_skipped": 0,
        "missing_library": 0,
        "truncated": 0,
    }
    print("[H17-AN2] start", flush=True)
    try:
        if not math.isfinite(float(library_gate)):
            raise ValueError("library_gate must be finite")
        if not math.isfinite(float(score_threshold)):
            raise ValueError("score_threshold must be finite")

        sub = pd.read_csv(
            submission_path,
            dtype=str,
            keep_default_na=False,
        )
        if list(sub.columns[:2]) != ["molecule_id", "smiles"]:
            raise ValueError("submission needs molecule_id and smiles columns")
        if not report_file.is_file():
            raise FileNotFoundError(report_file)
        report = json.loads(report_file.read_text(encoding="utf-8"))
        report_by_mid = _report_rows(report)
        library_max = _library_maxima(work)

        revised_lists: list[str] = []
        inserted = 0
        eligible = 0
        gated_out = 0
        dedup_dropped = 0
        library_gate_skipped = 0
        missing_library = 0
        truncated = 0
        for row in sub.itertuples(index=False):
            mid = str(row.molecule_id)
            original = [value for value in str(row.smiles).split(";") if value]
            value = library_max.get(mid)
            if value is None:
                missing_library += 1
                revised_lists.append(";".join(original))
                continue
            if value >= float(library_gate):
                library_gate_skipped += 1
                revised_lists.append(";".join(original))
                continue
            report_row = report_by_mid.get(mid)
            generated = (
                report_row.get("generated_top25", [])
                if isinstance(report_row, Mapping)
                else []
            )
            if not isinstance(generated, list) or not generated:
                revised_lists.append(";".join(original))
                continue
            top = generated[0]
            if not isinstance(top, Mapping):
                gated_out += 1
                revised_lists.append(";".join(original))
                continue
            eligible += 1
            score = _finite(top.get("score"))
            if score is None or score < float(score_threshold):
                gated_out += 1
                revised_lists.append(";".join(original))
                continue
            candidate = str(top.get("smiles", "") or "")
            if not candidate:
                dedup_dropped += 1
                revised_lists.append(";".join(original))
                continue
            candidate_key = _metric_key(candidate)
            if candidate_key is None:
                candidate_key = str(top.get("key", "") or "")
            existing_keys = {
                key
                for item in original
                for key in [_metric_key(item)]
                if key is not None
            }
            if not candidate_key or candidate_key in existing_keys:
                dedup_dropped += 1
                revised_lists.append(";".join(original))
                continue

            revised = [original[0], candidate, *original[1:]]
            if len(revised) > 25:
                revised = revised[:25]
                truncated += 1
            inserted += 1
            revised_lists.append(";".join(revised))

        revised_frame = sub.copy()
        revised_frame["smiles"] = revised_lists
        if (
            revised_frame.molecule_id.astype(str).tolist()
            != sub.molecule_id.astype(str).tolist()
        ):
            raise AssertionError("H17-AN2 changed molecule order")
        if inserted:
            _write_submission_atomic(revised_frame, submission_path)
        audit.update(
            {
                "status": "applied" if inserted else "noop",
                "inserted": int(inserted),
                "eligible": int(eligible),
                "gated_out": int(gated_out),
                "dedup_dropped": int(dedup_dropped),
                "library_gate_skipped": int(library_gate_skipped),
                "missing_library": int(missing_library),
                "truncated": int(truncated),
            }
        )
        _write_json(audit_file, audit)
        print(
            f"[H17-AN2] status={audit['status']} inserted={inserted} "
            f"eligible={eligible}",
            flush=True,
        )
        return audit
    except Exception as exc:
        traceback.print_exc()
        submission_path.write_bytes(control)
        audit.update(
            {
                "status": "fallback",
                "error": f"{type(exc).__name__}: {exc}"[:500],
                "control_restored": True,
            }
        )
        try:
            _write_json(audit_file, audit)
        except Exception:
            traceback.print_exc()
        print(
            f"[H17-AN2] fallback; submission preserved: {exc!r}",
            flush=True,
        )
        return audit


__all__ = ["run_phase_h17_overlay", "run_phase_h17_an2"]
