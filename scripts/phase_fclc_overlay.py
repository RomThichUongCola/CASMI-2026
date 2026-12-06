"""Phase FCLC: double-consensus rank-1 swap on H17 output.

FCLC reranks only the formula group containing the current leader.  A swap is
accepted only when ICEBERG and GLACIER agree on the same best challenger among
positions 1..3 and the challenger clears absolute, relative, library, and
identity gates.  Rank 1 can therefore move only through an explicit,
double-model consensus.
"""

from __future__ import annotations

import glob
import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

_H17_HELPERS = (
    "_metric_key",
    "_formula",
    "_z_scores",
    "_score_lookup",
    "_write_submission_atomic",
    "_write_json",
    "_default_audit_path",
    "_shim_packages",
    "_load_forward_modules",
    "_call_forward",
    "_resolve_device",
    "_count_finite_scores",
    "_library_maxima",
)

try:
    from phase_h17_overlay import (  # type: ignore
        _metric_key,
        _formula,
        _z_scores,
        _score_lookup,
        _write_submission_atomic,
        _write_json,
        _default_audit_path,
        _shim_packages,
        _load_forward_modules,
        _call_forward,
        _resolve_device,
        _count_finite_scores,
        _library_maxima,
    )
except ImportError:
    # In the Kaggle notebook the H17 module is exec'd into globals, not
    # registered in sys.modules. Bind a minimal module from those globals.
    import types

    _h17_stub = types.ModuleType("phase_h17_overlay")
    for _name in _H17_HELPERS:
        if _name not in globals():
            raise
        setattr(_h17_stub, _name, globals()[_name])
    sys.modules["phase_h17_overlay"] = _h17_stub
    from phase_h17_overlay import (  # type: ignore
        _metric_key,
        _formula,
        _z_scores,
        _score_lookup,
        _write_submission_atomic,
        _write_json,
        _default_audit_path,
        _shim_packages,
        _load_forward_modules,
        _call_forward,
        _resolve_device,
        _count_finite_scores,
        _library_maxima,
    )

_AUDIT_FCLC = Path("/kaggle/working/fclc_audit.json")


def _find_test_parquet(work_dir: Path) -> Path:
    local = work_dir / "test.parquet"
    if local.is_file():
        return local
    for candidate in (
        Path(
            "/kaggle/input/competitions/"
            "enveda-CASMI26-molecule-id-mass-spectra/test.parquet"
        ),
        Path(
            "/kaggle/input/"
            "enveda-CASMI26-molecule-id-mass-spectra/test.parquet"
        ),
    ):
        if candidate.is_file():
            return candidate
    hits = sorted(
        [
            path
            for path in glob.glob("/kaggle/input/**/test.parquet", recursive=True)
            if "sample_submission" not in path.replace("\\", "/").split("/")
        ],
        key=lambda path: (len(path), path),
    )
    if not hits:
        raise FileNotFoundError("competition test.parquet not found")
    return Path(hits[0])


def _load_ice_gl_scores(
    work_dir: Path,
    test_parquet: Path,
    candidates_by_mid: Mapping[str, list[str]],
    ice_pkg: Path | str,
    gl_pkg: Path | str,
    *,
    budget_s: float,
    grace_s: float,
    device: str | None,
) -> tuple[dict[str, Any], dict[str, Any], int, int]:
    ice_pkg, gl_pkg = _shim_packages(Path(ice_pkg), Path(gl_pkg), work_dir)
    ice_module, gl_module, ice_dir, gl_dir = _load_forward_modules(
        ice_pkg,
        gl_pkg,
    )
    build_items = getattr(ice_module, "build_ice_input", None)
    run_ice = getattr(ice_module, "run_ice", None)
    run_gl = getattr(gl_module, "run_gl", None)
    if not callable(build_items) or not callable(run_ice) or not callable(run_gl):
        raise AttributeError("forward package is missing required functions")

    test = pd.read_parquet(test_parquet)
    items = build_items(test, dict(candidates_by_mid), covered_only=True)
    site = work_dir / "ice_site"
    forward_device = _resolve_device(device)
    ice_scores = _call_forward(
        run_ice,
        ice_dir,
        items,
        workdir=str(work_dir / "ice_work"),
        device=forward_device,
        budget_s=float(budget_s),
        site=str(site),
        grace_s=float(grace_s),
    )
    gl_scores = _call_forward(
        run_gl,
        gl_dir,
        items,
        workdir=str(work_dir / "gl_work"),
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
    return (
        ice_scores,
        gl_scores,
        _count_finite_scores(ice_scores),
        _count_finite_scores(gl_scores),
    )


def _swap_for_molecule(
    smiles: list[str],
    ice_scores: Mapping[str, Any] | None,
    gl_scores: Mapping[str, Any] | None,
    library_max: Mapping[str, float],
    *,
    molecule_id: str,
    abs_gap: float,
    rel_gap: float,
    library_gate: float,
    engine1_gate: bool,
    counters: dict[str, int],
) -> tuple[list[str], bool]:
    top = list(smiles[:25])
    tail = list(smiles[25:])
    if len(top) < 2:
        return list(smiles), False

    leader_formula = _formula(top[0])
    if not leader_formula:
        return list(smiles), False
    group_positions = [
        position
        for position, candidate in enumerate(top)
        if _formula(candidate) == leader_formula
    ]
    if len(group_positions) < 2:
        return list(smiles), False

    leader_ice = _score_lookup(ice_scores, top[0], _metric_key(top[0]))
    leader_gl = _score_lookup(gl_scores, top[0], _metric_key(top[0]))
    if leader_ice is None or leader_gl is None:
        counters["missing_leader_score"] += 1
        return list(smiles), False

    eligible_j = [
        position
        for position in group_positions
        if 1 <= position <= 3
        and _score_lookup(ice_scores, top[position], _metric_key(top[position])) is not None
        and _score_lookup(gl_scores, top[position], _metric_key(top[position])) is not None
    ]
    if not eligible_j:
        counters["no_challenger"] += 1
        return list(smiles), False

    z_ice = _z_scores(
        [
            _score_lookup(ice_scores, top[position], _metric_key(top[position]))
            for position in group_positions
        ]
    )
    z_gl = _z_scores(
        [
            _score_lookup(gl_scores, top[position], _metric_key(top[position]))
            for position in group_positions
        ]
    )
    z_ice_by_pos = {
        position: z_ice[index] for index, position in enumerate(group_positions)
    }
    z_gl_by_pos = {
        position: z_gl[index] for index, position in enumerate(group_positions)
    }

    ice_positions = [
        position
        for position in group_positions
        if _score_lookup(ice_scores, top[position], _metric_key(top[position])) is not None
    ]
    gl_positions = [
        position
        for position in group_positions
        if _score_lookup(gl_scores, top[position], _metric_key(top[position])) is not None
    ]
    ice_best = max(
        ice_positions,
        key=lambda position: (z_ice_by_pos[position], -position),
    )
    gl_best = max(
        gl_positions,
        key=lambda position: (z_gl_by_pos[position], -position),
    )
    if ice_best != gl_best or ice_best not in eligible_j:
        counters["argmax_mismatch"] += 1
        return list(smiles), False

    challenger = ice_best
    counters["consensus_groups"] += 1
    delta_ice = z_ice_by_pos[challenger] - z_ice_by_pos[0]
    delta_gl = z_gl_by_pos[challenger] - z_gl_by_pos[0]
    if min(delta_ice, delta_gl) < abs_gap:
        counters["gated_abs"] += 1
        return list(smiles), False

    # Relative-gap option chosen: compare each z-gap to rel_gap * |leader z|.
    if (
        delta_ice < rel_gap * abs(z_ice_by_pos[0])
        or delta_gl < rel_gap * abs(z_gl_by_pos[0])
    ):
        counters["gated_rel"] += 1
        return list(smiles), False

    if engine1_gate:
        leader_library = library_max.get(molecule_id)
        if leader_library is None or leader_library >= library_gate:
            counters["gated_lib"] += 1
            if leader_library is None:
                counters["missing_library"] += 1
            return list(smiles), False

    leader_key = _metric_key(top[0])
    challenger_key = _metric_key(top[challenger])
    if not leader_key or not challenger_key or leader_key == challenger_key:
        counters["dedup_dropped"] += 1
        return list(smiles), False

    revised = list(top)
    revised[0], revised[challenger] = revised[challenger], revised[0]
    combined = revised + tail
    if sorted(combined) != sorted(smiles):
        raise AssertionError("FCLC changed the candidate multiset")
    counters["swaps"] += 1
    return combined, True


def run_phase_fclc(
    work_dir: Path | str,
    sub_csv: Path | str,
    ice_pkg: Path | str,
    gl_pkg: Path | str,
    *,
    abs_gap: float = 0.04,
    rel_gap: float = 0.15,
    library_gate: float = 0.75,
    engine1_gate: bool = True,
    budget_s: float = 2400.0,
    grace_s: float = 300.0,
    device: str | None = None,
    audit_path: Path | str | None = None,
) -> dict[str, Any]:
    """Apply the FCLC double-consensus rank-1 swap to a submission."""
    work = Path(work_dir)
    submission_path = Path(sub_csv)
    audit_file = _default_audit_path(
        Path(audit_path) if audit_path is not None else None,
        _AUDIT_FCLC,
        work,
    )
    control = submission_path.read_bytes()
    counters = {
        "swaps": 0,
        "consensus_groups": 0,
        "gated_abs": 0,
        "gated_rel": 0,
        "gated_lib": 0,
        "argmax_mismatch": 0,
        "missing_leader_score": 0,
        "no_challenger": 0,
        "missing_library": 0,
        "dedup_dropped": 0,
    }
    audit: dict[str, Any] = {
        "stage": "fclc",
        "status": "started",
        "molecules": 0,
        "scored_ice": 0,
        "scored_gl": 0,
        **counters,
    }
    print("[FCLC] start", flush=True)
    try:
        for name, value in (
            ("abs_gap", abs_gap),
            ("rel_gap", rel_gap),
            ("library_gate", library_gate),
        ):
            if not math.isfinite(float(value)) or float(value) < 0:
                raise ValueError(f"{name} must be finite and non-negative")

        sub = pd.read_csv(
            submission_path,
            dtype=str,
            keep_default_na=False,
        )
        if list(sub.columns[:2]) != ["molecule_id", "smiles"]:
            raise ValueError("submission needs molecule_id and smiles columns")
        candidates_by_mid = {
            str(row.molecule_id): [
                value for value in str(row.smiles).split(";") if value
            ][:25]
            for row in sub.itertuples(index=False)
        }
        test_parquet = _find_test_parquet(work)
        ice_scores, gl_scores, n_ice, n_gl = _load_ice_gl_scores(
            work,
            test_parquet,
            candidates_by_mid,
            ice_pkg,
            gl_pkg,
            budget_s=budget_s,
            grace_s=grace_s,
            device=device,
        )
        library_max = _library_maxima(work) if engine1_gate else {}

        revised_lists: list[str] = []
        for row in sub.itertuples(index=False):
            molecule_id = str(row.molecule_id)
            original = [value for value in str(row.smiles).split(";") if value]
            revised, _swapped = _swap_for_molecule(
                original,
                ice_scores.get(molecule_id),
                gl_scores.get(molecule_id),
                library_max,
                molecule_id=molecule_id,
                abs_gap=float(abs_gap),
                rel_gap=float(rel_gap),
                library_gate=float(library_gate),
                engine1_gate=bool(engine1_gate),
                counters=counters,
            )
            revised_lists.append(";".join(revised))

        revised_frame = sub.copy()
        revised_frame["smiles"] = revised_lists
        if revised_frame.molecule_id.astype(str).tolist() != sub.molecule_id.astype(str).tolist():
            raise AssertionError("FCLC changed molecule order")
        for before, after in zip(
            sub.smiles.astype(str),
            revised_frame.smiles.astype(str),
            strict=True,
        ):
            if sorted(value for value in before.split(";") if value) != sorted(
                value for value in after.split(";") if value
            ):
                raise AssertionError("FCLC changed a candidate multiset")

        if counters["swaps"]:
            _write_submission_atomic(revised_frame, submission_path)
        audit.update(
            {
                "status": "applied" if counters["swaps"] else "noop",
                "molecules": int(len(sub)),
                "scored_ice": int(n_ice),
                "scored_gl": int(n_gl),
                **counters,
            }
        )
        _write_json(audit_file, audit)
        print(
            f"[FCLC] status={audit['status']} swaps={counters['swaps']} "
            f"consensus_groups={counters['consensus_groups']}",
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
                **counters,
            }
        )
        try:
            _write_json(audit_file, audit)
        except Exception:
            traceback.print_exc()
        print(f"[FCLC] fallback; submission preserved: {exc!r}", flush=True)
        return audit


__all__ = ["run_phase_fclc"]
