"""Export final Class-3 proxy candidates as a verifier-friendly table.

The notebook runs this function after the frozen pipeline has finished.  It only
reads the final ``submission.csv`` and in-memory pipeline dictionaries; it never
changes the answer file.  Keeping the exporter separate makes the notebook cell
small and lets the candidate schema be tested locally on a synthetic submission.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import pandas as pd


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value if isinstance(item, str) and item]


def _identity(
    identity_fn: Callable[[str], Any] | None,
    smiles: str,
) -> str | None:
    if identity_fn is None:
        return None
    try:
        value = identity_fn(smiles)
    except Exception:
        return None
    if isinstance(value, (tuple, list)):
        value = value[0] if value else None
    return str(value) if value else None


def _rank_map(
    candidates: Iterable[str],
    identity_fn: Callable[[str], Any] | None,
) -> dict[str, int]:
    ranks: dict[str, int] = {}
    for rank, smiles in enumerate(_as_list(candidates), 1):
        key = _identity(identity_fn, smiles)
        if key is not None:
            ranks.setdefault(key, rank)
    return ranks


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _lookup_scores(
    scores: Mapping[str, Any] | None,
    smiles: str,
    key: str | None,
) -> float | None:
    if not isinstance(scores, Mapping):
        return None
    for candidate in (smiles, key):
        if candidate is not None and candidate in scores:
            value = _finite(scores[candidate])
            if value is not None:
                return value
    return None


def _formula(smiles: str) -> str | None:
    try:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors

        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None
        return str(rdMolDescriptors.CalcMolFormula(molecule))
    except Exception:
        return None


def _fusion_scores(
    scope: Mapping[str, Any],
    molecule_id: str,
    identity_fn: Callable[[str], Any] | None,
) -> dict[str, float]:
    first = _as_list((scope.get("PREFUSION_LISTS") or {}).get(molecule_id, []))
    engine = (scope.get("ENG") or {}).get(molecule_id, {})
    second = _as_list(
        engine.get("smiles", []) if isinstance(engine, Mapping) else engine
    )
    fusion = scope.get("metric_fusion")
    scores: dict[str, float] = {}
    if callable(fusion) and (first or second):
        try:
            candidates, values, _ = fusion(
                first,
                second,
                identity_fn,
                alpha=float(scope.get("ALPHA", 0.6)),
                offset=float(scope.get("KRR", 3.0)),
                limit=max(40, len(first) + len(second)),
            )
            for smiles, value in zip(candidates, values, strict=False):
                key = _identity(identity_fn, smiles)
                number = _finite(value)
                if key is not None and number is not None:
                    scores.setdefault(key, number)
        except Exception:
            scores.clear()
    if not scores:
        offset = float(scope.get("KRR", 3.0))
        alpha = float(scope.get("ALPHA", 0.6))
        for candidates, weight in ((first, 1.0), (second, alpha)):
            for rank, smiles in enumerate(candidates, 1):
                key = _identity(identity_fn, smiles)
                if key is not None and key not in scores:
                    scores[key] = weight / (offset + rank)
    return scores


def export_evidence(scope: Mapping[str, Any], root: str | Path) -> pd.DataFrame:
    """Write ``frozen_candidate_evidence.parquet`` and a small manifest.

    ``scope`` is the notebook globals mapping.  Optional pipeline objects are
    handled defensively so a missing auxiliary source is represented by zero
    ranks rather than aborting the export.
    """

    root = Path(root)
    submission_path = root / "submission.csv"
    before = submission_path.read_bytes()
    submission = pd.read_csv(
        submission_path,
        dtype=str,
        keep_default_na=False,
    )
    assert list(submission.columns) == ["molecule_id", "smiles"]
    assert submission["molecule_id"].is_unique

    identity_fn = scope.get("metric_identity")
    active = {
        str(value)
        for value in scope.get("te", pd.DataFrame()).get("molecule_id", [])
    }
    base = scope.get("BASE") or {}
    prefusion = scope.get("PREFUSION_LISTS") or {}
    engine = scope.get("ENG") or {}
    pubchem = scope.get("PC") or {}
    base_tail = scope.get("BASE_TAIL_CANDIDATES") or {}
    overflow = scope.get("FUSION_OVERFLOW") or {}
    ice_scores = scope.get("ICE_SCORES") or {}
    n1_gl_mids = set(scope.get("N1_GL_MIDS") or [])
    gl_of = scope.get("gl_of")

    rows: list[dict[str, Any]] = []
    for row in submission.itertuples(index=False):
        molecule_id = str(row.molecule_id)
        candidates = [
            token.strip()
            for token in str(row.smiles).split(";")
            if token.strip()
        ]
        base_entry = base.get(molecule_id, ([], [], 0.0, [], []))
        base_smiles = _as_list(
            base_entry[0] if isinstance(base_entry, (tuple, list)) and base_entry else []
        )
        base_pc = base_entry[2] if isinstance(base_entry, (tuple, list)) and len(base_entry) > 2 else 0.0
        engine_entry = engine.get(molecule_id, {})
        engine_smiles = _as_list(
            engine_entry.get("smiles", [])
            if isinstance(engine_entry, Mapping)
            else engine_entry
        )
        pc_entry = pubchem.get(molecule_id, {})
        if isinstance(pc_entry, Mapping):
            pc_smiles = _as_list(pc_entry.get("pc", []))
            promotion = pc_entry.get("promotion_evidence") or {}
        else:
            pc_smiles = []
            promotion = {}
        maps = {
            "main": _rank_map(base_smiles, identity_fn),
            "prefusion": _rank_map(prefusion.get(molecule_id, []), identity_fn),
            "engine2": _rank_map(engine_smiles, identity_fn),
            "pubchem": _rank_map(pc_smiles, identity_fn),
            "base_tail": _rank_map(base_tail.get(molecule_id, []), identity_fn),
            "fusion_overflow": _rank_map(overflow.get(molecule_id, []), identity_fn),
        }
        fusion_scores = _fusion_scores(scope, molecule_id, identity_fn)
        if callable(gl_of):
            try:
                gl_scores = gl_of(molecule_id) or {}
            except Exception:
                gl_scores = {}
        else:
            gl_scores = {}
        ice = ice_scores.get(molecule_id, {}) if isinstance(ice_scores, Mapping) else {}

        for final_rank, smiles in enumerate(candidates, 1):
            key = _identity(identity_fn, smiles)
            source_ranks = {
                f"{name}_rank": values.get(key, 0) if key is not None else 0
                for name, values in maps.items()
            }
            source_count = sum(value > 0 for value in source_ranks.values())
            promotion_entry = {}
            if isinstance(promotion, Mapping) and key is not None:
                promotion_entry = promotion.get(key) or {}
            if not isinstance(promotion_entry, Mapping):
                promotion_entry = {}
            rows.append(
                {
                    "molecule_id": molecule_id,
                    "candidate_index": final_rank,
                    "baseline_rank": final_rank,
                    "final_rank": final_rank,
                    "smiles": smiles,
                    "candidate_key": key,
                    "metric_key": key,
                    "processed": molecule_id in active,
                    "library_max": _finite(base_pc) or 0.0,
                    "proxy_gl": molecule_id in n1_gl_mids,
                    "ice": _lookup_scores(ice, smiles, key),
                    "gl": _lookup_scores(gl_scores, smiles, key),
                    "rrf_score": (
                        fusion_scores.get(key)
                        if key is not None and key in fusion_scores
                        else None
                    ),
                    "popularity": _finite(promotion_entry.get("pop")) or 0.0,
                    "pubchem_s": _finite(promotion_entry.get("S")),
                    "pubchem_raw_fz": _finite(promotion_entry.get("raw_fz")),
                    "formula": _formula(smiles),
                    **source_ranks,
                    "source_count": source_count,
                    "in_pool": float(
                        source_ranks["main_rank"] > 0
                        or source_ranks["base_tail_rank"] > 0
                    ),
                    "is_generated": float(source_ranks["engine2_rank"] > 0),
                    "source_prefusion": float(source_ranks["prefusion_rank"] > 0),
                    "source_engine2": float(source_ranks["engine2_rank"] > 0),
                    "source_pubchem": float(source_ranks["pubchem_rank"] > 0),
                    "source_base_tail": float(source_ranks["base_tail_rank"] > 0),
                    "source_fusion_overflow": float(
                        source_ranks["fusion_overflow_rank"] > 0
                    ),
                    "source_2": float(source_ranks["pubchem_rank"] > 0),
                    "source_3": float(source_ranks["main_rank"] > 0),
                }
            )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("submission.csv has no candidates")
    frame["formula"] = frame["formula"].fillna("unknown")
    frame["formula_freq"] = frame.groupby(
        ["molecule_id", "formula"], sort=False
    )["smiles"].transform("size")
    leader_formula = (
        frame.sort_values(["molecule_id", "final_rank"])
        .drop_duplicates("molecule_id")
        .set_index("molecule_id")["formula"]
        .to_dict()
    )
    frame["formula_matches_leader"] = [
        float(formula == leader_formula.get(molecule_id))
        for molecule_id, formula in zip(
            frame["molecule_id"], frame["formula"], strict=True
        )
    ]
    frame["formula_is_mode"] = (
        frame.groupby("molecule_id")["formula_freq"].transform("max")
        == frame["formula_freq"]
    ).astype(float)
    frame["ranker_score"] = frame["rrf_score"].where(
        frame["rrf_score"].notna(),
        -frame["final_rank"].astype(float),
    )
    grouped = frame.groupby("molecule_id", sort=False)["ranker_score"]
    mean = grouped.transform("mean")
    std = grouped.transform(lambda values: values.std(ddof=0)).replace(0.0, np.nan)
    frame["score_z"] = ((frame["ranker_score"] - mean) / std).fillna(0.0)
    frame["score_gap"] = grouped.transform("max") - frame["ranker_score"]
    frame["log_popularity"] = np.log1p(frame["popularity"].clip(lower=0))

    after = submission_path.read_bytes()
    assert after == before, "submission.csv changed during evidence export"
    frame.to_parquet(root / "frozen_candidate_evidence.parquet", index=False)
    manifest = {
        "rows": len(frame),
        "molecules": int(frame["molecule_id"].nunique()),
        "processed_molecules": int(frame.loc[frame["processed"], "molecule_id"].nunique()),
        "columns": list(frame.columns),
        "submission_sha256": hashlib.sha256(before).hexdigest(),
        "e004_candidate_inputs_sha256": (
            hashlib.sha256((root / "e004_candidate_inputs.json").read_bytes()).hexdigest()
            if (root / "e004_candidate_inputs.json").is_file()
            else None
        ),
        "source": "post-pipeline frozen submission",
    }
    (root / "c3proxy_export_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "C3 EVIDENCE EXPORT",
        json.dumps({key: manifest[key] for key in ("rows", "molecules", "processed_molecules")}),
        flush=True,
    )
    return frame
