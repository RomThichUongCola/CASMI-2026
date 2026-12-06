"""Evaluate controlled analog editing on a key-disjoint timsTOF split."""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import resource
import time

import numpy as np
import pandas as pd

try:
    from src.casmi.analog import (
        binary_tanimoto,
        build_spectrum_lookup,
        rerank_parent_candidates,
    )
    from src.casmi.analog_edit import derive_analogs
except ImportError:
    from casmi.analog import (
        binary_tanimoto,
        build_spectrum_lookup,
        rerank_parent_candidates,
    )
    from casmi.analog_edit import derive_analogs

try:
    from src.casmi.fragment_edit import (
        FragmentVocabulary,
        derive_fragment_candidates,
    )
except ImportError:
    from casmi.fragment_edit import (
        FragmentVocabulary,
        derive_fragment_candidates,
    )

try:
    from .diagnose_dreams_retrieval import top_k_cosine
    from .eval_gen_candidate_coverage import (
        build_molecule_table,
        split_molecules_by_key,
    )
except ImportError:
    from diagnose_dreams_retrieval import top_k_cosine
    from eval_gen_candidate_coverage import (
        build_molecule_table,
        split_molecules_by_key,
    )


def _formula(smiles: str) -> str | None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(str(smiles))
    return CalcMolFormula(molecule) if molecule is not None else None


@lru_cache(maxsize=1)
def _tautomer_enumerator():
    from rdkit.Chem.MolStandardize import rdMolStandardize

    return rdMolStandardize.TautomerEnumerator()


@lru_cache(maxsize=200_000)
def _key14(smiles: str) -> str | None:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        return None
    try:
        Chem.RemoveStereochemistry(molecule)
        try:
            molecule = _tautomer_enumerator().Canonicalize(molecule)
        except Exception:
            # Some older RDKit builds expose a broken TautomerEnumerator
            # binding. A raw InChIKey14 is still a valid conservative key.
            pass
        key = Chem.MolToInchiKey(molecule)
    except Exception:
        return None
    return key[:14] if key else None


@lru_cache(maxsize=200_000)
def _fingerprint(smiles: str):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        return None
    return rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        fpSize=2048,
    ).GetFingerprint(molecule)


def _tanimoto(left, right) -> float:
    from rdkit import DataStructs

    if left is None or right is None:
        return 0.0
    return float(DataStructs.TanimotoSimilarity(left, right))


def _query_candidate_tanimoto(
    candidate_smiles: str,
    query_fingerprint: np.ndarray | None,
) -> float | None:
    if query_fingerprint is None:
        return None
    candidate = _fingerprint(candidate_smiles)
    if candidate is None:
        return None
    from rdkit import DataStructs

    candidate_array = np.zeros(2048, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(candidate, candidate_array)
    return binary_tanimoto(query_fingerprint, candidate_array)


def _candidate_score(
    parent_score: float,
    tanimoto: float,
    steps: int,
    *,
    query_tanimoto: float | None = None,
    fingerprint_weight: float = 0.0,
) -> float:
    penalty = 1.0 + 0.15 * max(0, int(steps) - 1)
    value = float((0.4 * max(0.0, parent_score) + 0.6 * tanimoto) / penalty)
    if query_tanimoto is not None:
        if not 0.0 <= fingerprint_weight <= 1.0:
            raise ValueError("fingerprint_weight must be between 0 and 1")
        value = (
            (1.0 - fingerprint_weight) * value
            + fingerprint_weight * float(query_tanimoto)
        )
    return value


def _apply_support_boost(
    generated: dict[str, dict],
    support_boost: float,
) -> None:
    """Add a small query-normalized bonus to fragment-supported candidates."""
    if not math.isfinite(float(support_boost)) or support_boost < 0:
        raise ValueError("support_boost must be finite and non-negative")
    if support_boost == 0:
        return
    max_support = max(
        (
            float(row.get("support") or 0)
            for row in generated.values()
            if row.get("method") == "fragment"
        ),
        default=0.0,
    )
    if max_support <= 0:
        return
    for row in generated.values():
        row["raw_score"] = float(row["score"])
        row["support_ratio"] = (
            float(row.get("support") or 0) / max_support
            if row.get("method") == "fragment"
            else 0.0
        )
        row["score"] = row["raw_score"] + float(support_boost) * row["support_ratio"]
        row["support_boost"] = float(support_boost)


def _ppm_error(mass: float, target_mass: float) -> float:
    return abs(float(mass) - float(target_mass)) / float(target_mass) * 1e6


def _rank_of(candidates: list[dict], target_key: str) -> int | None:
    for rank, candidate in enumerate(candidates, start=1):
        if candidate["key"] == target_key:
            return rank
    return None


def _best_parent_score(
    candidate_smiles: str,
    parent_smiles: list[str],
    parent_fingerprints: list,
    parent_scores: np.ndarray,
    steps: int,
    *,
    query_fingerprint: np.ndarray | None = None,
    fingerprint_weight: float = 0.0,
) -> float:
    candidate_fp = _fingerprint(candidate_smiles)
    if candidate_fp is None:
        return -math.inf
    query_tanimoto = _query_candidate_tanimoto(
        candidate_smiles,
        query_fingerprint,
    )
    best = -math.inf
    for smiles, fingerprint, score in zip(
        parent_smiles,
        parent_fingerprints,
        parent_scores,
    ):
        if fingerprint is None:
            continue
        del smiles
        value = _candidate_score(
            float(score),
            _tanimoto(candidate_fp, fingerprint),
            steps,
            query_tanimoto=query_tanimoto,
            fingerprint_weight=fingerprint_weight,
        )
        best = max(best, value)
    return best


def _evaluate_query_with_parents(
    query: pd.Series,
    gallery: pd.DataFrame,
    *,
    parent_indices: np.ndarray,
    parent_scores: np.ndarray,
    max_steps: int,
    max_per_parent: int,
    ppm: float,
    target_formula: str | None,
    fragment_vocabulary: FragmentVocabulary | None,
    fragment_max_per_parent: int,
    query_fingerprint_model: np.ndarray | None = None,
    candidate_fingerprint_weight: float = 0.0,
    support_boost: float = 0.0,
    include_gallery_candidates: bool = True,
) -> dict:
    target_mass = float(query["neutral_mass"])
    query_key = str(query["key"])
    target_key = _key14(str(query["smiles"])) or query_key
    tol_da = target_mass * ppm * 1e-6
    parents = gallery.iloc[np.asarray(parent_indices, dtype=np.int64)]
    parent_keys = parents["key"].astype(str).tolist()
    parent_smiles = parents["smiles"].astype(str).tolist()
    parent_metric_keys = [
        _key14(smiles) or key for smiles, key in zip(parent_smiles, parent_keys)
    ]
    if query_key in parent_keys or target_key in parent_metric_keys:
        raise AssertionError("query key leaked into parent retrieval")

    parent_fps = [_fingerprint(smiles) for smiles in parent_smiles]
    parent_scores = np.clip(
        np.asarray(parent_scores, dtype=np.float64),
        0.0,
        1.0,
    )

    generated: dict[str, dict] = {}
    manual_keys: set[str] = set()
    fragment_keys: set[str] = set()
    for index, (smiles, score) in enumerate(zip(parent_smiles, parent_scores)):
        del index
        products = derive_analogs(
            smiles,
            target_mass,
            tol_da=tol_da,
            max_steps=max_steps,
            max_candidates=max_per_parent,
            target_formula=target_formula,
        )
        for product in products:
            key = _key14(product.smiles)
            if key is None:
                continue
            manual_keys.add(key)
            value = _candidate_score(
                float(score),
                _tanimoto(_fingerprint(product.smiles), _fingerprint(smiles)),
                product.steps,
                query_tanimoto=_query_candidate_tanimoto(
                    product.smiles,
                    query_fingerprint_model,
                ),
                fingerprint_weight=candidate_fingerprint_weight,
            )
            previous = generated.get(key)
            if previous is not None and previous["score"] >= value:
                continue
            generated[key] = {
                "key": key,
                "smiles": product.smiles,
                "formula": product.formula,
                "mass": product.mass,
                "steps": product.steps,
                "transforms": product.transforms,
                "score": value,
                "source": "generated",
                "method": "manual",
                "support": 0,
                "core": None,
                "from_substituent": None,
                "to_substituent": None,
                "mass_error_ppm": _ppm_error(product.mass, target_mass),
            }

        if fragment_vocabulary is not None:
            fragment_products = derive_fragment_candidates(
                smiles,
                target_mass,
                fragment_vocabulary,
                tol_da=tol_da,
                max_candidates=fragment_max_per_parent,
                target_formula=target_formula,
            )
            for product in fragment_products:
                key = _key14(product.smiles)
                if key is None:
                    continue
                fragment_keys.add(key)
                value = _candidate_score(
                    float(score),
                    _tanimoto(
                        _fingerprint(product.smiles),
                        _fingerprint(smiles),
                    ),
                    product.steps,
                    query_tanimoto=_query_candidate_tanimoto(
                        product.smiles,
                        query_fingerprint_model,
                    ),
                    fingerprint_weight=candidate_fingerprint_weight,
                )
                value *= 1.0 + min(
                    0.25,
                    0.03 * math.log1p(product.support),
                )
                previous = generated.get(key)
                if previous is not None and previous["score"] >= value:
                    continue
                generated[key] = {
                    "key": key,
                    "smiles": product.smiles,
                    "formula": product.formula,
                    "mass": product.mass,
                    "steps": product.steps,
                    "transforms": product.transforms,
                    "score": value,
                    "source": "generated",
                    "method": "fragment",
                    "support": product.support,
                    "core": product.core,
                    "from_substituent": product.from_substituent,
                    "to_substituent": product.to_substituent,
                    "mass_error_ppm": _ppm_error(product.mass, target_mass),
                }

    _apply_support_boost(generated, support_boost)
    mixed = dict(generated)
    if include_gallery_candidates:
        gallery_masses = pd.to_numeric(
            gallery["neutral_mass"],
            errors="coerce",
        ).to_numpy(dtype=np.float64)
        mass_mask = np.abs(
            gallery_masses - target_mass
        ) / target_mass * 1e6 <= (ppm + 1e-9)
        gallery_candidates = gallery.loc[mass_mask]
        if target_formula is not None and "formula" in gallery_candidates.columns:
            gallery_candidates = gallery_candidates.loc[
                gallery_candidates["formula"].astype(str).eq(target_formula)
            ]
        for row in gallery_candidates.itertuples(index=False):
            key = _key14(str(row.smiles)) or str(row.key)
            if key == target_key:
                raise AssertionError("query key leaked into gallery candidates")
            value = _best_parent_score(
                str(row.smiles),
                parent_smiles,
                parent_fps,
                parent_scores,
                steps=0,
                query_fingerprint=query_fingerprint_model,
                fingerprint_weight=candidate_fingerprint_weight,
            )
            if not math.isfinite(value):
                continue
            record = {
                "key": key,
                "smiles": str(row.smiles),
                "formula": getattr(row, "formula", None),
                "mass": float(row.neutral_mass),
                "steps": 0,
                "transforms": (),
                "score": value,
                "source": "gallery",
                "mass_error_ppm": _ppm_error(row.neutral_mass, target_mass),
            }
            previous = mixed.get(key)
            if previous is None or previous["score"] < value:
                mixed[key] = record

    generated_ranked = sorted(
        generated.values(),
        key=lambda row: (-row["score"], row["steps"], row["key"]),
    )
    mixed_ranked = sorted(
        mixed.values(),
        key=lambda row: (-row["score"], row["steps"], row["key"]),
    )
    generated_rank = _rank_of(generated_ranked, target_key)
    mixed_rank = _rank_of(mixed_ranked, target_key)
    target_generated = target_key in generated
    generated_errors = [row["mass_error_ppm"] for row in generated_ranked]

    query_fp = _fingerprint(str(query["smiles"]))
    parent_tanimoto = [
        _tanimoto(query_fp, fingerprint)
        for fingerprint in parent_fps
        if fingerprint is not None
    ]
    return {
        "key": query_key,
        "metric_key": target_key,
        "formula": target_formula,
        "neutral_mass": target_mass,
        "parent_keys": parent_keys,
        "parent_scores": parent_scores.tolist(),
        "max_parent_tanimoto": max(parent_tanimoto, default=0.0),
        "target_generated": target_generated,
        "generated_exact_hits": int(target_generated),
        "mixed_exact_hits": int(mixed_rank is not None),
        "generated_rank": generated_rank,
        "mixed_rank": mixed_rank,
        "n_generated": len(generated_ranked),
        "n_manual_generated": len(manual_keys),
        "n_fragment_generated": len(fragment_keys),
        "n_mixed": len(mixed_ranked),
        "min_generated_mass_error_ppm": (
            min(generated_errors) if generated_errors else None
        ),
        "generated_top25": [
            {
                "key": row["key"],
                "smiles": row["smiles"],
                "score": row["score"],
                "steps": row["steps"],
                "transforms": row["transforms"],
                "method": row["method"],
                "support": row["support"],
                "core": row["core"],
                "from_substituent": row["from_substituent"],
                "to_substituent": row["to_substituent"],
            }
            for row in generated_ranked[:25]
        ],
        "mixed_top25": [
            {
                "key": row["key"],
                "smiles": row["smiles"],
                "score": row["score"],
                "steps": row["steps"],
                "source": row["source"],
            }
            for row in mixed_ranked[:25]
        ],
    }


def evaluate_query_analog_editing(
    query: pd.Series,
    gallery: pd.DataFrame,
    *,
    parents: int,
    max_steps: int,
    max_per_parent: int,
    ppm: float,
    target_formula: str | None,
    chunk_size: int = 8192,
    fragment_vocabulary: FragmentVocabulary | None = None,
    fragment_max_per_parent: int = 100,
    include_gallery_candidates: bool = True,
) -> dict:
    """Evaluate one query by retrieving parents and editing their structures."""
    if parents <= 0 or parents > len(gallery):
        raise ValueError("parents must be between 1 and the gallery size")
    if not math.isfinite(float(query["neutral_mass"])) or float(
        query["neutral_mass"]
    ) <= 0:
        raise ValueError("query neutral_mass must be finite and positive")
    if not math.isfinite(ppm) or ppm < 0:
        raise ValueError("ppm must be finite and non-negative")
    if str(query["key"]) in set(gallery["key"].astype(str)):
        raise AssertionError("query key leaked into gallery")

    query_embedding = np.asarray(query["embedding"], dtype=np.float32)[None, :]
    gallery_embeddings = np.stack(gallery["embedding"].tolist())
    scores, indices = top_k_cosine(
        query_embedding,
        gallery_embeddings,
        k=min(parents, len(gallery)),
        chunk_size=min(chunk_size, len(gallery)),
    )
    return _evaluate_query_with_parents(
        query,
        gallery,
        parent_indices=indices[0],
        parent_scores=scores[0],
        max_steps=max_steps,
        max_per_parent=max_per_parent,
        ppm=ppm,
        target_formula=target_formula,
        fragment_vocabulary=fragment_vocabulary,
        fragment_max_per_parent=fragment_max_per_parent,
        include_gallery_candidates=include_gallery_candidates,
    )


def _reciprocal_rank(rank: int | None, cutoff: int = 25) -> float:
    if rank is None or rank > cutoff:
        return 0.0
    return 1.0 / rank


def build_external_query_table(
    frame: pd.DataFrame,
    embeddings: np.ndarray,
    *,
    key_column: str,
) -> pd.DataFrame:
    """Normalize an external query parquet into the evaluator schema."""
    required = {key_column, "smiles", "neutral_mass"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if len(frame) != len(embeddings):
        raise ValueError("query embeddings must align with query rows")
    values = frame.reset_index(drop=True)
    return pd.DataFrame(
        {
            "key": values[key_column].astype(str).tolist(),
            "smiles": values["smiles"].astype(str).tolist(),
            "neutral_mass": pd.to_numeric(
                values["neutral_mass"],
                errors="coerce",
            ).tolist(),
            "formula": [
                _formula(smiles) for smiles in values["smiles"].astype(str)
            ],
            "embedding": [
                np.asarray(row, dtype=np.float32).copy()
                for row in np.asarray(embeddings)
            ],
        }
    )


def summarize_analog_editing(rows: list[dict]) -> dict:
    """Summarize analog-editing coverage and top-25 ranking metrics."""
    if not rows:
        return {
            "n_queries": 0,
            "generated_exact_rate": 0.0,
            "generated_recall25": 0.0,
            "generated_mrr": 0.0,
            "mixed_recall25": 0.0,
            "mixed_mrr": 0.0,
            "median_n_generated": 0.0,
            "median_n_manual_generated": 0.0,
            "median_n_fragment_generated": 0.0,
            "median_n_mixed": 0.0,
            "median_min_generated_mass_error_ppm": 0.0,
            "median_max_parent_tanimoto": 0.0,
            "parent_key_leaks": 0,
        }

    count = len(rows)
    mass_errors = [
        row["min_generated_mass_error_ppm"]
        for row in rows
        if row["min_generated_mass_error_ppm"] is not None
    ]
    return {
        "n_queries": count,
        "generated_exact_rate": sum(
            bool(row["target_generated"]) for row in rows
        )
        / count,
        "generated_recall25": sum(
            row["generated_rank"] is not None and row["generated_rank"] <= 25
            for row in rows
        )
        / count,
        "generated_mrr": sum(
            _reciprocal_rank(row["generated_rank"]) for row in rows
        )
        / count,
        "mixed_recall25": sum(
            row["mixed_rank"] is not None and row["mixed_rank"] <= 25
            for row in rows
        )
        / count,
        "mixed_mrr": sum(_reciprocal_rank(row["mixed_rank"]) for row in rows)
        / count,
        "median_n_generated": float(
            np.median([row["n_generated"] for row in rows])
        ),
        "median_n_manual_generated": float(
            np.median([row.get("n_manual_generated", 0) for row in rows])
        ),
        "median_n_fragment_generated": float(
            np.median([row.get("n_fragment_generated", 0) for row in rows])
        ),
        "median_n_mixed": float(np.median([row["n_mixed"] for row in rows])),
        "median_min_generated_mass_error_ppm": (
            float(np.median(mass_errors)) if mass_errors else 0.0
        ),
        "median_max_parent_tanimoto": float(
            np.median([row["max_parent_tanimoto"] for row in rows])
        ),
        "parent_key_leaks": sum(
            row["key"] in set(row["parent_keys"]) for row in rows
        ),
    }


def evaluate_analog_editing(
    frame: pd.DataFrame,
    embeddings: np.ndarray,
    *,
    instrument: str = "timsTOF",
    gallery_instrument: str | None = None,
    val_fraction: float = 0.05,
    max_queries: int = 192,
    parents: int = 8,
    max_steps: int = 2,
    max_per_parent: int = 60,
    ppm: float = 10.0,
    chunk_size: int = 8192,
    seed: int = 0,
    oracle_formula: bool = False,
    fragment_vocabulary: FragmentVocabulary | None = None,
    fragment_max_per_parent: int = 100,
    parent_rerank_spectra: bool = False,
    parent_pool: int = 256,
    spectral_weight: float = 0.25,
    spectral_max_spectra: int = 8,
    support_boost: float = 0.0,
    include_gallery_candidates: bool = True,
) -> dict:
    """Run query-level analog editing on a key-disjoint instrument holdout."""
    if parent_rerank_spectra:
        if parent_pool < parents:
            raise ValueError("parent_pool must be at least parents")
        if not 0.0 <= spectral_weight <= 1.0:
            raise ValueError("spectral_weight must be between 0 and 1")
        if spectral_max_spectra < 1:
            raise ValueError("spectral_max_spectra must be positive")
    query_molecules = build_molecule_table(
        frame,
        embeddings,
        instrument=instrument,
    )
    if not len(query_molecules):
        raise ValueError("no molecules for the requested instrument")
    query_molecules["formula"] = query_molecules["smiles"].map(_formula)
    gallery, queries = split_molecules_by_key(
        query_molecules,
        seed=seed,
        val_fraction=val_fraction,
    )
    if gallery_instrument is not None:
        expanded_instrument = (
            None
            if str(gallery_instrument).lower() == "all"
            else gallery_instrument
        )
        expanded = build_molecule_table(
            frame,
            embeddings,
            instrument=expanded_instrument,
        )
        if not len(expanded):
            raise ValueError("no molecules for the requested gallery")
        expanded["formula"] = expanded["smiles"].map(_formula)
        query_keys = set(queries["key"].astype(str))
        gallery = expanded.loc[
            ~expanded["key"].astype(str).isin(query_keys)
        ].reset_index(drop=True)
    queries = queries.loc[
        pd.to_numeric(queries["neutral_mass"], errors="coerce").gt(0)
    ].reset_index(drop=True)
    if max_queries:
        queries = queries.head(max_queries)
    if not len(queries):
        raise ValueError("no queries after mass filtering")
    if set(gallery["key"]) & set(queries["key"]):
        raise AssertionError("query keys leaked into gallery")

    query_embeddings = np.stack(queries["embedding"].tolist())
    gallery_embeddings = np.stack(gallery["embedding"].tolist())
    spectrum_lookup = {}
    query_spectrum_lookup = {}
    if parent_rerank_spectra:
        query_rows = frame.loc[
            frame["instrument"]
            .astype(str)
            .str.contains(str(instrument), case=False, na=False)
        ]
        gallery_rows = frame
        if gallery_instrument is not None:
            if str(gallery_instrument).lower() != "all":
                gallery_rows = frame.loc[
                    frame["instrument"]
                    .astype(str)
                    .str.contains(str(gallery_instrument), case=False, na=False)
                ]
        spectrum_lookup = build_spectrum_lookup(
            gallery_rows,
            key_column="key",
            mz_column="mz",
            intensity_column="intensity",
            max_spectra=spectral_max_spectra,
        )
        query_spectrum_lookup = build_spectrum_lookup(
            query_rows,
            key_column="key",
            mz_column="mz",
            intensity_column="intensity",
            max_spectra=spectral_max_spectra,
        )
    parent_scores, parent_indices = top_k_cosine(
        query_embeddings,
        gallery_embeddings,
        k=min(parent_pool if parent_rerank_spectra else parents, len(gallery)),
        chunk_size=chunk_size,
    )

    rows = []
    for position, (_, query) in enumerate(queries.iterrows()):
        query_parent_indices = parent_indices[position]
        query_parent_scores = parent_scores[position]
        if parent_rerank_spectra:
            query_parent_indices, query_parent_scores = rerank_parent_candidates(
                query_parent_indices,
                query_parent_scores,
                query_spectrum_lookup.get(str(query["key"]), ()),
                gallery["key"].astype(str).tolist(),
                spectrum_lookup,
                top_k=parents,
                spectral_weight=spectral_weight,
            )
        target_formula = (
            str(query["formula"])
            if oracle_formula and isinstance(query["formula"], str)
            else None
        )
        rows.append(
            _evaluate_query_with_parents(
                query,
                gallery,
                parent_indices=query_parent_indices,
                parent_scores=query_parent_scores,
                max_steps=max_steps,
                max_per_parent=max_per_parent,
                ppm=ppm,
                target_formula=target_formula,
                fragment_vocabulary=fragment_vocabulary,
                fragment_max_per_parent=fragment_max_per_parent,
                support_boost=support_boost,
                include_gallery_candidates=include_gallery_candidates,
            )
        )
        if (position + 1) % 5 == 0:
            print(
                f"[analog-edit] {position + 1}/{len(queries)}",
                flush=True,
            )

    summary = summarize_analog_editing(rows)
    summary["oracle_formula"] = bool(oracle_formula)
    return {
        "evaluation_mode": "key_split",
        "instrument": instrument,
        "oracle_formula": bool(oracle_formula),
        "n_gallery": len(gallery),
        "n_queries": len(rows),
        "config": {
            "parents": parents,
            "max_steps": max_steps,
            "max_per_parent": max_per_parent,
            "ppm": ppm,
            "val_fraction": val_fraction,
            "seed": seed,
            "gallery_instrument": gallery_instrument,
            "fragment_vocabulary": fragment_vocabulary is not None,
            "fragment_max_per_parent": fragment_max_per_parent,
            "parent_rerank_spectra": parent_rerank_spectra,
            "parent_pool": parent_pool,
            "spectral_weight": spectral_weight,
            "spectral_max_spectra": spectral_max_spectra,
            "support_boost": support_boost,
            "include_gallery_candidates": include_gallery_candidates,
        },
        "fragment_vocabulary_metadata": (
            dict(fragment_vocabulary.metadata)
            if fragment_vocabulary is not None
            else None
        ),
        "summary": summary,
        "gallery_keys": gallery["key"].astype(str).tolist(),
        "query_keys": queries["key"].astype(str).tolist(),
        "rows": rows,
    }


def evaluate_external_queries(
    frame: pd.DataFrame,
    embeddings: np.ndarray,
    query_frame: pd.DataFrame,
    query_embeddings: np.ndarray,
    *,
    key_column: str = "key14",
    instrument: str = "timsTOF",
    gallery_instrument: str | None = None,
    max_queries: int = 0,
    parents: int = 8,
    max_steps: int = 2,
    max_per_parent: int = 60,
    ppm: float = 10.0,
    chunk_size: int = 8192,
    oracle_formula: bool = False,
    fragment_vocabulary: FragmentVocabulary | None = None,
    fragment_max_per_parent: int = 100,
    parent_rerank_spectra: bool = False,
    parent_pool: int = 256,
    spectral_weight: float = 0.25,
    spectral_max_spectra: int = 8,
    support_boost: float = 0.0,
    include_gallery_candidates: bool = True,
) -> dict:
    """Evaluate a disjoint external query set against the full train gallery."""
    if parent_rerank_spectra:
        if parent_pool < parents:
            raise ValueError("parent_pool must be at least parents")
        if not 0.0 <= spectral_weight <= 1.0:
            raise ValueError("spectral_weight must be between 0 and 1")
        if spectral_max_spectra < 1:
            raise ValueError("spectral_max_spectra must be positive")
    gallery_target = gallery_instrument or instrument
    gallery_filter = (
        None if str(gallery_target).lower() == "all" else gallery_target
    )
    gallery = build_molecule_table(
        frame,
        embeddings,
        instrument=gallery_filter,
    )
    if not len(gallery):
        raise ValueError("no molecules for the requested instrument")
    gallery["formula"] = gallery["smiles"].map(_formula)
    queries = build_external_query_table(
        query_frame,
        query_embeddings,
        key_column=key_column,
    )
    overlap = set(gallery["key"]) & set(queries["key"])
    if overlap:
        raise AssertionError(f"query/train gallery key overlap: {sorted(overlap)}")
    queries = queries.loc[
        pd.to_numeric(queries["neutral_mass"], errors="coerce").gt(0)
    ].reset_index(drop=True)
    if max_queries:
        queries = queries.head(max_queries)
    if not len(queries):
        raise ValueError("no external queries after mass filtering")

    query_matrix = np.stack(queries["embedding"].tolist())
    gallery_matrix = np.stack(gallery["embedding"].tolist())
    gallery_spectrum_lookup = {}
    query_spectrum_lookup = {}
    if parent_rerank_spectra:
        if gallery_filter is None:
            gallery_rows = frame
        else:
            gallery_rows = frame.loc[
                frame["instrument"]
                .astype(str)
                .str.contains(str(gallery_filter), case=False, na=False)
            ]
        gallery_spectrum_lookup = build_spectrum_lookup(
            gallery_rows,
            key_column="key",
            mz_column="mz",
            intensity_column="intensity",
            max_spectra=spectral_max_spectra,
        )
        query_mz_column = (
            "ms2_mzs" if "ms2_mzs" in query_frame.columns else "mz"
        )
        query_intensity_column = (
            "ms2_it" if "ms2_it" in query_frame.columns else "intensity"
        )
        query_spectrum_lookup = build_spectrum_lookup(
            query_frame,
            key_column=key_column,
            mz_column=query_mz_column,
            intensity_column=query_intensity_column,
            max_spectra=spectral_max_spectra,
        )
    parent_scores, parent_indices = top_k_cosine(
        query_matrix,
        gallery_matrix,
        k=min(parent_pool if parent_rerank_spectra else parents, len(gallery)),
        chunk_size=chunk_size,
    )
    rows = []
    for position, (_, query) in enumerate(queries.iterrows()):
        query_parent_indices = parent_indices[position]
        query_parent_scores = parent_scores[position]
        if parent_rerank_spectra:
            query_parent_indices, query_parent_scores = rerank_parent_candidates(
                query_parent_indices,
                query_parent_scores,
                query_spectrum_lookup.get(str(query["key"]), ()),
                gallery["key"].astype(str).tolist(),
                gallery_spectrum_lookup,
                top_k=parents,
                spectral_weight=spectral_weight,
            )
        target_formula = (
            str(query["formula"])
            if oracle_formula and isinstance(query["formula"], str)
            else None
        )
        rows.append(
            _evaluate_query_with_parents(
                query,
                gallery,
                parent_indices=query_parent_indices,
                parent_scores=query_parent_scores,
                max_steps=max_steps,
                max_per_parent=max_per_parent,
                ppm=ppm,
                target_formula=target_formula,
                fragment_vocabulary=fragment_vocabulary,
                fragment_max_per_parent=fragment_max_per_parent,
                support_boost=support_boost,
                include_gallery_candidates=include_gallery_candidates,
            )
        )
        if (position + 1) % 5 == 0:
            print(
                f"[external-query] {position + 1}/{len(queries)}",
                flush=True,
            )

    summary = summarize_analog_editing(rows)
    summary["oracle_formula"] = bool(oracle_formula)
    return {
        "evaluation_mode": "external_query",
        "instrument": instrument,
        "oracle_formula": bool(oracle_formula),
        "n_gallery": len(gallery),
        "n_queries": len(rows),
        "config": {
            "parents": parents,
            "max_steps": max_steps,
            "max_per_parent": max_per_parent,
            "ppm": ppm,
            "key_column": key_column,
            "gallery_instrument": gallery_instrument,
            "fragment_vocabulary": fragment_vocabulary is not None,
            "fragment_max_per_parent": fragment_max_per_parent,
            "parent_rerank_spectra": parent_rerank_spectra,
            "parent_pool": parent_pool,
            "spectral_weight": spectral_weight,
            "spectral_max_spectra": spectral_max_spectra,
            "support_boost": support_boost,
            "include_gallery_candidates": include_gallery_candidates,
        },
        "fragment_vocabulary_metadata": (
            dict(fragment_vocabulary.metadata)
            if fragment_vocabulary is not None
            else None
        ),
        "summary": summary,
        "gallery_keys": gallery["key"].astype(str).tolist(),
        "query_keys": queries["key"].astype(str).tolist(),
        "rows": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--embeddings", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--instrument", default="timsTOF")
    parser.add_argument(
        "--gallery-instrument",
        default=None,
        help=(
            "Use a separate structure/spectrum gallery for parent retrieval. "
            "Pass 'all' to use every instrument in --train."
        ),
    )
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-queries", type=int, default=192)
    parser.add_argument("--parents", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=2, choices=(1, 2))
    parser.add_argument("--max-per-parent", type=int, default=60)
    parser.add_argument("--ppm", type=float, default=10.0)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--oracle-formula", action="store_true")
    parser.add_argument("--fragment-vocabulary", type=Path)
    parser.add_argument("--fragment-max-per-parent", type=int, default=100)
    parser.add_argument("--parent-rerank-spectra", action="store_true")
    parser.add_argument("--parent-pool", type=int, default=256)
    parser.add_argument("--spectral-weight", type=float, default=0.25)
    parser.add_argument("--spectral-max-spectra", type=int, default=8)
    parser.add_argument("--support-boost", type=float, default=0.0)
    parser.add_argument("--generated-only", action="store_true")
    parser.add_argument("--query", type=Path)
    parser.add_argument("--query-embeddings", type=Path)
    parser.add_argument("--query-key-column", default="key14")
    return parser.parse_args()


def main() -> None:
    started = time.monotonic()
    args = parse_args()
    gallery_columns = ["key", "smiles", "neutral_mass", "instrument"]
    if args.parent_rerank_spectra:
        gallery_columns.extend(["mz", "intensity"])
    frame = pd.read_parquet(
        args.train,
        columns=gallery_columns,
    )
    embeddings = np.load(args.embeddings, mmap_mode="r")
    if len(frame) != len(embeddings):
        raise ValueError(
            f"embedding rows {len(embeddings)} != parquet rows {len(frame)}"
        )
    fragment_vocabulary = None
    if args.fragment_vocabulary is not None:
        fragment_vocabulary = FragmentVocabulary.from_dict(
            json.loads(args.fragment_vocabulary.read_text(encoding="utf-8"))
        )
    if (args.query is None) != (args.query_embeddings is None):
        raise ValueError("--query and --query-embeddings must be used together")
    if args.query is not None:
        query_columns = [
            args.query_key_column,
            "smiles",
            "neutral_mass",
        ]
        if args.parent_rerank_spectra:
            query_columns.extend(["ms2_mzs", "ms2_it"])
        query_frame = pd.read_parquet(
            args.query,
            columns=query_columns,
        )
        query_embeddings = np.load(args.query_embeddings)
        result = evaluate_external_queries(
            frame,
            embeddings,
            query_frame,
            query_embeddings,
            key_column=args.query_key_column,
            instrument=args.instrument,
            gallery_instrument=args.gallery_instrument,
            max_queries=args.max_queries,
            parents=args.parents,
            max_steps=args.max_steps,
            max_per_parent=args.max_per_parent,
            ppm=args.ppm,
            chunk_size=args.chunk_size,
            oracle_formula=args.oracle_formula,
            fragment_vocabulary=fragment_vocabulary,
            fragment_max_per_parent=args.fragment_max_per_parent,
            parent_rerank_spectra=args.parent_rerank_spectra,
            parent_pool=args.parent_pool,
            spectral_weight=args.spectral_weight,
            spectral_max_spectra=args.spectral_max_spectra,
            support_boost=args.support_boost,
            include_gallery_candidates=not args.generated_only,
        )
    else:
        gallery_instrument = args.gallery_instrument
        result = evaluate_analog_editing(
            frame,
            embeddings,
            instrument=args.instrument,
            gallery_instrument=gallery_instrument,
            val_fraction=args.val_fraction,
            max_queries=args.max_queries,
            parents=args.parents,
            max_steps=args.max_steps,
            max_per_parent=args.max_per_parent,
            ppm=args.ppm,
            chunk_size=args.chunk_size,
            seed=args.seed,
            oracle_formula=args.oracle_formula,
            fragment_vocabulary=fragment_vocabulary,
            fragment_max_per_parent=args.fragment_max_per_parent,
            parent_rerank_spectra=args.parent_rerank_spectra,
            parent_pool=args.parent_pool,
            spectral_weight=args.spectral_weight,
            spectral_max_spectra=args.spectral_max_spectra,
            support_boost=args.support_boost,
            include_gallery_candidates=not args.generated_only,
        )
    result["fragment_vocabulary_path"] = (
        str(args.fragment_vocabulary)
        if args.fragment_vocabulary is not None
        else None
    )
    result["runtime"] = {
        "seconds": round(time.monotonic() - started, 3),
        "peak_rss_kib": int(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    main()
