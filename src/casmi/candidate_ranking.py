"""Deterministic fusion helpers for candidate-list ranking experiments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import numpy as np


CandidateSources = Mapping[str, Sequence[tuple[str, str]]]


def reciprocal_rank_scores(
    sources: CandidateSources,
    *,
    weights: Mapping[str, float] | None = None,
    rank_constant: float = 10.0,
) -> dict[str, float]:
    """Fuse source rankings, counting each canonical identity once per source."""
    if not math.isfinite(rank_constant) or rank_constant < 0:
        raise ValueError("rank_constant must be finite and non-negative")
    weights = weights or {name: 1.0 for name in sources}
    scores: dict[str, float] = {}
    for name, candidates in sources.items():
        weight = float(weights.get(name, 1.0))
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("source weights must be finite and non-negative")
        seen: set[str] = set()
        for rank, (identity, _smiles) in enumerate(candidates, start=1):
            if not identity or identity in seen:
                continue
            seen.add(identity)
            scores[identity] = scores.get(identity, 0.0) + (
                weight / (rank_constant + rank)
            )
    return scores


def zscore(values: Mapping[str, float | None]) -> dict[str, float]:
    """Standardize finite values; missing values become the query mean (zero)."""
    finite = np.asarray(
        [
            float(value)
            for value in values.values()
            if value is not None and math.isfinite(float(value))
        ],
        dtype=np.float64,
    )
    if finite.size == 0:
        return {key: 0.0 for key in values}
    mean = float(finite.mean())
    scale = float(finite.std(ddof=1)) if finite.size > 1 else 0.0
    if scale <= 1e-12:
        return {key: 0.0 for key in values}
    return {
        key: (
            (float(value) - mean) / scale
            if value is not None and math.isfinite(float(value))
            else 0.0
        )
        for key, value in values.items()
    }


def blend_score_maps(
    primary: Mapping[str, float],
    secondary: Mapping[str, float | None],
    *,
    secondary_weight: float,
) -> dict[str, float]:
    """Blend two per-query score maps after robust standardization."""
    if not math.isfinite(secondary_weight):
        raise ValueError("secondary_weight must be finite")
    primary_z = zscore(primary)
    secondary_z = zscore({key: secondary.get(key) for key in primary})
    return {
        key: primary_z[key] + secondary_weight * secondary_z[key]
        for key in primary
    }


def rank_metrics(
    candidates: Mapping[str, Sequence[str]],
    truth: Mapping[str, str],
    *,
    cutoff: int = 25,
) -> dict[str, float | int]:
    """MRR@k, top-1 and coverage over a fixed query set."""
    if set(candidates) != set(truth):
        raise ValueError("candidate and truth query sets differ")
    reciprocal_ranks = []
    covered = 0
    top1 = 0
    for query, target in truth.items():
        rank = None
        seen: set[str] = set()
        for candidate in candidates[query]:
            identity = str(candidate)
            if not identity or identity in seen:
                continue
            seen.add(identity)
            if identity == target:
                rank = len(seen)
                break
        hit = rank is not None and rank <= cutoff
        covered += hit
        top1 += rank == 1
        reciprocal_ranks.append(1.0 / rank if hit else 0.0)
    count = len(truth)
    return {
        "molecules": count,
        "covered": covered,
        "coverage": covered / count if count else 0.0,
        "top1": top1 / count if count else 0.0,
        "mrr": float(np.mean(reciprocal_ranks)) if count else 0.0,
    }


def protect_prefix(
    original: Sequence[str],
    reranked: Sequence[str],
    *,
    prefix: int,
    limit: int = 25,
) -> list[str]:
    """Keep an original prefix, then fill from a reranked list without duplicates."""
    if prefix < 0:
        raise ValueError("prefix must be non-negative")
    if limit < prefix:
        raise ValueError("limit must be at least prefix")
    output = []
    seen = set()
    for value in list(original[:prefix]) + list(reranked):
        if not value or value in seen:
            continue
        seen.add(value)
        output.append(value)
        if len(output) >= limit:
            break
    return output
