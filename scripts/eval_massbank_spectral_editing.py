"""Retrieve MassBank parents by raw-spectrum cosine and edit their structures.

This is the domain-matched Class-3 counterpart to the timsTOF evaluator: the
gallery contains MassBank spectra outside the query keys, and parent retrieval
uses the query spectrum directly instead of a separate embedding model.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from src.casmi.analog import bin_spectrum
    from src.casmi.chem import monoisotopic_mass
    from src.casmi.fragment_edit import FragmentVocabulary
except ImportError:
    from casmi.analog import bin_spectrum
    from casmi.chem import monoisotopic_mass
    from casmi.fragment_edit import FragmentVocabulary

try:
    from .eval_timstof_analog_editing import (
        _evaluate_query_with_parents,
        _formula,
        _key14,
        summarize_analog_editing,
    )
except ImportError:
    from eval_timstof_analog_editing import (
        _evaluate_query_with_parents,
        _formula,
        _key14,
        summarize_analog_editing,
    )


@dataclass
class SpectralGallery:
    table: pd.DataFrame
    keys: np.ndarray
    unique_keys: np.ndarray
    group_ids: np.ndarray
    matrix: sp.csr_matrix

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> "SpectralGallery":
        required = {
            "key14",
            "smiles",
            "formula",
            "neutral_mass",
            "ms2_mzs",
            "ms2_it",
        }
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"missing gallery columns: {sorted(missing)}")
        table = frame.reset_index(drop=True).copy()
        indptr = [0]
        indices = []
        values = []
        for mz, intensity in zip(table.ms2_mzs, table.ms2_it):
            index, value = bin_spectrum(mz, intensity)
            indices.append(index)
            values.append(value)
            indptr.append(indptr[-1] + len(index))
        matrix = sp.csr_matrix(
            (
                np.concatenate(values) if values else np.empty(0, np.float32),
                np.concatenate(indices) if indices else np.empty(0, np.int32),
                np.asarray(indptr, dtype=np.int64),
            ),
            shape=(len(table), 20001),
            dtype=np.float32,
        )
        unique_keys, group_ids = np.unique(
            table.key14.astype(str).to_numpy(),
            return_inverse=True,
        )
        return cls(
            table=table,
            keys=table.key14.astype(str).to_numpy(),
            unique_keys=unique_keys,
            group_ids=group_ids,
            matrix=matrix,
        )

    def select(self, query: pd.Series, parents: int) -> pd.DataFrame:
        if parents < 1:
            raise ValueError("parents must be positive")
        query_keys = {str(query["key14"])}
        if query.get("source_key14") is not None:
            query_keys.add(str(query["source_key14"]))
        target_identity = _key14(str(query["smiles"]))
        query_index, query_value = bin_spectrum(
            query["ms2_mzs"],
            query["ms2_it"],
        )
        query_vector = sp.csr_matrix(
            (
                query_value.astype(np.float32),
                query_index.astype(np.int32),
                np.asarray([0, len(query_index)], dtype=np.int64),
            ),
            shape=(1, 20001),
        )
        scores = np.asarray((self.matrix @ query_vector.T).toarray()).ravel()
        grouped = np.full(len(self.unique_keys), -1.0, dtype=np.float32)
        for row, group in enumerate(self.group_ids):
            grouped[group] = max(grouped[group], scores[row])
        eligible = ~np.isin(self.unique_keys, list(query_keys))
        order = np.flatnonzero(eligible)
        order = order[np.argsort(-grouped[order], kind="stable")]
        records = []
        for group in order:
            rows = np.flatnonzero(self.group_ids == group)
            row = self.table.iloc[int(rows[0])]
            if (
                target_identity is not None
                and _key14(str(row.smiles)) == target_identity
            ):
                continue
            records.append(
                {
                    "key14": str(self.unique_keys[group]),
                    "smiles": str(row.smiles),
                    "formula": str(row.formula),
                    "neutral_mass": float(row.neutral_mass),
                    "spectral_score": float(grouped[group]),
                }
            )
            if len(records) >= parents:
                break
        return pd.DataFrame(records)


def select_spectral_parents(
    gallery: pd.DataFrame,
    query: pd.Series,
    *,
    parents: int = 16,
) -> pd.DataFrame:
    """Convenience wrapper that builds a gallery index for one query."""
    return SpectralGallery.from_frame(gallery).select(query, parents)


def prepare_gallery(frame: pd.DataFrame, query: pd.DataFrame) -> pd.DataFrame:
    """Collapse duplicate keys and remove every query key from the gallery."""
    gallery = frame.copy()
    if "neutral_mass" not in gallery.columns:
        gallery["neutral_mass"] = gallery.formula.map(monoisotopic_mass)
    gallery = gallery.dropna(subset=["smiles", "formula", "neutral_mass"])
    query_keys = set(query.key14.astype(str))
    if "source_key14" in query.columns:
        query_keys.update(query.source_key14.dropna().astype(str))
    gallery = gallery[~gallery.key14.astype(str).isin(query_keys)]
    if "n_peaks" in gallery.columns:
        gallery = gallery.sort_values("n_peaks", ascending=False)
    return gallery.drop_duplicates("key14", keep="first").reset_index(drop=True)


def evaluate(
    gallery_frame: pd.DataFrame,
    query_frame: pd.DataFrame,
    *,
    parents: int = 16,
    max_per_parent: int = 60,
    fragment_vocabulary: FragmentVocabulary | None = None,
    fragment_max_per_parent: int = 100,
    ppm: float = 10.0,
    max_queries: int = 0,
) -> dict:
    gallery = prepare_gallery(gallery_frame, query_frame)
    index = SpectralGallery.from_frame(gallery)
    queries = query_frame.drop_duplicates("key14").reset_index(drop=True)
    if max_queries:
        queries = queries.head(max_queries)
    rows = []
    for query in queries.itertuples(index=False):
        if not _formula(str(query.smiles)):
            continue
        query_series = pd.Series(
            {
                "key14": str(query.key14),
                "smiles": str(query.smiles),
                "neutral_mass": float(query.neutral_mass),
                "formula": str(query.formula),
                "ms2_mzs": query.ms2_mzs,
                "ms2_it": query.ms2_it,
            }
        )
        parents_frame = index.select(query_series, parents)
        parent_table = parents_frame.rename(columns={"key14": "key"})
        result = _evaluate_query_with_parents(
            query_series.rename({"key14": "key"}),
            parent_table,
            parent_indices=np.arange(len(parent_table), dtype=np.int64),
            parent_scores=parents_frame.spectral_score.to_numpy(dtype=np.float64),
            max_steps=2,
            max_per_parent=max_per_parent,
            ppm=ppm,
            target_formula=None,
            fragment_vocabulary=fragment_vocabulary,
            fragment_max_per_parent=fragment_max_per_parent,
        )
        result["source"] = str(getattr(query, "source", ""))
        result["spectral_parent_scores"] = parents_frame.spectral_score.tolist()
        rows.append(result)
    summary = summarize_analog_editing(rows)
    return {
        "evaluation_mode": "massbank_external_query",
        "n_gallery": len(gallery),
        "n_queries": len(rows),
        "config": {
            "parents": parents,
            "max_per_parent": max_per_parent,
            "fragment_max_per_parent": fragment_max_per_parent,
            "ppm": ppm,
        },
        "fragment_vocabulary_metadata": (
            dict(fragment_vocabulary.metadata)
            if fragment_vocabulary is not None
            else None
        ),
        "summary": summary,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gallery",
        type=Path,
        default=Path("artifacts/datasets/mb_all_ds/massbank_all.parquet"),
    )
    parser.add_argument(
        "--query",
        type=Path,
        default=Path("artifacts/class3_proxy.parquet"),
    )
    parser.add_argument("--parents", type=int, default=16)
    parser.add_argument("--max-per-parent", type=int, default=60)
    parser.add_argument("--fragment-vocabulary", type=Path)
    parser.add_argument("--fragment-max-per-parent", type=int, default=100)
    parser.add_argument("--ppm", type=float, default=10.0)
    parser.add_argument("--max-queries", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    gallery_frame = pd.read_parquet(args.gallery)
    query_frame = pd.read_parquet(args.query)
    vocabulary = (
        FragmentVocabulary.from_dict(
            json.loads(args.fragment_vocabulary.read_text(encoding="utf-8"))
        )
        if args.fragment_vocabulary
        else None
    )
    result = evaluate(
        gallery_frame,
        query_frame,
        parents=args.parents,
        max_per_parent=args.max_per_parent,
        fragment_vocabulary=vocabulary,
        fragment_max_per_parent=args.fragment_max_per_parent,
        ppm=args.ppm,
        max_queries=args.max_queries,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
