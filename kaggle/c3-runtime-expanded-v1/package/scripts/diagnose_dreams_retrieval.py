"""Measure whether DreaMS embeddings retrieve chemically useful training rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def _normalize_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.clip(norms, 1e-12, None)


def top_k_cosine(
    queries: np.ndarray,
    corpus: np.ndarray,
    k: int,
    chunk_size: int = 16384,
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted cosine scores and corpus indices for each query row."""
    queries = np.asarray(queries)
    if queries.ndim != 2:
        raise ValueError("queries must be 2-D")
    if corpus.ndim != 2:
        raise ValueError("corpus must be 2-D")
    if queries.shape[1] != corpus.shape[1]:
        raise ValueError("query and corpus dimensions differ")
    if k <= 0 or k > len(corpus):
        raise ValueError(f"k must be between 1 and {len(corpus)}")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    queries = _normalize_rows(queries)
    scores = np.empty((len(queries), len(corpus)), dtype=np.float32)
    for start in range(0, len(corpus), chunk_size):
        stop = min(start + chunk_size, len(corpus))
        block = _normalize_rows(np.asarray(corpus[start:stop]))
        scores[:, start:stop] = queries @ block.T

    top_indices = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    top_scores = np.take_along_axis(scores, top_indices, axis=1)
    order = np.argsort(-top_scores, axis=1, kind="stable")
    top_indices = np.take_along_axis(top_indices, order, axis=1)
    top_scores = np.take_along_axis(top_scores, order, axis=1)
    return top_scores, top_indices


def _fingerprint(smiles: str):
    from rdkit import Chem
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(
        mol
    )


def _tanimoto(left, right) -> float:
    from rdkit import DataStructs

    if left is None or right is None:
        return 0.0
    return float(DataStructs.TanimotoSimilarity(left, right))


def evaluate_retrieval(
    train_path: Path,
    embeddings_path: Path,
    proxy_path: Path,
    proxy_embeddings_path: Path,
    k: int,
    chunk_size: int,
    limit: int = 0,
) -> dict:
    available = set(pq.ParquetFile(train_path).schema_arrow.names)
    columns = [name for name in ("key", "smiles", "neutral_mass") if name in available]
    train = pd.read_parquet(train_path, columns=columns)
    proxy = pd.read_parquet(proxy_path)
    if limit:
        proxy = proxy.iloc[:limit]
    train_embeddings = np.load(embeddings_path, mmap_mode="r")
    proxy_embeddings = np.load(proxy_embeddings_path)
    if len(train_embeddings) != len(train):
        raise ValueError(
            f"embedding rows {len(train_embeddings)} != train rows {len(train)}"
        )
    if len(proxy_embeddings) < len(proxy):
        raise ValueError(
            f"proxy embeddings {len(proxy_embeddings)} < proxy rows {len(proxy)}"
        )

    scores, indices = top_k_cosine(
        proxy_embeddings[: len(proxy)],
        train_embeddings,
        k=k,
        chunk_size=chunk_size,
    )
    rows = []
    for query_index, query in enumerate(proxy.itertuples(index=False)):
        target_key = str(query.key14)
        target_mass = float(query.neutral_mass)
        target_fp = _fingerprint(str(query.smiles))
        seen_keys = set()
        distinct_rank = 0
        rank = None
        mass_errors = []
        similarities = []
        neighbors = []
        for score, train_index in zip(
            scores[query_index].tolist(), indices[query_index].tolist()
        ):
            neighbor = train.iloc[train_index]
            key = str(neighbor.key)
            mass = float(neighbor.neutral_mass)
            similarity = _tanimoto(target_fp, _fingerprint(str(neighbor.smiles)))
            mass_error = abs(mass - target_mass)
            mass_errors.append(mass_error)
            similarities.append(similarity)
            if key not in seen_keys:
                seen_keys.add(key)
                distinct_rank += 1
                if key == target_key and rank is None:
                    rank = distinct_rank
            if len(neighbors) < 5:
                neighbors.append(
                    {
                        "key": key,
                        "score": round(score, 5),
                        "mass_error_da": round(mass_error, 5),
                        "tanimoto": round(similarity, 4),
                    }
                )
        rows.append(
            {
                "molecule_id": str(query.accession),
                "rank": rank,
                "min_mass_error_da": min(mass_errors),
                "mass_within_0_1da": sum(error <= 0.1 for error in mass_errors),
                "mass_within_1da": sum(error <= 1.0 for error in mass_errors),
                "max_tanimoto": max(similarities),
                "neighbors": neighbors,
            }
        )
        if (query_index + 1) % 5 == 0:
            print(f"[retrieval] {query_index + 1}/{len(proxy)}", flush=True)

    return {
        "n": len(rows),
        "exact_top1": sum(row["rank"] == 1 for row in rows),
        "exact_top25": sum(row["rank"] is not None for row in rows),
        "nearest_mass_within_0_1da": sum(
            row["min_mass_error_da"] <= 0.1 for row in rows
        ),
        "nearest_mass_within_1da": sum(
            row["min_mass_error_da"] <= 1.0 for row in rows
        ),
        "median_min_mass_error_da": float(
            np.median([row["min_mass_error_da"] for row in rows])
        ),
        "median_max_tanimoto": float(
            np.median([row["max_tanimoto"] for row in rows])
        ),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--train-embeddings", required=True, type=Path)
    parser.add_argument("--proxy", required=True, type=Path)
    parser.add_argument("--proxy-embeddings", required=True, type=Path)
    parser.add_argument("--k", type=int, default=25)
    parser.add_argument("--chunk-size", type=int, default=16384)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = evaluate_retrieval(
        args.train,
        args.train_embeddings,
        args.proxy,
        args.proxy_embeddings,
        k=args.k,
        chunk_size=args.chunk_size,
        limit=args.limit,
    )
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=1))
    if args.out:
        args.out.write_text(
            json.dumps(result, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
