"""Mine a gallery-only substituent vocabulary from matched molecular pairs."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys

import pandas as pd

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from src.casmi.fragment_edit import (
        build_fragment_vocabulary,
        count_fragment_substituents,
        merge_fragment_counts,
    )
except ImportError:
    from casmi.fragment_edit import (
        build_fragment_vocabulary,
        count_fragment_substituents,
        merge_fragment_counts,
    )


def _coverage_query_keys(coverage: dict) -> set[str]:
    keys = {str(key) for key in coverage.get("query_keys", [])}
    keys.update(
        str(row["key"])
        for row in coverage.get("rows", [])
        if isinstance(row, dict) and row.get("key") is not None
    )
    return keys


def merge_coverages(coverages: list[dict]) -> dict:
    """Merge split audits while excluding every split's query keys."""
    if not coverages:
        raise ValueError("at least one coverage audit is required")
    gallery_keys: set[str] = set()
    query_keys: set[str] = set()
    for coverage in coverages:
        current_gallery = {
            str(key) for key in coverage.get("gallery_keys", [])
        }
        current_query = _coverage_query_keys(coverage)
        overlap = current_gallery & current_query
        if overlap:
            raise AssertionError(
                f"gallery and query keys overlap: {sorted(overlap)[:5]}"
            )
        gallery_keys.update(current_gallery)
        query_keys.update(current_query)
    gallery_keys -= query_keys
    return {
        "gallery_keys": sorted(gallery_keys),
        "query_keys": sorted(query_keys),
        "coverage_count": len(coverages),
    }


def select_gallery_smiles(
    frame: pd.DataFrame,
    coverage: dict,
    gallery_limit: int = 0,
    key_column: str = "key14",
) -> list[str]:
    """Select gallery-only SMILES and enforce query-key exclusion."""
    missing = {key_column, "smiles"} - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    gallery_keys = {str(key) for key in coverage.get("gallery_keys", [])}
    query_keys = _coverage_query_keys(coverage)
    if gallery_keys & query_keys:
        raise AssertionError("gallery and query keys overlap")
    keys = frame[key_column].astype(str)
    selected = frame.loc[keys.isin(gallery_keys)]
    selected = selected.loc[selected["smiles"].notna()]
    selected = selected.assign(_key=selected[key_column].astype(str))
    selected = selected.drop_duplicates("_key", keep="first")
    if gallery_limit:
        selected = selected.head(gallery_limit)
    if set(selected["_key"]) & query_keys:
        raise AssertionError("query keys leaked into selected gallery")
    return selected["smiles"].astype(str).tolist()


def _chunks(values: list[str], chunk_size: int):
    for start in range(0, len(values), chunk_size):
        yield values[start : start + chunk_size]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument(
        "--coverage",
        action="append",
        required=True,
        type=Path,
        help="split audit; repeat to union gallery and query exclusions",
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--min-support", type=int, default=5)
    parser.add_argument("--top-k-per-context", type=int, default=40)
    parser.add_argument("--min-core-heavy-atoms", type=int, default=5)
    parser.add_argument("--max-substituent-heavy-atoms", type=int, default=8)
    parser.add_argument("--gallery-limit", type=int, default=0)
    parser.add_argument("--key-column", default="key14")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers < 1 or args.chunk_size < 1:
        raise ValueError("workers and chunk-size must be positive")
    frame = pd.read_parquet(
        args.train,
        columns=[args.key_column, "smiles"],
    )
    coverage_records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in args.coverage
    ]
    coverage = merge_coverages(coverage_records)
    smiles = select_gallery_smiles(
        frame,
        coverage,
        gallery_limit=args.gallery_limit,
        key_column=args.key_column,
    )
    if not smiles:
        raise ValueError("no gallery SMILES selected")

    worker = partial(
        count_fragment_substituents,
        min_core_heavy_atoms=args.min_core_heavy_atoms,
        max_substituent_heavy_atoms=args.max_substituent_heavy_atoms,
    )
    chunks = list(_chunks(smiles, args.chunk_size))
    if args.workers == 1:
        partial_counts = [worker(chunk) for chunk in chunks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            partial_counts = list(executor.map(worker, chunks))

    metadata = {
        "train_path": str(args.train),
        "coverage_paths": [str(path) for path in args.coverage],
        "coverage_count": int(coverage["coverage_count"]),
        "gallery_available": len(coverage.get("gallery_keys", [])),
        "query_excluded": len(_coverage_query_keys(coverage)),
        "gallery_mined": len(smiles),
        "gallery_limit": args.gallery_limit,
        "min_support": args.min_support,
        "top_k_per_context": args.top_k_per_context,
        "min_core_heavy_atoms": args.min_core_heavy_atoms,
        "max_substituent_heavy_atoms": args.max_substituent_heavy_atoms,
        "workers": args.workers,
        "chunk_size": args.chunk_size,
        "key_column": args.key_column,
    }
    vocabulary = build_fragment_vocabulary(
        merge_fragment_counts(partial_counts),
        min_support=args.min_support,
        top_k_per_context=args.top_k_per_context,
        metadata=metadata,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(vocabulary.to_dict(), indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "gallery_mined": len(smiles),
                "contexts": len(vocabulary.contexts),
                "substituents": sum(
                    len(entries) for entries in vocabulary.contexts.values()
                ),
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
