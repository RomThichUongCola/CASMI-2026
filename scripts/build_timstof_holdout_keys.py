"""Build a reproducible timsTOF key split for leakage-safe adapter training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

try:
    from .train_gen_bf16 import split_keys
except ImportError:
    from train_gen_bf16 import split_keys


def build_holdout(
    frame: pd.DataFrame,
    *,
    instrument: str = "timsTOF",
    seed: int = 2,
    val_fraction: float = 0.05,
    max_queries: int = 192,
) -> dict:
    """Return query keys in the exact order used by the analog evaluator."""
    required = {"key", "neutral_mass", "instrument"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    if max_queries < 0:
        raise ValueError("max_queries must be non-negative")

    subset = frame.loc[
        frame["instrument"]
        .astype(str)
        .str.contains(str(instrument), case=False, na=False)
    ].reset_index(drop=True)
    if not len(subset):
        raise ValueError("no spectra for the requested instrument")
    ordered_keys = pd.unique(subset["key"].astype(str)).tolist()
    gallery_keys, query_keys = split_keys(
        ordered_keys,
        seed=seed,
        val_fraction=val_fraction,
    )
    query_set = set(query_keys)

    masses = subset.assign(
        neutral_mass=pd.to_numeric(subset["neutral_mass"], errors="coerce")
    )
    valid_masses = (
        masses.loc[masses["neutral_mass"].gt(0)]
        .groupby(masses["key"].astype(str), sort=False)["neutral_mass"]
        .median()
    )
    valid_query_keys = [
        key
        for key in ordered_keys
        if key in query_set and key in valid_masses.index
    ]
    if max_queries:
        valid_query_keys = valid_query_keys[:max_queries]
    if not valid_query_keys:
        raise ValueError("no query keys with finite positive neutral mass")

    return {
        "instrument": str(instrument),
        "seed": int(seed),
        "val_fraction": float(val_fraction),
        "max_queries": int(max_queries),
        "n_instrument_keys": len(ordered_keys),
        "n_gallery_keys": len(gallery_keys),
        "n_query_keys_before_mass_filter": len(query_keys),
        "query_keys": valid_query_keys,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--instrument", default="timsTOF")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--max-queries", type=int, default=192)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = pd.read_parquet(
        args.train,
        columns=["key", "neutral_mass", "instrument"],
    )
    result = build_holdout(
        frame,
        instrument=args.instrument,
        seed=args.seed,
        val_fraction=args.val_fraction,
        max_queries=args.max_queries,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=1) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "query_keys"},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
