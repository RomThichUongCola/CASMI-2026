"""Build paired baseline/external training sets for a key-disjoint experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HOLDOUT_SCHEMA = pa.schema(
    [
        ("accession", pa.string()),
        ("key14", pa.string()),
        ("smiles", pa.string()),
        ("formula", pa.string()),
        ("precursor_mz", pa.float32()),
        ("adduct", pa.string()),
        ("ion_mode", pa.int64()),
        ("instrument", pa.string()),
        ("n_peaks", pa.int64()),
        ("ms2_mzs", pa.list_(pa.float32())),
        ("ms2_it", pa.list_(pa.float32())),
        ("neutral_mass", pa.float32()),
    ]
)


def external_key_split(
    keys,
    *,
    seed: int,
    holdout_fraction: float,
) -> tuple[list[str], list[str]]:
    """Split unique keys by hash, independently of input ordering."""
    if not 0.0 < holdout_fraction < 1.0:
        raise ValueError("holdout_fraction must be between 0 and 1")
    ordered = sorted(
        {str(key) for key in keys},
        key=lambda key: hashlib.sha256(f"{seed}:{key}".encode()).hexdigest(),
    )
    if len(ordered) < 2:
        raise ValueError("at least two external keys are required")
    n_holdout = int(round(len(ordered) * holdout_fraction))
    n_holdout = min(max(n_holdout, 1), len(ordered) - 1)
    return ordered[n_holdout:], ordered[:n_holdout]


def _holdout_proxy(table: pa.Table, keys: set[str], max_rows: int) -> pa.Table:
    key_column = table["key"].combine_chunks().cast(pa.string())
    selected = table.filter(
        pc.is_in(key_column, value_set=pa.array(sorted(keys), type=pa.string()))
    )
    frame = selected.to_pandas().sort_values("key", kind="stable")
    frame = frame.drop_duplicates("key", keep="first")
    if max_rows > 0:
        frame = frame.head(max_rows)
    records = []
    for row in frame.itertuples(index=False):
        adduct = str(row.adduct)
        records.append(
            {
                "accession": str(row.key),
                "key14": str(row.key)[:14],
                "smiles": str(row.smiles),
                "formula": "",
                "precursor_mz": float(row.precursor_mz),
                "adduct": adduct,
                "ion_mode": 1 if adduct.endswith("+") else -1 if adduct.endswith("-") else 0,
                "instrument": str(row.instrument),
                "n_peaks": len(row.mz),
                "ms2_mzs": list(row.mz),
                "ms2_it": list(row.intensity),
                "neutral_mass": float(row.neutral_mass),
            }
        )
    return pa.Table.from_pylist(records, schema=HOLDOUT_SCHEMA)


def build_marginal_datasets(
    baseline_path: Path,
    external_path: Path,
    out_dir: Path,
    *,
    seed: int,
    holdout_fraction: float,
    max_eval_rows: int,
) -> dict:
    """Write baseline, baseline+external, external-train, and proxy files."""
    baseline = pq.read_table(baseline_path)
    external = pq.read_table(external_path)
    if baseline.schema != external.schema:
        raise ValueError("baseline and external parquet schemas differ")

    external_keys = set(external["key"].combine_chunks().cast(pa.string()).to_pylist())
    train_keys, holdout_keys = external_key_split(
        external_keys,
        seed=seed,
        holdout_fraction=holdout_fraction,
    )
    train_key_set = set(train_keys)
    holdout_key_set = set(holdout_keys)
    key_column = external["key"].combine_chunks().cast(pa.string())
    external_train = external.filter(
        pc.is_in(
            key_column,
            value_set=pa.array(sorted(train_key_set), type=pa.string()),
        )
    )
    if pc.any(
        pc.is_in(
            external_train["key"].combine_chunks().cast(pa.string()),
            value_set=pa.array(sorted(holdout_key_set), type=pa.string()),
        )
    ).as_py():
        raise AssertionError("external holdout leaked into training")

    holdout = _holdout_proxy(external, holdout_key_set, max_eval_rows)
    combined = pa.concat_tables([baseline, external_train])
    baseline_key_set = set(
        baseline["key"].combine_chunks().cast(pa.string()).to_pylist()
    )
    if baseline_key_set & holdout_key_set:
        raise AssertionError("external holdout overlaps baseline keys")

    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "baseline": out_dir / "baseline.parquet",
        "baseline_plus_external": out_dir / "baseline_plus_external.parquet",
        "external_train": out_dir / "external_train.parquet",
        "holdout_proxy": out_dir / "enveda_holdout_proxy.parquet",
    }
    pq.write_table(baseline, files["baseline"], compression="zstd")
    pq.write_table(
        combined,
        files["baseline_plus_external"],
        compression="zstd",
    )
    pq.write_table(external_train, files["external_train"], compression="zstd")
    pq.write_table(holdout, files["holdout_proxy"], compression="zstd")

    eval_keys = sorted(set(holdout["key14"].to_pylist()))
    manifest = {
        "seed": seed,
        "holdout_fraction": holdout_fraction,
        "baseline_rows": baseline.num_rows,
        "baseline_keys": len(baseline_key_set),
        "external_rows": external.num_rows,
        "external_keys": len(external_keys),
        "external_train_rows": external_train.num_rows,
        "external_train_keys": len(train_key_set),
        "holdout_rows": len(holdout_keys),
        "holdout_eval_rows": holdout.num_rows,
        "holdout_eval_keys": eval_keys,
        "holdout_keys": sorted(holdout_key_set),
        "combined_rows": combined.num_rows,
        "files": {name: str(path) for name, path in files.items()},
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--external", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261110)
    parser.add_argument("--holdout-fraction", type=float, default=0.2)
    parser.add_argument("--max-eval-rows", type=int, default=400)
    args = parser.parse_args()
    report = build_marginal_datasets(
        args.baseline,
        args.external,
        args.out,
        seed=args.seed,
        holdout_fraction=args.holdout_fraction,
        max_eval_rows=args.max_eval_rows,
    )
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "holdout_keys"},
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
