"""Build a deterministic key-disjoint MassBank split for Class-3 evaluation."""

from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
import pyarrow.parquet as pq

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from src.casmi.chem import neutral_mass
    from scripts.eval_timstof_analog_editing import _key14
except ImportError:
    from casmi.chem import neutral_mass
    from eval_timstof_analog_editing import _key14


def _stable_key(seed: int, key: str) -> bytes:
    return hashlib.blake2b(
        f"{int(seed)}:{key}".encode("utf-8"),
        digest_size=8,
    ).digest()


def select_deterministic_queries(
    frame: pd.DataFrame,
    *,
    excluded_keys: set[str],
    count: int,
    seed: int,
) -> pd.DataFrame:
    """Pick one representative spectrum for each sampled source key."""
    required = {"key14", "accession", "n_peaks"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if count < 1:
        raise ValueError("count must be positive")

    excluded = {str(value) for value in excluded_keys}
    candidates = frame.loc[
        frame["key14"].notna()
        & ~frame["key14"].astype(str).isin(excluded)
    ].copy()
    candidates["key14"] = candidates["key14"].astype(str)
    representatives = (
        candidates.sort_values(
            ["key14", "n_peaks", "accession"],
            ascending=[True, False, True],
            kind="stable",
        )
        .drop_duplicates("key14", keep="first")
        .reset_index(drop=True)
    )
    eligible = representatives["key14"].tolist()
    if count > len(eligible):
        raise ValueError(
            f"requested {count} queries but only {len(eligible)} eligible keys"
        )
    eligible.sort(key=lambda key: (_stable_key(seed, key), key))
    chosen = set(eligible[:count])
    result = representatives.loc[
        representatives["key14"].isin(chosen)
    ].copy()
    result["_sample_order"] = result["key14"].map(
        {key: index for index, key in enumerate(eligible)}
    )
    return (
        result.sort_values("_sample_order", kind="stable")
        .drop(columns="_sample_order")
        .reset_index(drop=True)
    )


def build_coverage(
    *,
    gallery_keys: set[str],
    query_keys: set[str],
) -> dict[str, list[str]]:
    queries = {str(key) for key in query_keys}
    gallery = {str(key) for key in gallery_keys} - queries
    return {
        "gallery_keys": sorted(gallery),
        "query_keys": sorted(queries),
    }


@lru_cache(maxsize=200_000)
def _canonical_identity(smiles: str) -> tuple[str | None, str | None]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(str(smiles))
    formula = CalcMolFormula(molecule) if molecule is not None else None
    return _key14(str(smiles)), formula


def canonicalize_selected_queries(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach metric identities to a small selected query table."""
    required = {
        "key14",
        "smiles",
        "formula",
        "precursor_mz",
        "adduct",
        "n_peaks",
        "ms2_mzs",
        "ms2_it",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    table = frame.copy()
    table["source_key14"] = table["key14"].astype(str)
    identities = table["smiles"].astype(str).map(_canonical_identity)
    table["key14"] = identities.map(lambda value: value[0])
    table["formula"] = identities.map(lambda value: value[1])
    table["neutral_mass"] = [
        neutral_mass(float(mz), str(adduct))
        if pd.notna(mz)
        else None
        for mz, adduct in zip(table["precursor_mz"], table["adduct"])
    ]
    table = table.dropna(
        subset=["key14", "smiles", "formula", "neutral_mass"]
    )
    table = table.loc[table["key14"].astype(str).str.len().eq(14)]
    return table.drop_duplicates("key14", keep="first").reset_index(drop=True)


def _read_keys(path: Path, columns: list[str]) -> set[str]:
    available = pq.ParquetFile(path).schema_arrow.names
    selected = [column for column in columns if column in available]
    if not selected:
        raise ValueError(f"{path} has none of the requested columns {columns}")
    frame = pd.read_parquet(path, columns=selected)
    keys: set[str] = set()
    for column in selected:
        keys.update(frame[column].dropna().astype(str))
    return keys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--massbank",
        type=Path,
        default=Path("artifacts/datasets/mb_all_ds/massbank_all.parquet"),
    )
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261110)
    parser.add_argument(
        "--out-query",
        type=Path,
        default=Path("artifacts/massbank_class3_holdout.parquet"),
    )
    parser.add_argument(
        "--out-gallery",
        type=Path,
        default=Path("artifacts/massbank_class3_holdout_gallery.parquet"),
    )
    parser.add_argument(
        "--out-coverage",
        type=Path,
        default=Path("artifacts/massbank_class3_holdout_exclusion.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    massbank = pd.read_parquet(args.massbank)
    massbank["neutral_mass"] = [
        neutral_mass(float(mz), str(adduct))
        if pd.notna(mz)
        else None
        for mz, adduct in zip(
            massbank["precursor_mz"],
            massbank["adduct"],
        )
    ]
    massbank = massbank.dropna(
        subset=["key14", "smiles", "formula", "neutral_mass"]
    )
    gallery_pool = (
        massbank.sort_values(
            ["key14", "n_peaks", "accession"],
            ascending=[True, False, True],
            kind="stable",
        )
        .drop_duplicates("key14", keep="first")
        .reset_index(drop=True)
    )

    exclusions: set[str] = set()
    key_sources = [
        (Path("artifacts/class3_proxy.parquet"), ["key14"]),
        (Path("artifacts/external_training_exclude_keys.parquet"), ["key14"]),
        (Path("data/raw/train.parquet"), ["inchikey14"]),
        (
            Path("artifacts/datasets/coconut/coconut_casmi26_keys.parquet"),
            ["official_key14"],
        ),
        (
            Path("artifacts/datasets/np_panel/pubchem_candidates.parquet"),
            ["connectivity", "scorer_key"],
        ),
    ]
    for path, columns in key_sources:
        exclusions.update(_read_keys(path, columns))

    eligible_source_keys = set(gallery_pool["key14"].astype(str)) - exclusions
    if len(eligible_source_keys) < args.count:
        raise ValueError(
            f"requested {args.count} queries but only "
            f"{len(eligible_source_keys)} eligible MassBank keys"
        )
    probe = select_deterministic_queries(
        gallery_pool,
        excluded_keys=exclusions,
        count=min(len(eligible_source_keys), max(args.count * 4, args.count)),
        seed=args.seed,
    )
    queries = canonicalize_selected_queries(probe)
    queries = queries.loc[
        ~queries["key14"].astype(str).isin(exclusions)
    ].head(args.count)
    if len(queries) < args.count:
        raise ValueError(
            f"only {len(queries)} canonical queries survived exclusion"
        )
    queries = queries.reset_index(drop=True)

    source_keys = set(queries["source_key14"].astype(str))
    metric_keys = set(queries["key14"].astype(str))
    query_keys = source_keys | metric_keys
    gallery = gallery_pool.loc[
        ~gallery_pool["key14"].astype(str).isin(query_keys)
    ].copy()
    gallery_keys = set(gallery["key14"].astype(str))
    if gallery_keys & query_keys:
        raise AssertionError("split queries leaked into the gallery")
    coverage = build_coverage(
        gallery_keys=gallery_keys,
        query_keys=query_keys,
    )

    for path in (
        args.out_query,
        args.out_gallery,
        args.out_coverage,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
    queries.to_parquet(args.out_query, index=False)
    gallery.to_parquet(args.out_gallery, index=False)
    args.out_coverage.write_text(
        json.dumps(coverage, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        {
            "queries": len(queries),
            "gallery_rows": len(gallery),
            "gallery_keys": len(gallery_keys),
            "excluded_keys": len(exclusions),
            "seed": args.seed,
        }
    )


if __name__ == "__main__":
    main()
