"""Measure structure-library coverage after filtering by ranked formulas.

Input is the ``per_query.csv`` emitted by ``eval_msbuddy_formula.py``. The
script keeps only library rows whose exact mass can belong to one of each
query's top-k formula candidates, computes their molecular formulas, and
reports both candidate volume and exact-truth coverage.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import glob
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


RDLogger.DisableLog("rdApp.*")
_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def canonical_formula(value: str) -> str:
    """Normalize a neutral formula string for exact dictionary matching."""
    return str(value).replace(" ", "").replace("·", ".").strip("+-")


@lru_cache(maxsize=200_000)
def formula_exact_mass(formula: str) -> float:
    """Return monoisotopic neutral mass for a simple elemental formula."""
    text = canonical_formula(formula)
    if not text:
        raise ValueError("formula cannot be empty")
    table = Chem.GetPeriodicTable()
    total = 0.0
    for component in text.split("."):
        position = 0
        for match in _TOKEN.finditer(component):
            if match.start() != position:
                raise ValueError(f"invalid formula syntax: {formula!r}")
            symbol, count_text = match.groups()
            try:
                count = int(count_text) if count_text else 1
            except ValueError as exc:
                raise ValueError(f"invalid atom count in formula: {formula!r}") from exc
            if count <= 0:
                raise ValueError(f"non-positive atom count in formula: {formula!r}")
            total += float(table.GetMostCommonIsotopeMass(symbol)) * count
            position = match.end()
        if position != len(component):
            raise ValueError(f"invalid formula syntax: {formula!r}")
    if total <= 0:
        raise ValueError(f"formula has no mass: {formula!r}")
    return total


def _merge_intervals(formulas: set[str], ppm: float) -> list[tuple[float, float]]:
    intervals = []
    for formula in formulas:
        center = formula_exact_mass(formula)
        width = center * float(ppm) * 1e-6
        intervals.append((center - width, center + width))
    intervals.sort()
    merged: list[tuple[float, float]] = []
    for low, high in intervals:
        if not merged or low > merged[-1][1]:
            merged.append((low, high))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
    return merged


def _detect_column(
    columns: list[str],
    explicit: str | None,
    candidates: tuple[str, ...],
    label: str,
) -> str | None:
    if explicit:
        if explicit not in columns:
            raise ValueError(f"missing {label} column {explicit!r}; have {columns}")
        return explicit
    for candidate in candidates:
        if candidate in columns:
            return candidate
    return None


def _resolve_paths(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = sorted(glob.glob(str(Path(pattern).expanduser())))
        if not matches and Path(pattern).is_file():
            matches = [str(Path(pattern))]
        paths.extend(Path(match) for match in matches if Path(match).is_file())
    unique = list(dict.fromkeys(path.resolve() for path in paths))
    if not unique:
        raise FileNotFoundError(f"no parquet shards matched: {patterns}")
    return unique


def load_formula_queries(path: Path, top_k: int) -> list[dict]:
    frame = pd.read_csv(path)
    required = {"query_id", "source_key", "truth_formula", "truth_rank", "formula_candidates"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    queries = []
    for row in frame.itertuples(index=False):
        formulas = [
            canonical_formula(value)
            for value in str(row.formula_candidates or "").split(";")
            if value
        ]
        formulas = list(dict.fromkeys(formulas))[:top_k]
        truth_rank = None if pd.isna(row.truth_rank) else int(row.truth_rank)
        queries.append(
            {
                "query_id": str(row.query_id),
                "source_key": str(row.source_key),
                "truth_formula": canonical_formula(row.truth_formula),
                "formula_candidates": formulas,
                "truth_rank": truth_rank,
                "truth_formula_found": int(
                    truth_rank is not None and truth_rank <= top_k
                ),
            }
        )
    if not queries:
        raise ValueError(f"{path} contains no query rows")
    return queries


def scan_library(
    candidate_formulas: set[str],
    truth_keys: set[str],
    shards: list[Path],
    *,
    ppm: float,
    smiles_column: str | None = None,
    key_column: str | None = None,
    mass_column: str | None = None,
    formula_column: str | None = None,
) -> tuple[Counter[str], dict[str, set[str]], dict]:
    if not candidate_formulas:
        raise ValueError("no formula candidates available")
    intervals = _merge_intervals(candidate_formulas, ppm)
    formula_counts: Counter[str] = Counter()
    truth_keys_by_formula: dict[str, set[str]] = defaultdict(set)
    scanned_rows = 0
    selected_rows = 0

    for shard in shards:
        header = pq.ParquetFile(shard).schema.names
        smiles_name = _detect_column(
            header, smiles_column, ("smiles", "canonical_smiles"), "SMILES"
        )
        key_name = _detect_column(
            header, key_column, ("inchikey14", "ik14", "key", "key14"), "key"
        )
        mass_name = _detect_column(
            header, mass_column, ("exact_mass", "mass", "neutral_mass"), "mass"
        )
        formula_name = _detect_column(
            header, formula_column, ("formula", "molecular_formula"), "formula"
        )
        if smiles_name is None or key_name is None:
            raise ValueError(f"{shard} lacks SMILES or identity columns: {header}")
        if mass_name is None and formula_name is None:
            raise ValueError(f"{shard} lacks both mass and formula columns: {header}")

        columns = list(
            dict.fromkeys(
                value
                for value in (smiles_name, key_name, mass_name, formula_name)
                if value is not None
            )
        )
        frame = pd.read_parquet(shard, columns=columns)
        scanned_rows += len(frame)
        if mass_name is not None:
            masses = pd.to_numeric(frame[mass_name], errors="coerce").to_numpy(
                dtype=np.float64
            )
            order = np.argsort(masses, kind="stable")
            sorted_masses = masses[order]
            selected = []
            for low, high in intervals:
                start = int(np.searchsorted(sorted_masses, low, side="left"))
                stop = int(np.searchsorted(sorted_masses, high, side="right"))
                if stop > start:
                    selected.append(order[start:stop])
            if not selected:
                continue
            frame = frame.iloc[np.concatenate(selected)]

        if formula_name is not None:
            formulas = frame[formula_name].astype(str).map(canonical_formula)
        else:
            formulas = frame[smiles_name].astype(str).map(smiles_formula)
        keep = formulas.isin(candidate_formulas)
        if not keep.any():
            continue
        frame = frame.loc[keep]
        formulas = formulas.loc[keep]
        selected_rows += len(frame)
        for formula, key in zip(
            formulas,
            frame[key_name].astype(str),
            strict=True,
        ):
            formula_counts[formula] += 1
            if key in truth_keys:
                truth_keys_by_formula[formula].add(key)

    scan = {
        "shards": len(shards),
        "scanned_rows": scanned_rows,
        "selected_rows": selected_rows,
        "formula_groups": len(formula_counts),
    }
    return formula_counts, truth_keys_by_formula, scan


def summarize_library_scan(
    queries: list[dict],
    formula_counts: Counter[str],
    truth_keys_by_formula: dict[str, set[str]],
    *,
    top_k: int,
    ppm: float,
    scan: dict,
) -> tuple[dict, pd.DataFrame]:
    rows = []
    for query in queries:
        formulas = query["formula_candidates"][:top_k]
        candidate_count = int(sum(formula_counts[formula] for formula in formulas))
        found_keys = set()
        for formula in formulas:
            found_keys.update(truth_keys_by_formula.get(formula, ()))
        rows.append(
            {
                "query_id": query["query_id"],
                "source_key": query["source_key"],
                "truth_formula": query["truth_formula"],
                "formula_candidates": len(formulas),
                "formula_groups_present": sum(
                    formula_counts[formula] > 0 for formula in formulas
                ),
                "candidate_structures": candidate_count,
                "truth_formula_found": int(
                    query["truth_rank"] is not None
                    and query["truth_rank"] <= top_k
                ),
                "truth_structure_found": int(query["source_key"] in found_keys),
            }
        )
    per_query = pd.DataFrame(rows)
    candidate_counts = per_query["candidate_structures"].to_numpy(dtype=np.float64)
    summary = {
        "top_k": top_k,
        "ppm": ppm,
        "queries": len(per_query),
        **scan,
        "candidate_structure_coverage": float((candidate_counts > 0).mean()),
        "truth_formula_coverage": float(per_query["truth_formula_found"].mean()),
        "truth_structure_coverage": float(per_query["truth_structure_found"].mean()),
        "median_candidate_structures": float(np.median(candidate_counts)),
        "p90_candidate_structures": float(np.quantile(candidate_counts, 0.90)),
        "max_candidate_structures": int(candidate_counts.max()),
        "queries_with_more_than_25_candidates": int((candidate_counts > 25).sum()),
        "median_formula_groups_present": float(
            per_query["formula_groups_present"].median()
        ),
    }
    return summary, per_query


def evaluate_library(
    queries: list[dict],
    shards: list[Path],
    *,
    top_k: int,
    ppm: float,
    smiles_column: str | None = None,
    key_column: str | None = None,
    mass_column: str | None = None,
    formula_column: str | None = None,
) -> tuple[dict, pd.DataFrame]:
    candidate_formulas = {
        formula for query in queries for formula in query["formula_candidates"][:top_k]
    }
    truth_keys = {query["source_key"] for query in queries}
    formula_counts, truth_keys_by_formula, scan = scan_library(
        candidate_formulas,
        truth_keys,
        shards,
        ppm=ppm,
        smiles_column=smiles_column,
        key_column=key_column,
        mass_column=mass_column,
        formula_column=formula_column,
    )
    return summarize_library_scan(
        queries,
        formula_counts,
        truth_keys_by_formula,
        top_k=top_k,
        ppm=ppm,
        scan=scan,
    )


@lru_cache(maxsize=1_000_000)
def smiles_formula(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        return ""
    try:
        return canonical_formula(rdMolDescriptors.CalcMolFormula(molecule))
    except Exception:
        return ""


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-query", type=Path, required=True)
    parser.add_argument(
        "--library",
        action="append",
        required=True,
        help="parquet file or glob; repeat to include several libraries",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--top-k",
        action="append",
        type=int,
        default=None,
        help="formula depth; repeat for several depths (default: 1,3,5,10,25)",
    )
    parser.add_argument("--ppm", type=float, default=10.0)
    parser.add_argument("--smiles-column", default=None)
    parser.add_argument("--key-column", default=None)
    parser.add_argument("--mass-column", default=None)
    parser.add_argument("--formula-column", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    shards = _resolve_paths(args.library)
    top_values = sorted(set(args.top_k or [1, 3, 5, 10, 25]))
    max_top_k = max(top_values)
    queries = load_formula_queries(args.per_query, max_top_k)
    candidate_formulas = {
        formula for query in queries for formula in query["formula_candidates"]
    }
    truth_keys = {query["source_key"] for query in queries}
    formula_counts, truth_keys_by_formula, scan = scan_library(
        candidate_formulas,
        truth_keys,
        shards,
        ppm=args.ppm,
        smiles_column=args.smiles_column,
        key_column=args.key_column,
        mass_column=args.mass_column,
        formula_column=args.formula_column,
    )
    summaries = {}
    args.out.mkdir(parents=True, exist_ok=True)
    for top_k in top_values:
        summary, per_query = summarize_library_scan(
            queries,
            formula_counts,
            truth_keys_by_formula,
            top_k=top_k,
            ppm=args.ppm,
            scan=scan,
        )
        summaries[str(top_k)] = summary
        per_query.to_csv(args.out / f"per_query_top{top_k}.csv", index=False)
        print(json.dumps({str(top_k): summary}, indent=2), flush=True)

    payload = {
        "per_query": str(args.per_query),
        "libraries": [str(path) for path in shards],
        "summaries": summaries,
    }
    (args.out / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
