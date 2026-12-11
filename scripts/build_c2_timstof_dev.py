"""Build a leakage-controlled timsTOF Class-2 development set.

Why this exists
---------------
Every Class-2 lever measured so far was measured either on the 248-query MassBank
domain (a domain the competition test does not resemble) or on the 400-molecule
end-to-end holdout, whose ``prefusion`` list already has the truth at rank 1 for
191/200 FULL molecules because the static pool and FPNet contain the evaluation
structures.  ``docs/class2-ltr-ranker.md`` names the missing instrument: a timsTOF
development set with evaluation keys removed from the pool and a fold-safe FPNet.

This script builds the first half of that instrument: honest queries and honest
candidate lists.

What is honest here
-------------------
Class 2 means "no reference spectrum exists for the structure, but the structure
is in the candidate pool".  So:

* the truth structure stays IN the pool (that is the definition of Class 2);
* every spectrum whose InChIKey14 equals ANY dev query key is removed from the
  retrieval gallery, so the query cannot be found by the Class-1 shortcut;
* the candidate list is a mass window on the pipeline's own 710k pool, not a list
  harvested from a submission that already knew the answer;
* dev keys are ordered by a seeded hash, never alphabetically: the old timsTOF
  split's 192 queries were all ``AAA...`` keys, a documented split artefact.

The ``--leak-audit`` arm deliberately re-adds the query's own spectra to the
gallery.  The gap between the two arms is exactly the optimism the old holdout
carried, and it is reported, not hidden.

Usage
-----
    .venv/bin/python scripts/build_c2_timstof_dev.py --max-queries 8     # smoke
    .venv/bin/python scripts/build_c2_timstof_dev.py --max-queries 300
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.casmi.candidate_ranking import rank_metrics  # noqa: E402
from src.casmi.chem import neutral_mass  # noqa: E402
from src.casmi.retrieval import cosine, prep_spectrum  # noqa: E402

TRAIN = Path("data/raw/train.parquet")
POOL = Path("artifacts/poolprobe/pool_meta.parquet")
EXCLUDE = Path("artifacts/external_training_exclude_keys.parquet")
HOLDOUT_QUERIES = Path("data/holdout/query_keys.csv")
OUT_DIR = Path("artifacts/c2_timstof_dev")

META_COLUMNS = [
    "inchikey14",
    "molecular_formula",
    "instrument_type",
    "adduct",
    "precursor_mz",
    "num_peaks",
]
SPECTRUM_COLUMNS = [
    "inchikey14",
    "precursor_mz",
    "ms2_mzs",
    "ms2_normalized_intensities",
]


def _hash_rank(value: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def load_exclusions() -> set[str]:
    """Keys that must never appear as dev queries."""
    excluded: set[str] = set()
    table = pq.read_table(EXCLUDE).to_pandas()
    flagged = table["class3_proxy"].astype(bool) | table["timstof_holdout"].astype(bool)
    excluded |= set(table.loc[flagged, "key14"].astype(str))
    if HOLDOUT_QUERIES.exists():
        raw = pd.read_csv(HOLDOUT_QUERIES, usecols=["key"])
        excluded |= {str(k).split("|")[0] for k in raw["key"]}
    return excluded


def scan_metadata() -> pd.DataFrame:
    """timsTOF rows only, streamed: never materialises the 3 GB parquet."""
    keep: list[pd.DataFrame] = []
    parquet = pq.ParquetFile(TRAIN)
    for batch in parquet.iter_batches(batch_size=200_000, columns=META_COLUMNS):
        frame = batch.to_pandas()
        tims = frame.loc[
            frame["instrument_type"]
            .astype(str)
            .str.contains("tims", case=False, na=False)
        ]
        if len(tims):
            keep.append(tims)
    return pd.concat(keep, ignore_index=True)


def select_queries(
    tims: pd.DataFrame,
    *,
    excluded: set[str],
    pool_keys: set[str],
    max_queries: int,
    seed: int,
) -> pd.DataFrame:
    """One spectrum per eligible timsTOF key, chosen deterministically."""
    tims = tims.copy()
    tims["inchikey14"] = tims["inchikey14"].astype(str)
    tims = tims.loc[tims["inchikey14"].isin(pool_keys)]
    tims = tims.loc[~tims["inchikey14"].isin(excluded)]

    tims["neutral_mass_query"] = [
        neutral_mass(float(mz), str(adduct)) if pd.notna(mz) else None
        for mz, adduct in zip(tims["precursor_mz"], tims["adduct"])
    ]
    tims = tims.loc[tims["neutral_mass_query"].notna()]

    tims["_tie"] = [_hash_rank(k, seed) for k in tims["inchikey14"]]
    tims = tims.sort_values(
        ["inchikey14", "num_peaks", "_tie"], ascending=[True, False, True]
    )
    picked = tims.drop_duplicates("inchikey14", keep="first")

    keys = sorted(picked["inchikey14"], key=lambda k: _hash_rank(k, seed))
    keys = keys[:max_queries]
    return picked.set_index("inchikey14").loc[keys].reset_index()


def collect_spectra(dev_keys: set[str], candidate_keys: set[str]) -> tuple[dict, dict]:
    """One streaming pass: spectra for dev queries and for candidate structures."""
    wanted = set(dev_keys) | set(candidate_keys)
    dev_spectra: dict[str, list[tuple[float, np.ndarray, np.ndarray]]] = {}
    gallery: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    parquet = pq.ParquetFile(TRAIN)
    for batch in parquet.iter_batches(batch_size=50_000, columns=SPECTRUM_COLUMNS):
        keys = [str(k) for k in batch.column("inchikey14").to_pylist()]
        hit = [i for i, k in enumerate(keys) if k in wanted]
        if not hit:
            continue
        mz_column = batch.column("ms2_mzs")
        int_column = batch.column("ms2_normalized_intensities")
        precursor_column = batch.column("precursor_mz")
        for i in hit:
            # decode only the rows we keep: to_pylist() on the whole column
            # materialises 50k Python lists and is what OOM-killed the first run.
            mzs, ints = mz_column[i].as_py(), int_column[i].as_py()
            precursors = precursor_column[i].as_py()
            if not mzs or not ints:
                continue
            try:
                mz, it = prep_spectrum(np.asarray(mzs, float), np.asarray(ints, float))
            except Exception:
                continue
            key = keys[i]
            if key in dev_keys:
                dev_spectra.setdefault(key, []).append(
                    (float(precursors) if precursors is not None else 0.0, mz, it)
                )
            else:
                gallery.setdefault(key, []).append((mz, it))
    return dev_spectra, gallery


def pick_query_spectrum(
    spectra: list[tuple[float, np.ndarray, np.ndarray]], precursor_mz: float
) -> tuple[np.ndarray, np.ndarray]:
    """The spectrum of the chosen row: closest precursor, then most peaks."""
    ordered = sorted(
        spectra,
        key=lambda item: (abs(item[0] - precursor_mz), -len(item[1])),
    )
    _, mz, it = ordered[0]
    return mz, it


def score_candidates(
    query_spectrum: tuple[np.ndarray, np.ndarray],
    candidates: pd.DataFrame,
    gallery: dict[str, list[tuple[np.ndarray, np.ndarray]]],
) -> pd.DataFrame:
    query_mz, query_it = query_spectrum
    out = candidates.copy()
    best = []
    for key in out["candidate_key"].astype(str):
        value = 0.0
        for mz, it in gallery.get(key, ()):
            value = max(value, cosine(query_mz, query_it, mz, it))
            if value >= 0.999:
                break
        best.append(value)
    out["library_cosine"] = best
    return out


def _zblend(frame: pd.DataFrame, library_weight: float = 1.0) -> pd.Series:
    ppm = frame["abs_ppm"].to_numpy(dtype=float)
    lib = frame["library_cosine"].to_numpy(dtype=float)
    ppm_z = (ppm - ppm.mean()) / (ppm.std() + 1e-9)
    lib_z = (lib - lib.mean()) / (lib.std() + 1e-9)
    return pd.Series(-ppm_z + library_weight * lib_z, index=frame.index)


POLICIES = ("ppm", "z_lib", "formula_ppm", "formula_z_lib")


def order_policy(frame: pd.DataFrame, policy: str) -> list[str]:
    """Named deployable orderings.

    A plain ``library_cosine`` descending sort is wrong for Class 2: the truth
    has no reference spectrum by definition, so it carries cosine exactly 0.0 and
    every candidate that merely *has* a spectrum would outrank it. The blends
    mirror what the pipeline does instead.
    """
    frame = frame.assign(_score=_zblend(frame))
    if policy == "ppm":
        ordered = frame.sort_values("abs_ppm", ascending=True)
    elif policy == "z_lib":
        ordered = frame.sort_values(["_score", "abs_ppm"], ascending=[False, True])
    elif policy == "formula_ppm":
        ordered = frame.sort_values(
            ["formula_match", "abs_ppm"], ascending=[False, True]
        )
    elif policy == "formula_z_lib":
        ordered = frame.sort_values(
            ["formula_match", "_score", "abs_ppm"], ascending=[False, False, True]
        )
    else:
        raise ValueError(f"unknown policy {policy}")
    return ordered["candidate_key"].astype(str).tolist()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-queries", type=int, default=300)
    parser.add_argument("--ppm", type=float, default=10.0)
    parser.add_argument("--max-candidates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pool = pq.read_table(POOL).to_pandas()
    pool["key"] = pool["key"].astype(str)
    pool_keys = set(pool["key"])
    print(f"[dev] pool rows {len(pool):,}", flush=True)

    tims = scan_metadata()
    print(f"[dev] timsTOF rows {len(tims):,}", flush=True)

    excluded = load_exclusions()
    print(f"[dev] excluded keys {len(excluded):,}", flush=True)

    queries = select_queries(
        tims,
        excluded=excluded,
        pool_keys=pool_keys,
        max_queries=args.max_queries,
        seed=args.seed,
    )
    print(f"[dev] queries {len(queries)}", flush=True)

    rows: list[pd.DataFrame] = []
    query_rows: list[dict] = []
    for rec in queries.itertuples(index=False):
        key = str(rec.inchikey14)
        neutral = float(rec.neutral_mass_query)
        window = pool.loc[(pool["mass"] - neutral).abs() <= neutral * args.ppm * 1e-6]
        if window.empty:
            query_rows.append(
                {
                    "query": key,
                    "n_candidates": 0,
                    "n_window": 0,
                    "truth_in_window": False,
                    "truth_abs_ppm": None,
                    "query_formula": rec.molecular_formula,
                    "neutral_mass": neutral,
                    "n_query_peaks": int(rec.num_peaks),
                }
            )
            continue
        window = window.copy()
        window["abs_ppm"] = (window["mass"] - neutral).abs() / neutral * 1e6
        window["formula_match"] = window["formula"].astype(str) == str(
            rec.molecular_formula
        )
        window["is_truth"] = window["key"] == key
        window["query"] = key
        n_window = len(window)
        window = window.sort_values("abs_ppm").head(args.max_candidates)
        truth_in = bool(window["is_truth"].any())
        query_rows.append(
            {
                "query": key,
                "n_candidates": int(len(window)),
                "n_window": int(n_window),
                "truth_in_window": truth_in,
                "truth_abs_ppm": float(window.loc[window["is_truth"], "abs_ppm"].min())
                if truth_in
                else None,
                "query_formula": rec.molecular_formula,
                "neutral_mass": neutral,
                "n_query_peaks": int(rec.num_peaks),
            }
        )
        rows.append(window)

    candidates = pd.concat(rows, ignore_index=True).rename(
        columns={"key": "candidate_key"}
    )
    candidates["abs_ppm"] = candidates["abs_ppm"].astype(float)
    candidates["formula_match"] = candidates["formula_match"].astype(bool)
    print(
        f"[dev] candidate rows {len(candidates):,} "
        f"over {candidates['query'].nunique()} queries",
        flush=True,
    )

    dev_keys = set(queries["inchikey14"].astype(str))
    candidate_keys = set(candidates["candidate_key"].astype(str))
    dev_spectra, gallery = collect_spectra(dev_keys, candidate_keys)
    print(
        f"[dev] gallery keys {len(gallery):,} spectra "
        f"{sum(len(v) for v in gallery.values()):,}; "
        f"dev spectra {sum(len(v) for v in dev_spectra.values()):,}",
        flush=True,
    )

    query_spectra = {
        str(rec.inchikey14): pick_query_spectrum(
            dev_spectra[str(rec.inchikey14)], float(rec.precursor_mz)
        )
        for rec in queries.itertuples(index=False)
        if str(rec.inchikey14) in dev_spectra
    }

    arms: dict[str, dict] = {}
    for arm in ("honest", "leak_audit"):
        if arm == "leak_audit":
            merged = {k: list(v) for k, v in gallery.items()}
            for key, spectra in dev_spectra.items():
                merged.setdefault(key, []).extend((mz, it) for _, mz, it in spectra)
        else:
            merged = gallery
        scored = pd.concat(
            [
                score_candidates(query_spectra[q], grp, merged)
                for q, grp in candidates.groupby("query", sort=False)
                if q in query_spectra
            ],
            ignore_index=True,
        )
        grouped = list(scored.groupby("query", sort=False))
        truth = {q: q for q, _ in grouped}
        arms[arm] = {
            "n_queries": len(grouped),
            "mean_library_cosine_truth": float(
                scored.loc[scored["is_truth"], "library_cosine"].mean()
            ),
            "mean_library_cosine_other": float(
                scored.loc[~scored["is_truth"], "library_cosine"].mean()
            ),
            "policies": {},
        }
        for policy in POLICIES:
            lists = {q: order_policy(grp, policy) for q, grp in grouped}
            arms[arm]["policies"][policy] = rank_metrics(lists, truth, cutoff=25)
        print(f"[dev] {arm}: {arms[arm]['policies']}", flush=True)
        if arm == "honest":
            scored.to_parquet(args.out / "candidates.parquet", index=False)

    queries_frame = pd.DataFrame(query_rows)
    queries_frame.to_parquet(args.out / "queries.parquet", index=False)

    report = {
        "config": {
            "ppm": args.ppm,
            "max_candidates": args.max_candidates,
            "max_queries": args.max_queries,
            "seed": args.seed,
            "pool": str(POOL),
            "train": str(TRAIN),
        },
        "coverage": {
            "queries": int(len(queries_frame)),
            "queries_scored": arms["honest"]["n_queries"],
            "truth_in_window": int(queries_frame["truth_in_window"].sum()),
            "truth_in_window_rate": float(queries_frame["truth_in_window"].mean()),
            "mean_candidates": float(queries_frame["n_candidates"].mean()),
            "mean_window": float(queries_frame["n_window"].mean()),
            "median_window": float(queries_frame["n_window"].median()),
        },
        "arms": arms,
        "leak_gap_mrr": {
            policy: float(
                arms["leak_audit"]["policies"][policy]["mrr"]
                - arms["honest"]["policies"][policy]["mrr"]
            )
            for policy in POLICIES
        },
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["coverage"], indent=2), flush=True)
    print(
        "[dev] leak_audit - honest MRR = " + json.dumps({k: round(v, 4) for k, v in report["leak_gap_mrr"].items()}), flush=True
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
