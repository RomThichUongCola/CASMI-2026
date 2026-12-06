"""Evaluate Class-1 library retrieval on a held-out train split.

This is a train-only simulation, not an in-sample retrieval probe. For each
selected molecule, half of its spectra are kept in the reference index and the
other half are used as queries. The search then uses only library spectra.

The error labels distinguish:
  - same_formula: the top candidate has the same molecular formula as truth
  - different_formula: the top candidate is an isobar with another formula
  - not_covered: truth is absent from the mass-window candidate set

The script also reports Tanimoto(top, truth), so same-formula errors can be
split into close isomers and structurally distant same-formula candidates.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from casmi.chem import ADDUCTS, adduct_delta, monoisotopic_mass
from casmi import frag_rescore
from casmi.retrieval import cosine, prep_spectrum
from casmi.splits import class1_split, sample_test_like_molecules

ARTIFACT_DIR = Path("artifacts")
META_COLUMNS = [
    "inchikey14",
    "normalized_smiles",
    "molecular_formula",
    "instrument_type",
    "ionization_mode",
    "adduct",
    "precursor_mz",
]
_WORKER_CONTEXT = None


def _load_meta(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=META_COLUMNS)
    delta = {adduct: adduct_delta(adduct) for adduct in ADDUCTS}
    df["neutral_mass"] = df["precursor_mz"].to_numpy(float) - df["adduct"].map(delta).to_numpy(float)
    return df


def _load_peaks(directory: Path, n_rows: int):
    offsets = np.load(directory / "peaks_offsets.npy")
    mz = np.memmap(directory / "peaks_mz.bin", dtype=np.float32, mode="r")
    intensity = np.memmap(directory / "peaks_int.bin", dtype=np.float32, mode="r")
    if len(offsets) != n_rows + 1:
        raise ValueError(f"offset mismatch: {len(offsets)} vs {n_rows + 1}")
    return offsets, mz, intensity


def _peaks(row: int, offsets, mz, intensity):
    lo, hi = int(offsets[row]), int(offsets[row + 1])
    return prep_spectrum(np.asarray(mz[lo:hi]), np.asarray(intensity[lo:hi]))


def _formula_and_tanimoto(top_smiles: str, truth_smiles: str):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    top = Chem.MolFromSmiles(str(top_smiles))
    truth = Chem.MolFromSmiles(str(truth_smiles))
    if top is None or truth is None:
        return None, None
    try:
        formula = rdMolDescriptors.CalcMolFormula(top)
    except Exception:
        formula = None
    try:
        similarity = float(DataStructs.TanimotoSimilarity(
            generator.GetFingerprint(top),
            generator.GetFingerprint(truth),
        ))
    except Exception:
        similarity = None
    return formula, similarity


def rerank_same_formula_slots(
    order: np.ndarray,
    candidates: np.ndarray,
    key_to_formula: dict,
    fragment_scores: dict,
    weight: float,
    top_k: int,
    freeze_top1: bool = False,
) -> np.ndarray:
    """Blend fragment evidence only inside same-formula slots.

    The candidate set and the slots occupied by other formulas are unchanged.
    A zero weight and missing fragment scores are exact no-ops.
    """
    order = np.asarray(order, dtype=np.int64).copy()
    if weight <= 0.0 or len(order) < 2:
        return order
    leader_formula = key_to_formula.get(str(candidates[int(order[0])]))
    if leader_formula is None:
        return order

    group = []
    start = 1 if freeze_top1 else 0
    for pos in range(start, min(int(top_k), len(order))):
        index = int(order[pos])
        key = str(candidates[index])
        if key_to_formula.get(key) != leader_formula:
            continue
        score = fragment_scores.get(key)
        if score is None or not np.isfinite(float(score)):
            continue
        group.append((pos, index, key, float(score)))
    if len(group) < 2:
        return order

    ranked_fragment = sorted(group, key=lambda item: (-item[3], item[0]))
    fragment_rank = {item[2]: rank for rank, item in enumerate(ranked_fragment, start=1)}
    ranked_group = sorted(
        group,
        key=lambda item: (
            -(
                (1.0 - float(weight)) * (1.0 / (3.0 + item[0] + 1.0))
                + float(weight) * (1.0 / (3.0 + fragment_rank[item[2]]))
            ),
            item[0],
        ),
    )
    for (slot, _, _, _), (_, index, _, _) in zip(group, ranked_group):
        order[slot] = index
    return order


def top_candidate_keys(
    candidates: np.ndarray,
    order: np.ndarray,
    limit: int = 25,
) -> list[str]:
    """Return the ranked candidate keys, capped at the submission depth."""
    return [
        str(candidates[int(index)])
        for index in np.asarray(order, dtype=np.int64)[: max(0, int(limit))]
    ]


def aggregate_query_bests(values, mode: str) -> float:
    """Aggregate one candidate's best score per query spectrum."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return float("-inf")
    if mode == "max":
        return float(finite.max())
    if mode == "mean":
        return float(finite.mean())
    if mode == "top2_mean":
        best = np.sort(finite)[-2:]
        return float(best.mean())
    raise ValueError(f"unknown aggregate mode: {mode}")


def spectra_compatible(
    query_adduct: str,
    query_instrument: str,
    ref_adduct: str,
    ref_instrument: str,
    mode: str,
) -> bool:
    """Check optional acquisition-metadata compatibility for a spectrum pair."""
    if mode == "all":
        return True
    same_adduct = str(query_adduct) == str(ref_adduct)
    same_instrument = str(query_instrument) == str(ref_instrument)
    if mode == "same_adduct":
        return same_adduct
    if mode == "same_instrument":
        return same_instrument
    if mode == "same_adduct_instrument":
        return same_adduct and same_instrument
    raise ValueError(f"unknown reference match mode: {mode}")


def _score_molecule(molecule: int) -> dict:
    """Score one molecule in a worker process."""
    context = _WORKER_CONTEXT
    selected = np.flatnonzero(context["query_mol"] == molecule)
    truth_key = str(context["query_keys"][selected[0]])
    candidates = context["query_candidates"][molecule]
    scores = np.full(len(candidates), -np.inf, dtype=float)
    ref_cache = context["ref_cache"]

    for ci, key in enumerate(candidates):
        refs = context["refs_by_key"].get(str(key), [])
        if not refs:
            continue
        best_by_query = np.full(len(selected), -np.inf, dtype=float)
        for ref_row in refs:
            if ref_row not in ref_cache:
                ref_cache[ref_row] = _peaks(
                    ref_row,
                    context["offsets"],
                    context["mz_mem"],
                    context["intensity_mem"],
                )
            ref_mz, ref_int = ref_cache[ref_row]
            for query_index, local in enumerate(selected):
                query_spectrum = context["query_spectra"][molecule][query_index]
                if not spectra_compatible(
                    query_spectrum["adduct"],
                    query_spectrum["instrument"],
                    context["meta_adduct"][ref_row],
                    context["meta_instrument"][ref_row],
                    context["reference_match"],
                ):
                    continue
                query_mz, query_int = context["query_peaks"][local]
                value = cosine(query_mz, query_int, ref_mz, ref_int, tol_da=0.01)
                if value > best_by_query[query_index]:
                    best_by_query[query_index] = value
        scores[ci] = aggregate_query_bests(
            best_by_query,
            context["aggregate"],
        )

    supported = np.flatnonzero(np.isfinite(scores))
    base_rank = None
    base_top_key = None
    order = None
    fragment_scores: dict[str, float] = {}
    fragment_used = False
    if len(supported):
        order = supported[np.argsort(-scores[supported], kind="stable")]
        truth_matches = np.flatnonzero(candidates[order] == truth_key)
        base_rank = int(truth_matches[0]) + 1 if len(truth_matches) else None
        base_top_key = str(candidates[order[0]])

        if context["fragment_weight"] > 0.0:
            leader_formula = context["key_to_formula"].get(base_top_key)
            if leader_formula is not None:
                for pos in range(min(context["fragment_top"], len(order))):
                    key = str(candidates[int(order[pos])])
                    if context["key_to_formula"].get(key) != leader_formula:
                        continue
                    smiles = context["key_to_smiles"].get(key)
                    if not isinstance(smiles, str) or not smiles:
                        continue
                    values = frag_rescore.score_molecule(
                        context["query_spectra"][molecule],
                        [smiles],
                        cache=context["fragment_cache"],
                    )
                    if values and values[0] is not None and np.isfinite(float(values[0])):
                        fragment_scores[key] = float(values[0])
                if len(fragment_scores) >= 2:
                    order = rerank_same_formula_slots(
                        order,
                        candidates,
                        context["key_to_formula"],
                        fragment_scores,
                        context["fragment_weight"],
                        context["fragment_top"],
                    )
                    fragment_used = True

    if order is not None:
        truth_matches = np.flatnonzero(candidates[order] == truth_key)
        rank = int(truth_matches[0]) + 1 if len(truth_matches) else None
        top_key = str(candidates[order[0]])
        top_score = float(scores[order[0]])
        top_keys = top_candidate_keys(candidates, order, limit=25)
    else:
        rank = None
        top_key = None
        top_score = None
        top_keys = []

    covered = truth_key in set(candidates.tolist())
    truth_formula = context["key_to_formula"].get(truth_key)
    top_formula = context["key_to_formula"].get(top_key) if top_key else None
    tanimoto = None
    if top_key and rank != 1:
        _, tanimoto = _formula_and_tanimoto(
            context["key_to_smiles"].get(top_key, ""),
            context["key_to_smiles"].get(truth_key, ""),
        )

    if rank == 1:
        error_type = "correct"
    elif not covered:
        error_type = "not_covered"
    elif top_formula == truth_formula:
        error_type = "same_formula"
    elif top_formula is not None and truth_formula is not None:
        error_type = "different_formula"
    else:
        error_type = "unknown"

    rr = 0.0 if rank is None or rank > 25 else 1.0 / rank
    base_rr = 0.0 if base_rank is None or base_rank > 25 else 1.0 / base_rank
    return {
        "molecule": molecule,
        "truth_key": truth_key,
        "truth_formula": truth_formula,
        "rank": rank,
        "base_rank": base_rank,
        "covered": bool(covered),
        "supported_candidates": int(len(supported)),
        "top_key": top_key,
        "base_top_key": base_top_key,
        "top_keys": ";".join(top_keys),
        "top_formula": top_formula,
        "top_score": top_score,
        "fragment_used": bool(fragment_used),
        "fragment_group_size": int(len(fragment_scores)),
        "tanimoto_top_truth": tanimoto,
        "error_type": error_type,
        "rr": rr,
        "base_rr": base_rr,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", default="artifacts/spectra_meta.parquet")
    parser.add_argument("--peaks-dir", default="artifacts")
    parser.add_argument("--n-molecules", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ppm", type=float, default=3.0)
    parser.add_argument("--max-refs", type=int, default=25)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--fragment-weight", type=float, default=0.0)
    parser.add_argument("--fragment-top", type=int, default=10)
    parser.add_argument(
        "--aggregate",
        choices=["max", "mean", "top2_mean"],
        default="max",
    )
    parser.add_argument(
        "--reference-match",
        choices=["all", "same_adduct", "same_instrument", "same_adduct_instrument"],
        default="all",
    )
    parser.add_argument("--out", default="artifacts/class1_train_errors")
    args = parser.parse_args()

    t0 = time.time()
    meta = _load_meta(Path(args.meta))
    offsets, mz_mem, intensity_mem = _load_peaks(Path(args.peaks_dir), len(meta))
    print(f"loaded {len(meta):,} filtered train spectra in {time.time() - t0:.0f}s", flush=True)

    holdout = sample_test_like_molecules(
        meta,
        n_molecules=args.n_molecules,
        seed=args.seed,
    )
    ref_mask, query_mask = class1_split(
        meta,
        holdout,
        frac_ref=0.5,
        seed=args.seed,
    )
    ref_mask = np.array(ref_mask, dtype=bool, copy=True)
    query_mask = np.array(query_mask, dtype=bool, copy=True)
    query_mask &= (meta["instrument_type"] == "timsTOF").to_numpy()
    query_mask &= meta["neutral_mass"].between(200.0, 500.0).to_numpy()
    query_rows = np.flatnonzero(query_mask)

    keys = meta["inchikey14"].to_numpy(dtype=object)
    query_keys = keys[query_rows]
    query_mass = meta["neutral_mass"].to_numpy(float)[query_rows]
    query_mol = pd.factorize(query_keys)[0]
    n_molecules = int(query_mol.max()) + 1
    print(f"queries: {len(query_rows):,} spectra / {n_molecules} molecules", flush=True)

    unique = meta.drop_duplicates("inchikey14")[
        ["inchikey14", "normalized_smiles", "molecular_formula"]
    ].reset_index(drop=True)
    unique["exact_mass"] = unique["molecular_formula"].map(monoisotopic_mass)
    unique = unique[np.isfinite(unique["exact_mass"].to_numpy(float))].reset_index(drop=True)
    unique = unique.sort_values("exact_mass", kind="stable").reset_index(drop=True)
    structure_mass = unique["exact_mass"].to_numpy(float)
    structure_keys = unique["inchikey14"].to_numpy(dtype=object)
    structure_smiles = unique["normalized_smiles"].to_numpy(dtype=object)
    structure_formula = unique["molecular_formula"].to_numpy(dtype=object)
    key_to_formula = dict(zip(structure_keys, structure_formula))
    key_to_smiles = dict(zip(structure_keys, structure_smiles))

    # Materialize only the reference rows needed by the query mass windows.
    query_candidates: list[np.ndarray] = []
    needed_keys: set[str] = set()
    for molecule in range(n_molecules):
        selected = np.flatnonzero(query_mol == molecule)
        candidates: set[str] = set()
        for local in selected:
            mass = query_mass[local]
            width = mass * args.ppm * 1e-6
            lo = np.searchsorted(structure_mass, mass - width, "left")
            hi = np.searchsorted(structure_mass, mass + width, "right")
            candidates.update(structure_keys[lo:hi].tolist())
        candidates.add(str(query_keys[selected[0]]))
        ordered = np.asarray(sorted(candidates), dtype=object)
        query_candidates.append(ordered)
        needed_keys.update(ordered.tolist())

    needed_mask = np.fromiter(
        (str(key) in needed_keys for key in keys),
        dtype=bool,
        count=len(keys),
    )
    ref_rows = np.flatnonzero(ref_mask & needed_mask)
    refs_by_key: dict[str, list[int]] = defaultdict(list)
    for row in ref_rows:
        refs_by_key[str(keys[row])].append(int(row))
    for key in refs_by_key:
        refs_by_key[key] = refs_by_key[key][: args.max_refs]
    print(f"reference rows: {len(ref_rows):,} for {len(refs_by_key):,} structures", flush=True)

    query_peaks = [_peaks(int(row), offsets, mz_mem, intensity_mem) for row in query_rows]
    query_spectra: list[list[dict]] = [[] for _ in range(n_molecules)]
    for local, row in enumerate(query_rows):
        lo, hi = int(offsets[row]), int(offsets[row + 1])
        meta_row = meta.iloc[int(row)]
        mode = 1 if str(meta_row["ionization_mode"]).lower() == "positive" else -1
        query_spectra[int(query_mol[local])].append({
            "mz": np.asarray(mz_mem[lo:hi], dtype=float),
            "it": np.asarray(intensity_mem[lo:hi], dtype=float),
            "prec": float(meta_row["precursor_mz"]),
            "adduct": str(meta_row["adduct"]),
            "instrument": str(meta_row["instrument_type"]),
            "mode": mode,
        })
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = {
        "query_mol": query_mol,
        "query_keys": query_keys,
        "query_candidates": query_candidates,
        "refs_by_key": refs_by_key,
        "offsets": offsets,
        "mz_mem": mz_mem,
        "intensity_mem": intensity_mem,
        "query_peaks": query_peaks,
        "query_spectra": query_spectra,
        "key_to_formula": key_to_formula,
        "key_to_smiles": key_to_smiles,
        "ref_cache": {},
        "fragment_cache": {},
        "fragment_weight": float(args.fragment_weight),
        "fragment_top": int(args.fragment_top),
        "aggregate": args.aggregate,
        "reference_match": args.reference_match,
        "meta_adduct": meta["adduct"].astype(str).to_numpy(),
        "meta_instrument": meta["instrument_type"].astype(str).to_numpy(),
    }
    rows_out: list[dict] = []
    t1 = time.time()

    if args.jobs <= 1:
        for molecule in range(n_molecules):
            rows_out.append(_score_molecule(molecule))
            if (molecule + 1) % 50 == 0:
                print(f"  scored {molecule + 1}/{n_molecules} ({time.time() - t1:.0f}s)", flush=True)
    else:
        with mp.get_context("fork").Pool(args.jobs) as pool:
            for done, row in enumerate(pool.imap_unordered(_score_molecule, range(n_molecules), chunksize=1), 1):
                rows_out.append(row)
                if done % 50 == 0:
                    print(f"  scored {done}/{n_molecules} ({time.time() - t1:.0f}s)", flush=True)
    rows_out.sort(key=lambda row: row["molecule"])

    out = pd.DataFrame(rows_out)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path.with_suffix(".csv"), index=False)

    errors = out[out["rank"] != 1]
    same = errors[errors["error_type"] == "same_formula"]
    different = errors[errors["error_type"] == "different_formula"]
    close = same[same["tanimoto_top_truth"].fillna(-1.0) >= 0.7]
    summary = {
        "n_molecules": int(len(out)),
        "coverage": float(out["covered"].mean()),
        "base_top1": float((out["base_rank"] == 1).mean()),
        "base_mrr_at_25": float(out["base_rr"].mean()),
        "top1": float((out["rank"] == 1).mean()),
        "mrr_at_25": float(out["rr"].mean()),
        "rank_distribution": {
            str(k): int(v) for k, v in out["rank"].value_counts().sort_index().items()
        },
        "fragment_weight": float(args.fragment_weight),
        "fragment_top": int(args.fragment_top),
        "aggregate": args.aggregate,
        "reference_match": args.reference_match,
        "fragment_used_molecules": int(out["fragment_used"].sum()),
        "rank1_errors": int(len(errors)),
        "same_formula_errors": int(len(same)),
        "different_formula_errors": int(len(different)),
        "same_formula_fraction_of_errors": float(len(same) / len(errors)) if len(errors) else 0.0,
        "close_isomer_errors_tanimoto_ge_0_7": int(len(close)),
        "close_isomer_fraction_of_errors": float(len(close) / len(errors)) if len(errors) else 0.0,
        "not_covered_errors": int((errors["error_type"] == "not_covered").sum()),
        "unknown_errors": int((errors["error_type"] == "unknown").sum()),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_path.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_path.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
