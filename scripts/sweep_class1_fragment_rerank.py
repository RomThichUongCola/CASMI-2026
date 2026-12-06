"""Sweep deterministic fragment reranking on cached Class-1 top-25 lists.

Retrieval is intentionally not repeated here. The candidate order comes from
``eval_class1_train_errors.py --fragment-weight 0``; this script scores only
the same-formula candidates already present in those lists.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from casmi import frag_rescore
from casmi.chem import monoisotopic_mass
from casmi.splits import class1_split, sample_test_like_molecules
from scripts.eval_class1_train_errors import (
    _load_meta,
    _load_peaks,
    _peaks,
    rerank_same_formula_slots,
)


def fragment_scores_for_leader_group(
    query_spectra: list[dict],
    top_keys: list[str],
    key_to_formula: dict,
    key_to_smiles: dict,
    *,
    cache: dict,
    top_limit: int = 25,
) -> dict[str, float]:
    """Score valid top-list candidates that share the leader's formula."""
    if not top_keys:
        return {}
    leader_formula = key_to_formula.get(top_keys[0])
    if leader_formula is None:
        return {}

    group_keys: list[str] = []
    group_smiles: list[str] = []
    for key in top_keys[: max(0, int(top_limit))]:
        if key_to_formula.get(key) != leader_formula:
            continue
        smiles = key_to_smiles.get(key)
        if not isinstance(smiles, str) or not smiles:
            continue
        group_keys.append(key)
        group_smiles.append(smiles)
    if len(group_keys) < 2:
        return {}

    values = frag_rescore.score_molecule(query_spectra, group_smiles, cache=cache)
    return {
        key: float(score)
        for key, score in zip(group_keys, values, strict=True)
        if score is not None and np.isfinite(float(score))
    }


def _rank_of(keys: list[str], truth_key: str) -> int | None:
    try:
        return keys.index(truth_key) + 1
    except ValueError:
        return None


def _rr(rank: int | None, top_k: int = 25) -> float:
    return 0.0 if rank is None or rank > top_k else 1.0 / rank


def evaluate_fragment_settings(
    records: list[dict],
    *,
    weight: float,
    top_k: int,
    freeze_top1: bool,
) -> dict:
    """Apply one rerank setting and report paired rank movement."""
    base_ranks: list[int | None] = []
    new_ranks: list[int | None] = []
    reranked = 0
    for record in records:
        keys = list(record["top_keys"])
        if not keys:
            base_ranks.append(None)
            new_ranks.append(None)
            continue
        candidates = np.asarray(keys, dtype=object)
        base_order = np.arange(len(keys), dtype=np.int64)
        new_order = rerank_same_formula_slots(
            base_order,
            candidates,
            record["key_to_formula"],
            record["fragment_scores"],
            weight,
            top_k,
            freeze_top1=freeze_top1,
        )
        if not np.array_equal(new_order, base_order):
            reranked += 1
        truth_key = str(record["truth_key"])
        base_ranks.append(_rank_of(keys, truth_key))
        new_ranks.append(_rank_of([keys[int(i)] for i in new_order], truth_key))

    base_top1 = float(np.mean([rank == 1 for rank in base_ranks]))
    new_top1 = float(np.mean([rank == 1 for rank in new_ranks]))
    base_mrr = float(np.mean([_rr(rank) for rank in base_ranks]))
    new_mrr = float(np.mean([_rr(rank) for rank in new_ranks]))
    return {
        "n_molecules": len(records),
        "weight": float(weight),
        "top_k": int(top_k),
        "freeze_top1": bool(freeze_top1),
        "reranked_molecules": reranked,
        "base_top1": base_top1,
        "top1": new_top1,
        "delta_top1": new_top1 - base_top1,
        "base_mrr_at_25": base_mrr,
        "mrr_at_25": new_mrr,
        "delta_mrr_at_25": new_mrr - base_mrr,
        "fixed_top1": int(sum(
            base != 1 and new == 1
            for base, new in zip(base_ranks, new_ranks, strict=True)
        )),
        "broken_top1": int(sum(
            base == 1 and new != 1
            for base, new in zip(base_ranks, new_ranks, strict=True)
        )),
        "improved_rank": int(sum(
            base is not None and new is not None and new < base
            for base, new in zip(base_ranks, new_ranks, strict=True)
        )),
        "worsened_rank": int(sum(
            base is not None and new is not None and new > base
            for base, new in zip(base_ranks, new_ranks, strict=True)
        )),
    }


def _parse_ints(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item.strip()]


def _parse_floats(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def _build_query_spectra(
    meta: pd.DataFrame,
    offsets: np.ndarray,
    mz_mem: np.ndarray,
    intensity_mem: np.ndarray,
    *,
    n_molecules: int,
    seed: int,
) -> tuple[list[list[dict]], list[str]]:
    holdout = sample_test_like_molecules(
        meta,
        n_molecules=n_molecules,
        seed=seed,
    )
    _, query_mask = class1_split(meta, holdout, frac_ref=0.5, seed=seed)
    query_mask = np.asarray(query_mask, dtype=bool).copy()
    query_mask &= (meta["instrument_type"] == "timsTOF").to_numpy()
    query_mask &= meta["neutral_mass"].between(200.0, 500.0).to_numpy()
    query_rows = np.flatnonzero(query_mask)

    keys = meta["inchikey14"].to_numpy(dtype=object)
    query_keys = keys[query_rows]
    query_mol = pd.factorize(query_keys)[0]
    if int(query_mol.max()) + 1 != n_molecules:
        raise ValueError("candidate table does not match the selected molecule split")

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
            "mode": mode,
        })

    truth_keys = [
        str(query_keys[int(np.flatnonzero(query_mol == molecule)[0])])
        for molecule in range(n_molecules)
    ]
    return query_spectra, truth_keys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", default="artifacts/class1_candidates_200.csv")
    parser.add_argument("--meta", default="artifacts/spectra_meta.parquet")
    parser.add_argument("--peaks-dir", default="artifacts")
    parser.add_argument("--n-molecules", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--weights",
        default="0,0.02,0.05,0.1,0.15,0.2,0.25,0.35,0.5,0.75,1.0",
    )
    parser.add_argument("--top-ks", default="2,3,5,10,25")
    parser.add_argument("--out", default="artifacts/class1_fragment_sweep.json")
    args = parser.parse_args()

    candidates = pd.read_csv(args.candidates)
    if len(candidates) != args.n_molecules:
        raise ValueError(
            f"candidate rows {len(candidates)} != --n-molecules {args.n_molecules}"
        )

    meta = _load_meta(Path(args.meta))
    offsets, mz_mem, intensity_mem = _load_peaks(Path(args.peaks_dir), len(meta))
    query_spectra, truth_keys = _build_query_spectra(
        meta,
        offsets,
        mz_mem,
        intensity_mem,
        n_molecules=args.n_molecules,
        seed=args.seed,
    )
    if candidates["truth_key"].astype(str).tolist() != truth_keys:
        raise ValueError("candidate truth keys do not match the selected split")

    unique = meta.drop_duplicates("inchikey14")[
        ["inchikey14", "normalized_smiles", "molecular_formula"]
    ].reset_index(drop=True)
    unique["exact_mass"] = unique["molecular_formula"].map(monoisotopic_mass)
    unique = unique[np.isfinite(unique["exact_mass"].to_numpy(float))]
    key_to_formula = dict(zip(
        unique["inchikey14"].astype(str),
        unique["molecular_formula"].astype(str),
        strict=True,
    ))
    key_to_smiles = dict(zip(
        unique["inchikey14"].astype(str),
        unique["normalized_smiles"].astype(str),
        strict=True,
    ))

    print(f"loaded {len(candidates)} cached candidate lists", flush=True)
    frag_rescore.warmup()
    print("fragment scorer warmed up", flush=True)
    cache: dict = {}
    records: list[dict] = []
    for position, row in enumerate(candidates.itertuples(index=False), start=1):
        top_keys = [key for key in str(row.top_keys).split(";") if key]
        molecule = int(row.molecule)
        records.append({
            "molecule": molecule,
            "truth_key": str(row.truth_key),
            "top_keys": top_keys,
            "key_to_formula": key_to_formula,
            "fragment_scores": fragment_scores_for_leader_group(
                query_spectra[molecule],
                top_keys,
                key_to_formula,
                key_to_smiles,
                cache=cache,
            ),
        })
        if position % 25 == 0:
            print(f"scored {position}/{len(candidates)} molecules", flush=True)

    results = []
    for freeze_top1 in (False, True):
        for weight in _parse_floats(args.weights):
            for top_k in _parse_ints(args.top_ks):
                results.append(evaluate_fragment_settings(
                    records,
                    weight=weight,
                    top_k=top_k,
                    freeze_top1=freeze_top1,
                ))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "candidates": args.candidates,
        "n_molecules": len(records),
        "molecules_with_fragment_scores": int(sum(
            len(record["fragment_scores"]) >= 2 for record in records
        )),
        "results": results,
    }, indent=2))
    best = sorted(
        results,
        key=lambda result: (-result["mrr_at_25"], -result["top1"]),
    )[:10]
    print(json.dumps(best, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
