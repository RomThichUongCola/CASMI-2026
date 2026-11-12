"""Veto Class-1 candidates that fail a structural fragment-explanation floor.

This is a decision-rule change, not a weight sweep. The cached top-25 lists from
``eval_class1_train_errors.py --fragment-weight 0`` are reused unchanged; the only
new information is the MetFrag-lite explained-intensity share of each candidate
(:func:`casmi.frag_rescore.score_molecule`).

Pre-registered rule (fixed before looking at any result)
--------------------------------------------------------
For base order [c0, c1, ...]:

  eligible = score is not None and score >= tau
  unknown  = score is None            (unparsable candidate: no evidence)
  low      = score is not None and score <  tau

  new_order = eligible + unknown + low        (stable inside each block)

A second, conservative variant (``leader_only``) changes at most rank 1: if the
leader is explicitly ``low`` and some candidate is ``eligible``, the first
eligible candidate moves to the front.

Pre-registered selection protocol
---------------------------------
Thresholds are NOT chosen on the data they are reported on. Molecules are split
by index parity; for each half the best tau is chosen on the *opposite* half and
applied to the current half. The reported delta is therefore cross-fitted over
all molecules, with a paired bootstrap CI. The in-sample grid is printed only for
transparency and must not be quoted as a result.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from casmi import frag_rescore
from scripts.eval_class1_train_errors import _load_meta, _load_peaks
from scripts.sweep_class1_fragment_rerank import (
    _build_query_spectra,
    _rank_of,
    _rr,
)

DEFAULT_TAUS = (0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)


def veto_order(
    keys: list[str], scores: dict[str, float | None], tau: float
) -> list[str]:
    eligible, unknown, low = [], [], []
    for key in keys:
        score = scores.get(key)
        if score is None:
            unknown.append(key)
        elif score >= tau:
            eligible.append(key)
        else:
            low.append(key)
    return eligible + unknown + low


def leader_only_order(
    keys: list[str], scores: dict[str, float | None], tau: float
) -> list[str]:
    if not keys:
        return keys
    leader = scores.get(keys[0])
    if leader is None or leader >= tau:
        return list(keys)
    for position, key in enumerate(keys[1:], start=1):
        score = scores.get(key)
        if score is not None and score >= tau:
            return [key] + keys[:position] + keys[position + 1 :]
    return list(keys)


RULES = {"veto": veto_order, "leader_only": leader_only_order}


def _score_table(
    candidates: pd.DataFrame,
    query_spectra: list[list[dict]],
    key_to_smiles: dict[str, str],
    max_score: int,
) -> list[dict[str, float | None]]:
    frag_rescore.warmup()
    cache: dict = {}
    table: list[dict[str, float | None]] = []
    limit = len(candidates) if max_score <= 0 else min(max_score, len(candidates))
    started = time.time()
    for molecule in range(len(candidates)):
        if molecule >= limit:
            table.append({})
            continue
        raw = candidates.iloc[molecule]["top_keys"]
        keys = [k for k in str(raw).split(";") if k] if isinstance(raw, str) else []
        smiles = [key_to_smiles.get(k, "") for k in keys]
        values = frag_rescore.score_molecule(
            query_spectra[molecule], smiles, cache=cache
        )
        scores: dict[str, float | None] = {}
        for key, value in zip(keys, values, strict=True):
            scores[key] = None if value is None else float(value)
        table.append(scores)
        if molecule and molecule % 50 == 0:
            rate = (time.time() - started) / (molecule + 1)
            print(
                f"scored {molecule + 1}/{limit} molecules "
                f"({rate:.2f}s/mol, eta {rate * (limit - molecule - 1) / 60:.1f} min)",
                flush=True,
            )
    return table


def _apply(
    candidates: pd.DataFrame,
    score_table: list[dict[str, float | None]],
    rule: str,
    tau: float,
) -> dict:
    apply_rule = RULES[rule]
    base_ranks: list[int | None] = []
    new_ranks: list[int | None] = []
    changed = 0
    for molecule in range(len(candidates)):
        row = candidates.iloc[molecule]
        raw = row["top_keys"]
        keys = [k for k in str(raw).split(";") if k] if isinstance(raw, str) else []
        truth_key = str(row["truth_key"])
        if not keys:
            base_ranks.append(None)
            new_ranks.append(None)
            continue
        scores = score_table[molecule]
        new_keys = apply_rule(keys, scores, tau)
        if new_keys != keys:
            changed += 1
        base_ranks.append(_rank_of(keys, truth_key))
        new_ranks.append(_rank_of(new_keys, truth_key))

    base_rr = np.array([_rr(rank) for rank in base_ranks], dtype=float)
    new_rr = np.array([_rr(rank) for rank in new_ranks], dtype=float)
    base_top1 = float(np.mean([rank == 1 for rank in base_ranks]))
    new_top1 = float(np.mean([rank == 1 for rank in new_ranks]))
    return {
        "rule": rule,
        "tau": float(tau),
        "changed_molecules": changed,
        "base_top1": base_top1,
        "top1": new_top1,
        "delta_top1": new_top1 - base_top1,
        "base_mrr_at_25": float(base_rr.mean()),
        "mrr_at_25": float(new_rr.mean()),
        "delta_mrr_at_25": float((new_rr - base_rr).mean()),
        "fixed_top1": int(
            sum(b != 1 and n == 1 for b, n in zip(base_ranks, new_ranks, strict=True))
        ),
        "broken_top1": int(
            sum(b == 1 and n != 1 for b, n in zip(base_ranks, new_ranks, strict=True))
        ),
        "improved_rank": int(
            sum(
                b is not None and n is not None and n < b
                for b, n in zip(base_ranks, new_ranks, strict=True)
            )
        ),
        "worsened_rank": int(
            sum(
                b is not None and n is not None and n > b
                for b, n in zip(base_ranks, new_ranks, strict=True)
            )
        ),
        "_base_rr": base_rr,
        "_new_rr": new_rr,
    }


def _bootstrap_ci(
    deltas: np.ndarray, seed: int = 0, draws: int = 10000
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(deltas), size=(draws, len(deltas)))
    means = deltas[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", default="artifacts/class1_400_max.csv")
    parser.add_argument("--meta", default="artifacts/spectra_meta.parquet")
    parser.add_argument("--peaks-dir", default="artifacts")
    parser.add_argument("--n-molecules", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-score",
        type=int,
        default=0,
        help="score only the first N molecules (0 = all)",
    )
    parser.add_argument("--taus", default=",".join(str(t) for t in DEFAULT_TAUS))
    parser.add_argument("--rules", default="veto,leader_only")
    parser.add_argument("--out", default="artifacts/class1_fragment_veto/report.json")
    args = parser.parse_args()

    taus = [float(t) for t in args.taus.split(",") if t.strip()]
    rules = [r for r in args.rules.split(",") if r.strip()]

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

    unique = meta.drop_duplicates("inchikey14")[["inchikey14", "normalized_smiles"]]
    key_to_smiles = dict(zip(unique["inchikey14"], unique["normalized_smiles"]))

    t0 = time.time()
    score_table = _score_table(candidates, query_spectra, key_to_smiles, args.max_score)
    print(f"fragment scoring done in {time.time() - t0:.0f}s", flush=True)

    scored_molecules = sum(
        1 for scores in score_table if any(v is not None for v in scores.values())
    )
    leaders_scored = sum(
        1
        for molecule, scores in enumerate(score_table)
        if scores
        and scores.get(str(candidates.iloc[molecule]["top_keys"]).split(";")[0])
        is not None
    )

    report: dict = {
        "candidates": args.candidates,
        "n_molecules": int(len(candidates)),
        "molecules_with_any_fragment_score": int(scored_molecules),
        "leaders_with_fragment_score": int(leaders_scored),
        "scoring_seconds": round(time.time() - t0, 1),
        "protocol": "cross-fitted threshold (parity halves), paired bootstrap CI",
        "rules": {},
    }

    parity = np.arange(len(candidates)) % 2
    for rule in rules:
        grid = [_apply(candidates, score_table, rule, tau) for tau in taus]
        curve = [
            {k: v for k, v in result.items() if not k.startswith("_")}
            for result in grid
        ]

        # Cross-fitted: choose tau on the opposite half, evaluate on this half.
        cross_rr_new = np.zeros(len(candidates), dtype=float)
        chosen = {0: None, 1: None}
        for half in (0, 1):
            other = 1 - half
            other_rows = np.flatnonzero(parity == other)
            best = max(
                grid,
                key=lambda result: (
                    result["_new_rr"][other_rows].mean()
                    - result["_base_rr"][other_rows].mean()
                ),
            )
            chosen[half] = best["tau"]
            rows = np.flatnonzero(parity == half)
            cross_rr_new[rows] = best["_new_rr"][rows]

        base_rr = grid[0]["_base_rr"]
        deltas = cross_rr_new - base_rr
        low, high = _bootstrap_ci(deltas)
        report["rules"][rule] = {
            "in_sample_curve": curve,
            "cross_fitted_tau_per_half": chosen,
            "cross_fitted_delta_mrr_at_25": float(deltas.mean()),
            "cross_fitted_delta_ci95": [low, high],
            "cross_fitted_delta_top1": float(
                np.mean(cross_rr_new == 1.0) - np.mean(base_rr == 1.0)
            ),
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rules"}, indent=2))
    for rule, payload in report["rules"].items():
        print(
            f"{rule}: cross-fitted dMRR {payload['cross_fitted_delta_mrr_at_25']:+.4f} "
            f"CI95 [{payload['cross_fitted_delta_ci95'][0]:+.4f}, "
            f"{payload['cross_fitted_delta_ci95'][1]:+.4f}] "
            f"tau={payload['cross_fitted_tau_per_half']}"
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
