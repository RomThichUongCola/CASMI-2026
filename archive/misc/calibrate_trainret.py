"""Calibrate the train-spectrum retrieval rule before it touches a submission.

The rule (from the public 0.510 notebook): retrieve the closest labelled train
spectra inside a precursor window of 12 ppm + 0.003 Da with the same ion mode,
cosine on 0.01 Da sqrt-intensity bins; at cosine >= 0.97 promote that structure
to rank 1, at >= 0.90 insert at rank 2, at >= 0.80 at rank 4.

Everything downstream of a retrieval hit is a rank-1 move, so the two numbers
that decide whether this is allowed are:

  precision(tau)  among queries whose best match reaches tau, how often the
                  matched structure is the truth
  coverage(tau)   how often ANY spectrum of the truth is retrievable at tau

The trap: a holdout built from train.parquet has the truth's own measurement in
the reference set, so cosine reads 1.0 and the rule looks free.  This script
excludes only the query's own row and then reports precision *stratified by how
different the matched measurement is*: same instrument and similar collision
energy is a duplicate the hidden set cannot contain, so P(different
measurement) is the number that matters.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TAUS = (0.80, 0.90, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999, 0.9999)
PPM = 12.0
ABS_DA = 0.003


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--store", type=Path, default=ROOT / "artifacts/c3_trainret_store"
    )
    parser.add_argument("--queries", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--max-candidates", type=int, default=4000)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "artifacts/c3_trainret_calibration.json"
    )
    return parser.parse_args()


def cosine(bins_a, ints_a, bins_b, ints_b) -> float:
    if not len(bins_a) or not len(bins_b):
        return 0.0
    common, ia, ib = np.intersect1d(
        bins_a, bins_b, assume_unique=True, return_indices=True
    )
    if not len(common):
        return 0.0
    return float(np.dot(ints_a[ia], ints_b[ib]))


def main() -> None:
    args = parse_args()
    started = time.time()
    store = Path(args.store)
    precursor = np.load(store / "precursor.npy")
    mode = np.load(store / "mode.npy")
    key = np.load(store / "key.npy")
    instrument = np.load(store / "instrument.npy")
    energy = np.load(store / "energy.npy")
    offsets = np.load(store / "offsets.npy")
    peaks_bin = np.load(store / "peaks_bin.npy")
    peaks_int = np.load(store / "peaks_int.npy")

    counts = np.diff(offsets)
    usable = np.flatnonzero((counts > 0) & (precursor > 0))
    print(
        f"[cal] rows {len(precursor)} usable {len(usable)} keys {key.max() + 1}",
        flush=True,
    )

    order = usable[np.argsort(precursor[usable], kind="stable")]
    prec_sorted = precursor[order]

    generator = np.random.default_rng(args.seed)
    picked = generator.choice(
        len(order), size=min(args.queries, len(order)), replace=False
    )
    queries = order[picked]
    queries = queries[np.argsort(queries)]
    print(f"[cal] queries {len(queries)}", flush=True)

    rows = []
    window_sizes = []
    for step, query in enumerate(queries):
        tolerance = PPM * 1e-6 * precursor[query] + ABS_DA
        low = np.searchsorted(prec_sorted, precursor[query] - tolerance, side="left")
        high = np.searchsorted(prec_sorted, precursor[query] + tolerance, side="right")
        window = order[low:high]
        window = window[(mode[window] == mode[query]) & (window != query)]
        window_sizes.append(len(window))
        if len(window) > args.max_candidates:
            window = window[: args.max_candidates]
        if not len(window):
            rows.append((query, 0.0, False, False, 0.0, -1.0, 0.0))
            continue
        bins_q = peaks_bin[offsets[query] : offsets[query + 1]]
        ints_q = peaks_int[offsets[query] : offsets[query + 1]]
        best_all = -1.0
        best_all_match = False
        best_all_same_measure = False
        best_same_key = -1.0
        best_same_key_far = -1.0
        best_other_key = -1.0
        for candidate in window:
            bins_c = peaks_bin[offsets[candidate] : offsets[candidate + 1]]
            ints_c = peaks_int[offsets[candidate] : offsets[candidate + 1]]
            value = cosine(bins_q, ints_q, bins_c, ints_c)
            same_key = key[candidate] == key[query]
            same_instrument = instrument[candidate] == instrument[query]
            if np.isfinite(energy[query]) and np.isfinite(energy[candidate]):
                same_energy = abs(energy[candidate] - energy[query]) < 5.0
            else:
                same_energy = False
            same_measure = bool(same_instrument and same_energy)
            if same_key:
                if value > best_same_key:
                    best_same_key = value
                if not same_measure and value > best_same_key_far:
                    best_same_key_far = value
            elif value > best_other_key:
                best_other_key = value
            if value > best_all:
                best_all = value
                best_all_match = same_key
                best_all_same_measure = same_measure
        rows.append(
            (
                int(query),
                float(best_all),
                bool(best_all_match),
                bool(best_all_same_measure),
                float(best_same_key),
                float(best_other_key),
                float(best_same_key_far),
            )
        )
        if step and step % 2000 == 0:
            print(
                f"[cal] {step}/{len(queries)} ({time.time() - started:.0f}s)",
                flush=True,
            )

    best = np.array([row[1] for row in rows])
    match = np.array([row[2] for row in rows])
    duplicate = np.array([row[3] for row in rows])
    same_key = np.array([row[4] for row in rows])
    other_key = np.array([row[5] for row in rows])
    same_key_far = np.array([row[6] for row in rows])
    window_sizes = np.array(window_sizes)

    summary = {
        "n_queries": int(len(rows)),
        "window": {
            "median": float(np.median(window_sizes)),
            "mean": float(window_sizes.mean()),
            "p90": float(np.percentile(window_sizes, 90)),
            "max": int(window_sizes.max()),
            "empty_fraction": float((window_sizes == 0).mean()),
        },
        "overall": {
            "top1_match_rate": float(match.mean()),
            "top1_duplicate_rate": float(duplicate.mean()),
            "median_best_cosine": float(np.median(best)),
        },
        "thresholds": {},
    }
    for tau in TAUS:
        fires = best >= tau
        strict = fires & ~duplicate
        fires_duplicate = fires & duplicate
        summary["thresholds"][f"{tau:g}"] = {
            "fires_fraction": float(fires.mean()),
            "fires": int(fires.sum()),
            "precision_all": float(match[fires].mean()) if fires.any() else None,
            "precision_nonduplicate": float(match[strict].mean())
            if strict.any()
            else None,
            "fires_nonduplicate": int(strict.sum()),
            "fires_duplicate": int(fires_duplicate.sum()),
            "duplicate_share_of_fires": (
                float(fires_duplicate.sum() / fires.sum()) if fires.any() else None
            ),
            "coverage_same_key_any": float((same_key >= tau).mean()),
            "coverage_same_key_different_measurement": float((same_key_far >= tau).mean()),
        }
    # how often does a different structure outrank the truth in the window?
    wrong_outranks = (other_key > same_key) & (other_key >= 0.90)
    summary["wrong_outranks_truth"] = {
        "count": int(wrong_outranks.sum()),
        "fraction": float(wrong_outranks.mean()),
        "median_same_key_cosine_when_it_happens": (
            float(np.median(same_key[wrong_outranks]))
            if wrong_outranks.any()
            else None
        ),
    }
    summary["elapsed_seconds"] = round(time.time() - started, 1)
    print(json.dumps(summary, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"[cal] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
