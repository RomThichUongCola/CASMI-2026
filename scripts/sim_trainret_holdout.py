"""Mo phong luat trainret tren holdout 400 phan tu, voi hang THAT cua pipeline.

Holdout da dung dung phep loai tru can thiet:
  FULL (Class 2) — bo TOAN BO dong cua phan tu khoi train, nen khong con pho
    tham chieu nao; luat chi co the ban nham.
  PART (Class 1) — chi bo cac pho TRUY VAN, giu cac pho khac cua cung chat lam
    tham chieu.  Day chinh la ca Class-1 that cua tap an.

Nen mo phong tai dung hai dieu kien do tren kho pho goc, roi ap luat len hang
da ghi cua submission, va tinh delta MRR theo tung phan tu (paired).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PPM = 12.0
ABS_DA = 0.003


def cosine(bins_a, ints_a, bins_b, ints_b) -> float:
    if not len(bins_a) or not len(bins_b):
        return 0.0
    common, ia, ib = np.intersect1d(bins_a, bins_b, assume_unique=True, return_indices=True)
    if not len(common):
        return 0.0
    return float(np.dot(ints_a[ia], ints_b[ib]))


def load_store(store: Path):
    return {name: np.load(store / f"{name}.npy") for name in
            ("precursor", "mode", "key", "instrument", "energy", "offsets",
             "peaks_bin", "peaks_int")}


def best_hit(store, query: int, order, prec_sorted, exclude_key=None) -> tuple[float, int]:
    precursor = store["precursor"]
    tolerance = PPM * 1e-6 * precursor[query] + ABS_DA
    low = np.searchsorted(prec_sorted, precursor[query] - tolerance, side="left")
    high = np.searchsorted(prec_sorted, precursor[query] + tolerance, side="right")
    window = order[low:high]
    window = window[(store["mode"][window] == store["mode"][query]) & (window != query)]
    if exclude_key is not None:
        window = window[store["key"][window] != exclude_key]
    if not len(window):
        return 0.0, -1
    offsets = store["offsets"]
    bins_q = store["peaks_bin"][offsets[query]: offsets[query + 1]]
    ints_q = store["peaks_int"][offsets[query]: offsets[query + 1]]
    best, best_key = -1.0, -1
    for candidate in window:
        value = cosine(
            bins_q, ints_q,
            store["peaks_bin"][offsets[candidate]: offsets[candidate + 1]],
            store["peaks_int"][offsets[candidate]: offsets[candidate + 1]],
        )
        if value > best:
            best, best_key = value, int(store["key"][candidate])
    return best, best_key


def level_of(cos: float, promote_top: bool) -> int | None:
    if promote_top and cos >= 0.97:
        return 1
    if cos >= 0.90:
        return 2
    if cos >= 0.80:
        return 4
    return None


def apply_rule(old_rank: int, level: int | None, hit_is_truth: bool, cap: int = 25) -> int:
    if level is None:
        return old_rank
    if hit_is_truth:
        return level
    return old_rank + 1 if old_rank >= level else old_rank


def bootstrap(delta: np.ndarray, repeats: int, seed: int) -> dict:
    generator = np.random.default_rng(seed)
    n = len(delta)
    if n == 0:
        return {"mean": 0.0, "lo": 0.0, "hi": 0.0, "p_better": 0.0}
    draws = generator.integers(0, n, size=(repeats, n))
    means = delta[draws].mean(axis=1)
    return {
        "mean": float(delta.mean()),
        "lo": float(np.percentile(means, 2.5)),
        "hi": float(np.percentile(means, 97.5)),
        "p_better": float((means > 0).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=ROOT / "artifacts/c3_trainret_store")
    parser.add_argument("--holdout", type=Path, default=ROOT / "holdout")
    parser.add_argument(
        "--e2e",
        type=Path,
        default=ROOT / "artifacts/holdout_e2e_ho_apexfull_ds_pub.csv",
    )
    parser.add_argument("--bootstrap", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "artifacts/c3_trainret_sim.json"
    )
    return parser.parse_args()


def run() -> None:
    args = main()
    store = load_store(args.store)
    truth = pd.read_csv(args.holdout / "truth.csv")
    ranks = pd.read_csv(args.e2e)[["molecule_id", "rank", "group"]]
    id_to_key = json.loads((args.store / "key_ids.json").read_text())
    key_to_id = {name: int(index) for index, name in id_to_key.items()}

    precursor = store["precursor"]
    counts = np.diff(store["offsets"])
    usable = np.flatnonzero((counts > 0) & (precursor > 0))
    order = usable[np.argsort(precursor[usable], kind="stable")]
    prec_sorted = precursor[order]
    print(f"[sim] store rows {len(precursor)} usable {len(usable)}", flush=True)

    merged = truth.merge(ranks, on=["molecule_id", "group"], how="inner")
    print(f"[sim] molecules {len(merged)}", flush=True)

    records = []
    for step, row in enumerate(merged.itertuples(index=False)):
        key14 = row.inchikey14
        key_id = key_to_id.get(key14, -1)
        if key_id < 0:
            records.append((row.molecule_id, row.group, int(row.rank), 0.0, False, -1, ""))
            continue
        rows = np.flatnonzero(store["key"] == key_id)
        rows = rows[counts[rows] > 0]
        if not len(rows):
            records.append((row.molecule_id, row.group, int(row.rank), 0.0, False, -1, ""))
            continue
        exclude_key = key_id if row.group == "FULL" else None
        best, best_key = 0.0, -1
        for query in rows:
            cos, hit = best_hit(store, int(query), order, prec_sorted, exclude_key)
            if cos > best:
                best, best_key = cos, hit
        records.append(
            (
                row.molecule_id,
                row.group,
                int(row.rank),
                float(best),
                best_key == key_id,
                len(rows),
                id_to_key.get(str(best_key), ""),
            )
        )
        if step and step % 50 == 0:
            print(f"[sim] {step}/{len(merged)}", flush=True)

    frame = pd.DataFrame(
        records,
        columns=[
            "molecule_id",
            "group",
            "rank",
            "cos",
            "hit_is_truth",
            "n_rows_of_molecule",
            "hit_key14",
        ],
    )
    frame.to_csv(args.out.with_suffix(".csv"), index=False)
    report = {"n": int(len(frame))}
    for promote_top in (True, False):
        label = "rule_promote_at_097" if promote_top else "fallback_insert_at_2"
        block = {}
        for group in ("ALL", "FULL", "PART"):
            part = frame if group == "ALL" else frame[frame.group == group]
            deltas, after_before = [], []
            n_fire = n_hit = n_new = 0
            for item in part.itertuples(index=False):
                level = level_of(item.cos, promote_top)
                if level is None:
                    deltas.append(0.0)
                    after_before.append((1.0 / item.rank, 1.0 / item.rank))
                    continue
                n_fire += 1
                n_hit += int(item.hit_is_truth)
                new_rank = apply_rule(item.rank, level, bool(item.hit_is_truth))
                if new_rank > 25:
                    new_rr = 0.0
                    n_new += 1
                else:
                    new_rr = 1.0 / new_rank
                old_rr = 1.0 / item.rank
                deltas.append(new_rr - old_rr)
                after_before.append((old_rr, new_rr))
            deltas = np.asarray(deltas)
            block[group] = {
                "mrr_before": float(np.mean([a for a, _ in after_before])),
                "mrr_after": float(np.mean([b for _, b in after_before])),
                "delta": bootstrap(deltas, args.bootstrap, args.seed),
                "fires": n_fire,
                "fires_hit_truth": n_hit,
                "precision": float(n_hit / n_fire) if n_fire else None,
                "lost_coverage": n_new,
            }
        report[label] = block
    text = json.dumps(report, indent=2)
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f"[sim] wrote {args.out}", flush=True)


if __name__ == "__main__":
    run()
