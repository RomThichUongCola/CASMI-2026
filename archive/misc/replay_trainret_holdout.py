"""Chep lai DUNG ngu nghia o trainret cua notebook 0.510 tren holdout 400 phan tu.

Khac ban mo phong tho o sim_trainret_holdout.py: o day tai dung ham _insert cua
ho — khu trung lap theo CHUOI SMILES, toi da 25 ung vien, toi da 3 cau truc moi
phan tu, cong nm >= 6, va chen bang chinh `normalized_smiles` cua train.  Diem
duoc cham bang khoa metric (tautomer + bo stereo), khong phai so chuoi tho.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PPM = 12.0
ABS_DA = 0.003
MIN_SHARED = 6


@lru_cache(maxsize=400_000)
def metric_key(smiles: str) -> str | None:
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.MolStandardize import rdMolStandardize

        RDLogger.DisableLog("rdApp.*")
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            return None
        Chem.RemoveStereochemistry(molecule)
        try:
            molecule = rdMolStandardize.TautomerEnumerator().Canonicalize(molecule)
        except Exception:
            pass
        key = Chem.MolToInchiKey(molecule)
        return key[:14] if key else None
    except Exception:
        return None


def insert(smis, new, idx):
    """Ban sao nguyen van cua _insert trong o 26."""
    if not new or new in smis:
        return smis, 0
    smis = list(smis)
    idx = max(0, min(idx, len(smis)))
    old1 = smis[0] if smis else None
    smis.insert(idx, new)
    return smis[:25], int(smis[0] != old1)


def reciprocal_rank(smiles_list, truth_metric) -> float:
    for position, smiles in enumerate(smiles_list, start=1):
        if metric_key(smiles) == truth_metric:
            return 1.0 / position
    return 0.0


def bootstrap(delta: np.ndarray, repeats: int, seed: int) -> dict:
    generator = np.random.default_rng(seed)
    draws = generator.integers(0, len(delta), size=(repeats, len(delta)))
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
        "--submission",
        type=Path,
        default=ROOT / "artifacts/holdout_runs/apexfull-ds-pub/baseline_submission.csv",
    )
    parser.add_argument(
        "--max-precursor",
        type=float,
        default=None,
        help="chi dung cac dong truy van co precursor <= nguong (bo dimer, tap an khong co)",
    )
    parser.add_argument("--bootstrap", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/c3_trainret_replay.json")
    args = parser.parse_args()

    store = {name: np.load(args.store / f"{name}.npy") for name in
             ("precursor", "mode", "key", "offsets", "peaks_bin", "peaks_int")}
    id_to_key = json.loads((args.store / "key_ids.json").read_text())
    key_smiles = json.loads((args.store / "key_smiles.json").read_text())
    key_to_id = {name: int(index) for index, name in id_to_key.items()}
    truth = pd.read_csv(args.holdout / "truth.csv")
    submission = pd.read_csv(args.submission)

    precursor = store["precursor"]
    offsets = store["offsets"]
    counts = np.diff(offsets)
    usable = np.flatnonzero((counts > 0) & (precursor > 0))
    order = usable[np.argsort(precursor[usable], kind="stable")]
    prec_sorted = precursor[order]
    print(f"[replay] store rows {len(precursor)} usable {len(usable)}", flush=True)

    records = []
    for step, row in enumerate(truth.itertuples(index=False)):
        molecule = row.molecule_id
        key_id = key_to_id.get(row.inchikey14, -1)
        cands = [s for s in str(submission.loc[submission.molecule_id == molecule, "smiles"].iloc[0]).split(";") if s]
        truth_metric = metric_key(row.smiles)
        before = reciprocal_rank(cands, truth_metric)

        hits: dict[int, tuple[float, int]] = {}
        rows = np.flatnonzero(store["key"] == key_id) if key_id >= 0 else np.empty(0, int)
        rows = rows[counts[rows] > 0]
        if args.max_precursor is not None:
            rows = rows[precursor[rows] <= args.max_precursor]
        for query in rows:
            tolerance = PPM * 1e-6 * precursor[query] + ABS_DA
            low = np.searchsorted(prec_sorted, precursor[query] - tolerance, side="left")
            high = np.searchsorted(prec_sorted, precursor[query] + tolerance, side="right")
            window = order[low:high]
            window = window[(store["mode"][window] == store["mode"][query]) & (window != query)]
            if row.group == "FULL":
                window = window[store["key"][window] != key_id]
            if not len(window):
                continue
            bins_q = store["peaks_bin"][offsets[query]: offsets[query + 1]]
            ints_q = store["peaks_int"][offsets[query]: offsets[query + 1]]
            for candidate in window:
                bins_c = store["peaks_bin"][offsets[candidate]: offsets[candidate + 1]]
                ints_c = store["peaks_int"][offsets[candidate]: offsets[candidate + 1]]
                shared, ia, ib = np.intersect1d(bins_q, bins_c, assume_unique=True, return_indices=True)
                if len(shared) < MIN_SHARED:
                    continue
                value = float(np.dot(ints_q[ia], ints_c[ib]))
                if value < 0.80:
                    continue
                struct = int(store["key"][candidate])
                if struct not in hits or value > hits[struct][0]:
                    hits[struct] = (value, len(shared))
        ranked = sorted(hits.items(), key=lambda item: -item[1][0])[:3]
        n_hits = n_prom = n_ins = 0
        noop = 0
        smis = list(cands)
        for struct, (value, shared) in ranked:
            new = key_smiles.get(id_to_key.get(str(struct), ""), "")
            if not new:
                continue
            previous = list(smis)
            if value >= 0.97:
                smis, changed = insert(smis, new, 0)
                n_prom += changed
                n_hits += 1
            elif value >= 0.90:
                smis, _ = insert(smis, new, 1)
                n_ins += 1
            else:
                smis, _ = insert(smis, new, 3)
                n_ins += 1
            noop += int(smis == previous)
        after = reciprocal_rank(smis, truth_metric)
        best_cos = ranked[0][1][0] if ranked else 0.0
        records.append((molecule, row.group, best_cos, before, after, n_hits, n_prom, n_ins, noop, len(cands)))
        if step and step % 50 == 0:
            print(f"[replay] {step}/{len(truth)}", flush=True)

    frame = pd.DataFrame(
        records,
        columns=["molecule_id", "group", "cos", "rr_before", "rr_after", "hits", "promotions", "insertions", "noop", "n_cand"],
    )
    frame.to_csv(args.out.with_suffix(".csv"), index=False)
    report = {"n": int(len(frame))}
    for group in ("ALL", "FULL", "PART"):
        part = frame if group == "ALL" else frame[frame.group == group]
        delta = (part.rr_after - part.rr_before).to_numpy()
        report[group] = {
            "mrr_before": float(part.rr_before.mean()),
            "mrr_after": float(part.rr_after.mean()),
            "delta": bootstrap(delta, args.bootstrap, args.seed),
            "n_better": int((delta > 0).sum()),
            "n_worse": int((delta < 0).sum()),
            "fires_097": int((part.cos >= 0.97).sum()),
            "fires_090": int(((part.cos >= 0.90) & (part.cos < 0.97)).sum()),
            "fires_080": int(((part.cos >= 0.80) & (part.cos < 0.90)).sum()),
            "noop_insertions": int(part.noop.sum()),
        }
    text = json.dumps(report, indent=2)
    print(text)
    args.out.write_text(text)
    print(f"[replay] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
