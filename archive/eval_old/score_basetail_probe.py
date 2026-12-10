"""Chấm basetail_probe.json + submission.csv trên holdout theo từng tầng.

Dùng: uv run python -I scripts/score_basetail_probe.py <thu_muc_output>
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_cache: dict[str, str | None] = {}


def k14(s: str) -> str | None:
    if s in _cache:
        return _cache[s]
    v = None
    m = Chem.MolFromSmiles(s)
    if m is not None:
        try:
            Chem.RemoveStereochemistry(m)
            ik = Chem.MolToInchiKey(m)
            v = ik[:14] if ik else None
        except Exception:
            v = None
    _cache[s] = v
    return v


def score(lists: dict[str, list[str]], truth: dict[str, str], label: str) -> pd.DataFrame:
    rows = []
    for mid, tk in truth.items():
        lst = lists.get(mid) or []
        ks = [k14(x) for x in lst]
        r = ks.index(tk) + 1 if tk in ks else -1
        rows.append(dict(molecule_id=mid, rank=r))
    df = pd.DataFrame(rows)
    n = len(df)
    mrr = float(np.mean([1 / r if r > 0 else 0.0 for r in df["rank"]]))
    t1 = float((df["rank"] == 1).mean())
    cov = float((df["rank"] > 0).mean())
    print(f"{label:22s} n={n} MRR={mrr:.4f} top1={t1:.3f} cov@25={cov:.3f}")
    return df.assign(layer=label)


def main() -> None:
    out = sys.argv[1]
    probe = json.load(open(os.path.join(out, "basetail_probe.json")))
    tr = pd.read_csv(os.path.join(ROOT, "holdout", "truth.csv"), dtype=str)
    truth = dict(zip(tr.molecule_id, tr.inchikey14))
    grp = dict(zip(tr.molecule_id, tr.group))

    sub = pd.read_csv(os.path.join(out, "submission.csv"), dtype=str, keep_default_na=False)
    final = {r.molecule_id: [x for x in str(r.smiles).split(";") if x] for r in sub.itertuples(index=False)}

    frames = [score(probe["base_tail"], truth, "base_tail (engine tho)")]
    if probe.get("prefusion"):
        frames.append(score(probe["prefusion"], truth, "prefusion (=submission)"))
    frames.append(score(final, truth, "submission cuoi"))
    allf = pd.concat(frames)

    print("\ntheo nhom:")
    for g in sorted(set(grp.values())):
        ids = [m for m in truth if grp[m] == g]
        for lab in allf.layer.unique():
            d = allf[(allf.layer == lab) & (allf.molecule_id.isin(ids))]
            mrr = float(np.mean([1 / r if r > 0 else 0.0 for r in d["rank"]]))
            print(f"  {g:5s} {lab:22s} MRR={mrr:.4f} top1={float((d["rank"]==1).mean()):.3f}")

    # dong thuan giua cac tang
    piv = allf.pivot(index="molecule_id", columns="layer", values="rank")
    cols = list(piv.columns)
    print("\ncheo (hang 1):")
    for a in cols:
        for b in cols:
            if a < b:
                ca = piv[a] == 1
                cb = piv[b] == 1
                print(f"  {a:22s} vs {b:22s}: cung dung {int((ca&cb).sum()):3d} | "
                      f"chi {a[:12]} {int((ca&~cb).sum()):3d} | chi {b[:12]} {int((cb&~ca).sum()):3d}")
    allf.to_csv(os.path.join(ROOT, "artifacts", "basetail_holdout_ranks.csv"), index=False)


if __name__ == "__main__":
    main()
