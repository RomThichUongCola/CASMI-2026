"""Scorer v0 (luật, không học): mức giải thích phổ bằng các mảnh 1-2 cắt liên kết.

Với mỗi ứng viên cùng công thức:
  - sinh mảnh bằng cách cắt 1 hoặc 2 liên kết vòng-ngoài,
  - tính khối lượng chính xác từng mảnh, đổi sang ion theo phân cực ([F+H]+ / [F-H]-),
  - khớp với đỉnh phổ trong 10 ppm,
  - điểm = 0,7 * phần cường độ được giải thích + 0,3 * phần đỉnh được giải thích.

Đo: top-1 và MRR@25 của đáp án thật so với các đồng phân cùng công thức.
"""
from __future__ import annotations

import argparse
import itertools
import pickle
import time
from functools import lru_cache

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

PROTON = 1.007276466


@lru_cache(maxsize=200000)
def fragment_masses(smi: str, max_cuts: int = 2):
    """Khối lượng chính xác của các mảnh sinh bởi <= max_cuts liên kết vòng-ngoài."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    bonds = [b.GetIdx() for b in mol.GetBonds()
             if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE]
    out = {Descriptors.ExactMolWt(mol)}
    for k in (1, 2):
        if k > max_cuts:
            break
        for combo in itertools.combinations(bonds, k):
            try:
                b2 = Chem.RWMol(mol)
                for idx in sorted(combo, reverse=True):
                    bond = mol.GetBondWithIdx(idx)
                    b2.RemoveBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
                frags = Chem.GetMolFrags(b2, asMols=True, sanitizeFrags=False)
                for f in frags:
                    if f.GetNumAtoms() < 2:
                        continue
                    try:
                        m = Descriptors.ExactMolWt(f)
                    except Exception:
                        continue
                    if m > 0:
                        out.add(round(m, 4))
            except Exception:
                continue
    return tuple(sorted(out))


def score_candidate(masses, spectra, tol_ppm=10.0, mass_floor=50.0):
    if masses is None or not len(masses):
        return -1.0
    arr = np.asarray(masses, dtype=np.float64)
    arr = arr[arr >= mass_floor]
    if not len(arr):
        return -1.0
    best = -1.0
    for sp in spectra:
        mz = sp["mz"]; it = sp["it"]
        if not len(mz):
            continue
        if len(mz) != len(it):
            continue
        ion = arr + (PROTON if sp["mode"] > 0 else -PROTON)
        ion = ion[ion > 0]
        if not len(ion):
            continue
        # khớp trong 10 ppm
        idx = np.searchsorted(ion, mz * (1 - tol_ppm * 1e-6), "left")
        hit = np.zeros(len(mz), bool)
        for i, m in enumerate(mz):
            lo = idx[i]
            hi = np.searchsorted(ion, m * (1 + tol_ppm * 1e-6), "right")
            if hi > lo:
                hit[i] = True
        tot = it.sum()
        if tot <= 0:
            continue
        expl = float(it[hit].sum() / tot) if hit.any() else 0.0
        frac = float(hit.mean())
        s = 0.7 * expl + 0.3 * frac
        if s > best:
            best = s
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="/tmp/rr_eval.pkl")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--max-cuts", type=int, default=2)
    ap.add_argument("--out", default="/tmp/rr_v0.json")
    a = ap.parse_args()

    cases = pickle.load(open(a.eval, "rb"))
    if a.n:
        cases = cases[:a.n]
    ranks = []; mrr = 0.0; n = 0; t0 = time.time(); miss = 0
    for ci, case in enumerate(cases):
        truth = case["key"]
        keys = [c[1] for c in case["cands"]]
        if truth not in keys:
            miss += 1
            continue
        scores = []
        for smi, key, _ in case["cands"]:
            masses = fragment_masses(smi, a.max_cuts)
            scores.append(score_candidate(masses, case["spectra"]))
        order = np.argsort(-np.asarray(scores), kind="stable")
        r = int(np.where(order == keys.index(truth))[0][0]) + 1
        ranks.append(r)
        mrr += 1.0 / r
        n += 1
        if (ci + 1) % 20 == 0:
            print(f"[v0] {ci+1}/{len(cases)} | top1 {np.mean([x==1 for x in ranks]):.3f} | "
                  f"MRR {mrr/n:.3f} | {time.time()-t0:.0f}s", flush=True)

    ranks = np.asarray(ranks)
    print("\n=== SCORER v0 (manh cau truc) ===")
    print(f"  case: {n} (thieu dap an: {miss})")
    print(f"  top-1  : {(ranks == 1).mean():.3f}")
    print(f"  top-3  : {(ranks <= 3).mean():.3f}")
    print(f"  MRR@25 : {mrr/n:.3f}")
    print(f"  hang trung vi: {int(np.median(ranks))}")
    import json
    json.dump(dict(n=int(n), miss=int(miss), top1=float((ranks == 1).mean()),
                   top3=float((ranks <= 3).mean()), mrr=float(mrr / n),
                   median_rank=float(np.median(ranks))), open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
