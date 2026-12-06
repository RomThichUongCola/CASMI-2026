"""Trích đặc trưng cho reranker cùng công thức.

Mỗi (ca, ứng viên) -> một dòng đặc trưng:
  - mức giải thích phổ bằng mảnh (intensity / số đỉnh / kết hợp), max và mean qua các phổ
  - mảnh BÙ: nếu thấy mảnh A (một phía của lát cắt) thì phía B = M + 2H - A có được thấy không
  - MẤT TRUNG TÍNH: precursor - mảnh có được thấy không
  - đặc trưng cấu trúc/độ phổ biến của ứng viên
Đầu ra: /tmp/rr_feats.parquet (case, key, truth, các cột f_*).
"""
from __future__ import annotations

import argparse
import itertools
import pickle
import time
from functools import lru_cache

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")
PROTON = 1.007276466


@lru_cache(maxsize=400000)
def frag_info(smi: str):
    """(khối lượng mảnh, khối lượng phân tử, số mảnh, số vòng) — cache theo SMILES."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    bonds = [b.GetIdx() for b in mol.GetBonds()
             if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE]
    ms = {Descriptors.ExactMolWt(mol)}
    pairs = []
    for k in (1, 2):
        for combo in itertools.combinations(bonds, k):
            try:
                b2 = Chem.RWMol(mol)
                for idx in sorted(combo, reverse=True):
                    bd = mol.GetBondWithIdx(idx)
                    b2.RemoveBond(bd.GetBeginAtomIdx(), bd.GetEndAtomIdx())
                frs = Chem.GetMolFrags(b2, asMols=True, sanitizeFrags=False)
                fm = []
                for f in frs:
                    if f.GetNumAtoms() < 2:
                        continue
                    try:
                        m = Descriptors.ExactMolWt(f)
                    except Exception:
                        continue
                    if m > 0:
                        fm.append(m)
                        ms.add(round(m, 4))
                if k == 1 and len(fm) == 2:
                    pairs.append((round(fm[0], 4), round(fm[1], 4)))
            except Exception:
                continue
    return (tuple(sorted(ms)), float(Descriptors.ExactMolWt(mol)), len(ms), mol.GetRingInfo().NumRings(), tuple(pairs))


def match_flags(ion_sorted, peaks, ppm):
    lo = np.searchsorted(ion_sorted, peaks * (1 - ppm * 1e-6), "left")
    hi = np.searchsorted(ion_sorted, peaks * (1 + ppm * 1e-6), "right")
    return hi > lo


def features_for(masses, pairs, mol_mass, spectra, ppm=10.0):
    arr = np.asarray(masses, np.float64)
    arr = arr[arr >= 40.0]
    out = dict(f_expl_max=0.0, f_expl_mean=0.0, f_frac_max=0.0, f_frac_mean=0.0,
               f_nmatch_max=0.0, f_comb_max=0.0, f_comb_mean=0.0,
               f_comp_max=0.0, f_comp_mean=0.0, f_loss_max=0.0, f_loss_mean=0.0,
               f_nfrag=float(len(arr)), f_npair=float(len(pairs)))
    if not len(arr):
        return out
    ex, fr, nm, cb, cp, ls = [], [], [], [], [], []
    for sp in spectra:
        mz, it = sp["mz"], sp["it"]
        tot = it.sum() if len(it) else 0.0
        if len(mz) != len(it):
            continue
        if not len(mz) or tot <= 0:
            continue
        sign = PROTON if sp["mode"] > 0 else -PROTON
        ion = np.sort(arr + sign)
        ion = ion[ion > 0]
        if not len(ion):
            continue
        hit = match_flags(ion, mz, ppm)
        expl = float(it[hit].sum() / tot) if hit.any() else 0.0
        frac = float(hit.mean())
        ex.append(expl); fr.append(frac); nm.append(float(hit.sum()))
        cb.append(0.7 * expl + 0.3 * frac)
        # mảnh bù: phía còn lại của lát cắt
        if pairs and hit.any():
            comp = 0; seen = 0
            for a, b in pairs:
                for x, y in ((a, b), (b, a)):
                    xion = x + sign
                    yion = y + sign
                    if match_flags(np.sort(np.array([xion])), mz, ppm).any():
                        seen += 1
                        if match_flags(np.sort(np.array([yion])), mz, ppm).any():
                            comp += 1
            cp.append(comp / seen if seen else 0.0)
        else:
            cp.append(0.0)
        # mất trung tính từ precursor
        prec = sp["prec"] + sign
        if len(mz):
            losses = np.sort(prec - mz)
            lhit = match_flags(np.sort(arr), losses, ppm * 10)  # 100 ppm cho mất trung tính
            ls.append(float(it[lhit].sum() / tot) if lhit.any() else 0.0)
        else:
            ls.append(0.0)
    if ex:
        out.update(f_expl_max=max(ex), f_expl_mean=float(np.mean(ex)),
                   f_frac_max=max(fr), f_frac_mean=float(np.mean(fr)),
                   f_nmatch_max=max(nm), f_comb_max=max(cb), f_comb_mean=float(np.mean(cb)),
                   f_comp_max=max(cp), f_comp_mean=float(np.mean(cp)),
                   f_loss_max=max(ls), f_loss_mean=float(np.mean(ls)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="/tmp/rr_eval3k.pkl")
    ap.add_argument("--out", default="/tmp/rr_feats.parquet")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    cases = pickle.load(open(a.eval, "rb"))
    if a.limit:
        cases = cases[:a.limit]
    rows = []
    t0 = time.time()
    for ci, case in enumerate(cases):
        truth = case["key"]
        for smi, key, nsp in case["cands"]:
            inf = frag_info(smi)
            if inf is None:
                continue
            masses, mol_mass, nfrag, nring, pairs = inf
            feats = features_for(masses, pairs, mol_mass, case["spectra"])
            feats.update(case=ci, key=key, truth=int(key == truth),
                         f_log_nsp=float(np.log1p(nsp)), f_nring=float(nring))
            rows.append(feats)
        if (ci + 1) % 200 == 0:
            print(f"[feat] {ci+1}/{len(cases)} {time.time()-t0:.0f}s rows={len(rows)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(a.out, index=False)
    print(f"[feat] {len(df):,} dong, {len(cases)} ca, {time.time()-t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
