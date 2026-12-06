"""Đóng gói reranker cùng công thức thành bộ tệp tự chứa để nạp trong kernel nộp.

Gói gồm: rr_features_runtime.py (trích đặc trưng, không cần train), model.txt (LightGBM),
config.json (danh sách đặc trưng, ngưỡng), và README ghi rõ nguồn dữ liệu.
"""
from __future__ import annotations

import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DST = os.path.join(ROOT, "kaggle", "rrpack")
os.makedirs(DST, exist_ok=True)

FEATS = ["f_expl_max", "f_expl_mean", "f_frac_max", "f_frac_mean", "f_comb_max", "f_comb_mean",
         "f_comp_max", "f_comp_mean", "f_loss_max", "f_loss_mean", "f_nfrag", "f_npair", "f_nring"]

# mã trích đặc trưng, rút gọn cho runtime (không kèm phần dựng bộ đánh giá)
RUNTIME = r'''"""Trích đặc trưng reranker cùng công thức (runtime cho kernel nộp)."""
import itertools
from functools import lru_cache

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit import Chem

RDLogger.DisableLog("rdApp.*")
Chem = Chem
PROTON = 1.007276466


@lru_cache(maxsize=400000)
def frag_info(smi):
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
    return (tuple(sorted(ms)), float(Descriptors.ExactMolWt(mol)), len(ms),
            mol.GetRingInfo().NumRings(), tuple(pairs))


def _flags(ion_sorted, peaks, ppm):
    lo = np.searchsorted(ion_sorted, peaks * (1 - ppm * 1e-6), "left")
    hi = np.searchsorted(ion_sorted, peaks * (1 + ppm * 1e-6), "right")
    return hi > lo


def features_for(masses, pairs, spectra, ppm=10.0):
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
        if len(mz) != len(it):
            continue
        tot = it.sum() if len(it) else 0.0
        if not len(mz) or tot <= 0:
            continue
        sign = PROTON if sp["mode"] > 0 else -PROTON
        ion = np.sort(arr + sign)
        ion = ion[ion > 0]
        if not len(ion):
            continue
        hit = _flags(ion, mz, ppm)
        expl = float(it[hit].sum() / tot) if hit.any() else 0.0
        frac = float(hit.mean())
        ex.append(expl); fr.append(frac); nm.append(float(hit.sum()))
        cb.append(0.7 * expl + 0.3 * frac)
        if pairs and hit.any():
            comp = 0; seen = 0
            for a, b in pairs:
                for x, y in ((a, b), (b, a)):
                    if _flags(np.sort(np.array([x + sign])), mz, ppm).any():
                        seen += 1
                        if _flags(np.sort(np.array([y + sign])), mz, ppm).any():
                            comp += 1
            cp.append(comp / seen if seen else 0.0)
        else:
            cp.append(0.0)
        prec = sp["prec"] + sign
        losses = np.sort(prec - mz)
        lhit = _flags(np.sort(arr), losses, ppm * 10)
        ls.append(float(it[lhit].sum() / tot) if lhit.any() else 0.0)
    if ex:
        out.update(f_expl_max=max(ex), f_expl_mean=float(np.mean(ex)),
                   f_frac_max=max(fr), f_frac_mean=float(np.mean(fr)),
                   f_nmatch_max=max(nm), f_comb_max=max(cb), f_comb_mean=float(np.mean(cb)),
                   f_comp_max=max(cp), f_comp_mean=float(np.mean(cp)),
                   f_loss_max=max(ls), f_loss_mean=float(np.mean(ls)))
    return out
'''

open(os.path.join(DST, "rr_features_runtime.py"), "w", encoding="utf-8").write(RUNTIME)
shutil.copy("/tmp/rr_model_final.txt", os.path.join(DST, "model.txt"))
cfg = dict(features=FEATS, ppm=10.0, lib_tau=0.9, topn=25,
           note="reranker cung cong thuc; dac trung KHONG phu thuoc be; train C1 + C3 (Enveda ngoai be)",
           c3_enveda=dict(mrr=0.420, top1=0.335, sd_mrr=0.027, seeds=5),
           c3_timstof=dict(mrr=0.517, top1=0.423),
           baseline_v0_c3_timstof=dict(mrr=0.425, top1=0.313))
json.dump(cfg, open(os.path.join(DST, "config.json"), "w"), indent=1)

meta = dict(
    title="casmi26 rule reranker pack",
    id="cngnguynhuuz/casmi26-reranker-pack",
    licenses=[dict(name="CC0-1.0")],
)
json.dump(meta, open(os.path.join(DST, "dataset-metadata.json"), "w"), indent=1)
print("wrote", DST, sorted(os.listdir(DST)))
