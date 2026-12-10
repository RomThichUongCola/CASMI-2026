"""Chấm điểm GLACIER toàn cục trên 248 ca Class-2 và quét hệ số trộn.

Dùng: uv run python -I scripts/score_glall_probe.py <thu_muc_output>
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


def truth248() -> dict[str, str]:
    pc = pd.read_csv(os.path.join(ROOT, "artifacts", "pubchem_cov", "pubchem_coverage_rows.csv"))
    pc["found"] = pc.found.astype(str).str.lower().isin(("true", "1"))
    d = pd.read_parquet(os.path.join(ROOT, "artifacts", "validation_external.parquet")).drop_duplicates("key14")
    d = d[d.key14.astype(str).isin(set(pc.loc[pc.found, "key14"].astype(str)))].reset_index(drop=True)
    return {f"c2p{i:03d}": str(r.key14) for i, r in enumerate(d.itertuples(index=False))}


_c: dict[str, str | None] = {}


def k14(s: str):
    if s in _c:
        return _c[s]
    m = Chem.MolFromSmiles(s)
    v = None
    if m is not None:
        try:
            Chem.RemoveStereochemistry(m)
            ik = Chem.MolToInchiKey(m)
            v = ik[:14] if ik else None
        except Exception:
            v = None
    _c[s] = v
    return v


def main() -> None:
    out = sys.argv[1]
    tr = truth248()
    sub = pd.read_csv(os.path.join(out, "submission.csv"), dtype=str, keep_default_na=False)
    cands = {str(r.molecule_id): [x for x in str(r.smiles).split(";") if x][:25]
             for r in sub.itertuples(index=False)}
    gl = json.load(open(os.path.join(out, "glall_scores.json")))
    print(f"GLACIER phu {len(gl)}/{len(cands)} phan tu")

    def ev(name, order_fn):
        rr, t1, cov = [], 0, 0
        for mid, tk in tr.items():
            # order_fn tra SMILES; phai doi sang key14 truoc khi so
            lst = [k14(x) for x in order_fn(mid)]
            if tk in lst:
                r = lst.index(tk) + 1
                rr.append(1 / r); cov += 1; t1 += (r == 1)
            else:
                rr.append(0.0)
        n = len(tr)
        print(f"{name:34s} MRR={np.mean(rr):.4f} top1={t1/n:.3f} cov25={cov/n:.3f}")

    def gs(mid):
        d = gl.get(mid) or {}
        return {s: float(v) for s, v in d.items() if np.isfinite(float(v))}

    ev("hien tai (khong doi)", lambda m: cands[m])
    ev("GLACIER thuan (diem cao truoc)", lambda m: sorted(
        cands[m], key=lambda s: -gs(m).get(s, -9e9)) if gs(m) else cands[m])

    # RRF giua thu hang hien tai va thu hang GLACIER, quet w cua GLACIER
    for w in (0.1, 0.2, 0.3, 0.5, 0.7):
        def fn(m, w=w):
            g = gs(m)
            if not g:
                return cands[m]
            gl_sorted = sorted(cands[m], key=lambda s: -g.get(s, -9e9))
            gl_rank = {s: i + 1 for i, s in enumerate(gl_sorted)}
            sc = {s: (1.0 - w) / (60 + i + 1) + w / (60 + gl_rank.get(s, 99))
                  for i, s in enumerate(cands[m])}
            return sorted(cands[m], key=lambda s: -sc[s])
        ev(f"RRF w_glacier={w}", fn)

    # chi xet nhom loi isobar: co sua duoc hang 1 khong?
    an = pd.read_csv(os.path.join(ROOT, "artifacts", "c2proxy_rank_analysis.csv"), dtype={"mid": str}).rename(columns={"rank": "rk"})
    iso = set(an[(an.rk != 1) & (an.f1 != an.tf)].mid)
    base = lam = 0
    for mid in iso:
        tk = tr[mid]
        ks = [k14(x) for x in cands[mid]]
        if ks and ks[0] == tk:
            base += 1
    for mid in iso:
        g = gs(mid)
        if not g:
            continue
        srt = sorted(cands[mid], key=lambda s: -g.get(s, -9e9))
        ks = [k14(x) for x in srt]
        if ks and ks[0] == tr[mid]:
            lam += 1
    print(f"\nnhom loi isobar ({len(iso)} ca): top1 hien tai {base} -> GLACIER thuan {lam}")


if __name__ == "__main__":
    main()
