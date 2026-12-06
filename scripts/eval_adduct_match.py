"""Chỉ so với phổ tham chiếu CÙNG adduct và cùng chế độ ion hóa với truy vấn.

Đo được: cùng chất mà khác adduct chỉ cho cosine 0,02-0,06, tức thuần nhiễu.
Ranker hiện tại trộn lẫn các phổ đó vào điểm của ứng viên, nên tự làm nhiễu mình.
"""

from __future__ import annotations
import sys, time
import numpy as np, pandas as pd

sys.path.insert(0, "src")
from casmi.index import SpectrumStore, StructureIndex, ReferenceIndex
from casmi.retrieval import prep_spectrum, cosine
from casmi.splits import sample_test_like_molecules, class1_split

TOL_PPM = 5.0


def main() -> None:
    t0 = time.time()
    store = SpectrumStore.load(); meta = store.meta
    db = StructureIndex.from_meta(meta)
    holds = sample_test_like_molecules(meta, n_molecules=400, seed=0)
    rm, qm = class1_split(meta, holds, frac_ref=0.5, seed=0)
    rm = np.asarray(rm).astype(bool); qm = np.asarray(qm).astype(bool)
    qm &= (meta["instrument_type"] == "timsTOF").to_numpy()
    qm &= meta["neutral_mass"].between(200, 500).to_numpy()
    rr = np.flatnonzero(rm); qr = np.flatnonzero(qm)
    ref = ReferenceIndex(meta.iloc[rr], row_ids=rr)
    # Đánh theo CHỈ SỐ DÒNG TRONG KHO, vì ref.rows() trả về chỉ số đó.
    ref_add = meta["adduct"].to_numpy()
    print(f"tham chiếu {len(rr):,} | truy vấn {len(qr):,} | {time.time()-t0:.0f}s")

    qk = meta["inchikey14"].to_numpy()[qr]
    qmass = meta["neutral_mass"].to_numpy()[qr]
    qadd = meta["adduct"].to_numpy()[qr]
    qmol = pd.factorize(qk)[0]
    qpk = [prep_spectrum(*store.peaks(int(r))) for r in qr]

    per_mol = []
    for mi in range(qmol.max() + 1):
        rows = np.flatnonzero(qmol == mi)
        cand = set()
        for i in rows:
            cand.update(db.keys[db.window(float(qmass[i]), TOL_PPM)].tolist())
        sc = {}
        for k in cand:
            rws = ref.rows(k)
            if not len(rws): continue
            vals, match = [], []
            for j, r in enumerate(rws):
                bm, bi = prep_spectrum(*store.peaks(int(r)))
                best = 0.0
                for i in rows:
                    am, ai = qpk[i]
                    c = cosine(am, ai, bm, bi, tol_da=0.01)
                    if c > best: best = c
                vals.append(best)
                # khớp nếu adduct của phổ tham chiếu trùng adduct của BẤT KỲ
                # phổ truy vấn nào của phân tử này
                match.append(bool(np.isin(ref_add[int(r)], qadd[rows]).any()))
            sc[k] = (np.array(vals), np.array(match, dtype=bool))
        per_mol.append((qk[rows[0]], sc))
        if (mi + 1) % 100 == 0:
            print(f"  {mi+1}/{qmol.max()+1} ({time.time()-t0:.0f}s)", flush=True)

    def mrr(rule):
        out = []
        for truth, sc in per_mol:
            if not sc: out.append(0.0); continue
            scores = {k: rule(v, m) for k, (v, m) in sc.items()}
            scores = {k: s for k, s in scores.items() if np.isfinite(s)}
            if truth not in scores: out.append(0.0); continue
            order = sorted(scores, key=lambda k: -scores[k])
            r = order.index(truth) + 1
            out.append(1.0 / r if r <= 25 else 0.0)
        return float(np.mean(out))

    NEG = -np.inf
    def all_max(v, m): return float(v.max())
    def all_mean(v, m): return float(v.mean())
    def add_max(v, m): return float(v[m].max()) if m.any() else NEG
    def add_mean(v, m): return float(v[m].mean()) if m.any() else NEG

    print(f"\n=== MRR@25: GIỚI HẠN THEO ADDUCT ({time.time()-t0:.0f}s) ===")
    print(f"  {'quy tắc':>34} {'MRR':>8}")
    for name, f in [("max, mọi adduct (hiện tại)", all_max),
                    ("trung bình, mọi adduct", all_mean),
                    ("max, chỉ adduct khớp", add_max),
                    ("trung bình, chỉ adduct khớp", add_mean)]:
        print(f"  {name:>34} {mrr(f):>8.4f}")


if __name__ == "__main__":
    main()
