"""Quét tham số overlay xếp lại hạng-1, trên danh sách CUỐI, với RRF ĐÚNG.

Bốn họ biến thể:
  L<lam>   xếp lại toàn cục: z(RRF) + lam·z(GL)
  S<d><g>  CHỈ đổi hạng 1↔2, và chỉ khi (chênh z-RRF) < d VÀ (chênh z-GL) > g
           — nhắm thẳng vào lỗi ta gặp, giảm tổn hại phụ
  C<lam>   toàn cục + thêm ICEBERG (kênh đang tắt trong notebook)
  MMR      chỉ dùng GLACIER (bỏ RRF) — mốc để biết GLACIER tự nó mạnh tới đâu
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_rerank import RUN, metric_fusion, metric_identity  # noqa: E402

ALPHA, KRR = 0.6, 3.0
LAMS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
SWAPS = [(0.5, 0.5), (1.0, 0.5), (1.0, 1.0), (1.5, 1.0), (2.0, 1.0), (2.0, 0.0)]


def _z(vals):
    ok = [v is not None and isinstance(v, (int, float)) and math.isfinite(v) for v in vals]
    xs = [float(v) for v, o in zip(vals, ok) if o]
    n = len(xs)
    if n < 2:
        return [0.0] * len(vals)
    mu = sum(xs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))
    if sd <= 0:
        return [0.0] * len(vals)
    return [(float(v) - mu) / sd if o else 0.0 for v, o in zip(vals, ok)]


def _clean(v):
    try:
        return float(v) if v is not None and math.isfinite(float(v)) else None
    except (TypeError, ValueError):
        return None


def rr_of(toks, w):
    for i, t in enumerate(toks, 1):
        ident = metric_identity(t)
        if ident and ident[0] == w:
            return 1.0 / i
    return 0.0


def main() -> None:
    pref = json.load(open(RUN / "e004_candidate_inputs.json"))["prefusion"]
    eng = json.load(open(RUN / "eng_lists.json"))
    ice = json.load(open(RUN / "ice_work/ice_out.json"))
    gl = json.load(open(RUN / "gl_work/gl_out.json"))
    final = pd.read_csv(RUN / "submission.csv", dtype=str, keep_default_na=False)
    truth = pd.read_csv("holdout/truth.csv")
    want = dict(zip(truth.molecule_id, truth.inchikey14))
    grp = dict(zip(truth.molecule_id, truth.group))

    rows = []
    for r in final.itertuples(index=False):
        mid = r.molecule_id
        w = want.get(mid)
        if w is None:
            continue
        toks = [t for t in str(r.smiles).split(";") if t and t != "CCO"]
        if not toks:
            continue
        first = [s for s in pref.get(mid, []) if s and s != "CCO"]
        e2 = (eng.get(mid) or {}).get("smiles") or []
        sc_by_ident = {}
        if first and e2:
            res = metric_fusion(first, e2, metric_identity, alpha=ALPHA, offset=KRR)
            cands, scores = res[0], res[1]
            for s, sc in zip(cands, scores):
                ident = metric_identity(s)
                if ident is not None:
                    sc_by_ident[ident] = max(sc_by_ident.get(ident, -1e18), sc)
        idents = [metric_identity(t) for t in toks]
        rrf = [sc_by_ident.get(i, 0.0) if i is not None else 0.0 for i in idents]
        g = gl.get(mid) or {}
        i_s = ice.get(mid) or {}
        gv = [_clean(g.get(t)) for t in toks]
        iv = [_clean(i_s.get(t)) for t in toks]
        zr, zg, zi = _z(rrf), _z(gv), _z(iv)

        res = {"V0": rr_of(toks, w)}
        for lam in LAMS:
            fused = [a + lam * b for a, b in zip(zr, zg)]
            order = sorted(range(len(toks)), key=lambda i: (-fused[i], i))
            res[f"L{lam}"] = rr_of([toks[i] for i in order], w)
            fusedc = [a + 1.0 * b + lam * c for a, b, c in zip(zr, zi, zg)]
            orderc = sorted(range(len(toks)), key=lambda i: (-fusedc[i], i))
            res[f"C{lam}"] = rr_of([toks[i] for i in orderc], w)
        # chỉ GLACIER
        orderm = sorted(range(len(toks)), key=lambda i: (-zg[i], i))
        res["MMR"] = rr_of([toks[i] for i in orderm], w)
        # đổi hạng 1<->2 có điều kiện
        for d, gthr in SWAPS:
            new = list(toks)
            if len(toks) >= 2:
                d_rrf = zr[0] - zr[1]
                d_gl = zg[1] - zg[0]
                if d_rrf < d and d_gl > gthr:
                    new[0], new[1] = toks[1], toks[0]
            res[f"S{d}_{gthr}"] = rr_of(new, w)
        rows.append((grp.get(mid, "?"), res))

    keys = list(rows[0][1])
    base = np.array([d["V0"] for _, d in rows])
    rng = np.random.default_rng(0)
    n = len(base)
    print(f"phân tử: {n}   (mốc = danh sách cuối thật)")
    print(f"{'biến thể':12s} {'MRR':>8s} {'hiệu':>9s} {'95% CI':>20s} {'P(>0)':>7s} "
          f"{'FULL':>8s} {'PART':>8s}")
    for k in keys:
        v = np.array([d[k] for _, d in rows])
        dd = v - base
        boots = dd[rng.integers(0, n, size=(5000, n))].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        gv = {}
        for g in ("FULL", "PART"):
            sub = np.array([d[k] for gg, d in rows if gg == g])
            gv[g] = sub.mean()
        tag = "  <= mốc" if k == "V0" else ""
        print(f"{k:12s} {v.mean():8.4f} {dd.mean():+9.4f}   [{lo:+.4f}, {hi:+.4f}] "
              f"{(boots>0).mean():7.3f} {gv['FULL']:8.4f} {gv['PART']:8.4f}{tag}")


if __name__ == "__main__":
    main()
