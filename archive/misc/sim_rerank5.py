"""Quét tỉ mỉ cơ chế "phá hòa hạng 1 bằng hạng 2".

Cơ chế: với mỗi phân tử, xét hai ứng viên đầu danh sách cuối.
  * điều kiện 1 (độ chắc của tín hiệu gốc): z(RRF) hạng1 − z(RRF) hạng2 < d
  * điều kiện 2 (tiếng nói của mô hình phổ dự đoán): z(GL) hạng2 − z(GL) hạng1 > g
Nếu cả hai đúng ⇒ ĐỔI chỗ hạng 1 và hạng 2.

Báo cáo thêm: tần suất kích hoạt, số phân tử tăng/giảm điểm. Mục tiêu là tìm ngưỡng
vừa có hiệu quả vừa "dè" — vì trên tập ẩn thật, tín hiệu gốc YẾU HƠN rig, nên một
ngưỡng quá rộng sẽ giao quyền quyết định cho GLACIER quá nhiều.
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
DS = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 99.0]
GS = [0.0, 0.25, 0.5, 1.0]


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
        if len(toks) < 2:
            continue
        first = [s for s in pref.get(mid, []) if s and s != "CCO"]
        e2 = (eng.get(mid) or {}).get("smiles") or []
        sc_by_ident = {}
        if first and e2:
            res = metric_fusion(first, e2, metric_identity, alpha=ALPHA, offset=KRR)
            for s, sc in zip(res[0], res[1]):
                ident = metric_identity(s)
                if ident is not None:
                    sc_by_ident[ident] = max(sc_by_ident.get(ident, -1e18), sc)
        idents = [metric_identity(t) for t in toks]
        rrf = [sc_by_ident.get(i, 0.0) if i is not None else 0.0 for i in idents]
        g = gl.get(mid) or {}
        gv = [_clean(g.get(t)) for t in toks]
        zr, zg = _z(rrf), _z(gv)
        d_rrf = zr[0] - zr[1]
        d_gl = zg[1] - zg[0]

        res = {"V0": rr_of(toks, w)}
        for d in DS:
            for gg in GS:
                new = list(toks)
                fired = False
                if d_rrf < d and d_gl > gg:
                    new[0], new[1] = toks[1], toks[0]
                    fired = True
                res[f"S{d}_{gg}"] = rr_of(new, w)
                res[f"F{d}_{gg}"] = 1.0 if fired else 0.0
        rows.append((grp.get(mid, "?"), res))

    keys = [k for k in rows[0][1] if not k.startswith("F")]
    base = np.array([d["V0"] for _, d in rows])
    rng = np.random.default_rng(0)
    n = len(base)
    print(f"phân tử: {n}   (mốc = danh sách cuối thật, MRR {base.mean():.4f})")
    print(f"{'ngưỡng (d,g)':16s} {'MRR':>8s} {'hiệu':>9s} {'95% CI':>20s} {'P(>0)':>7s} "
          f"{'kích hoạt':>10s} {'tăng':>5s} {'giảm':>5s} {'FULL':>8s} {'PART':>8s}")
    out = []
    for k in keys:
        if k == "V0":
            continue
        d, gg = k[1:].split("_")
        fire_key = f"F{d}_{gg}"
        v = np.array([dd[k] for _, dd in rows])
        dd = v - base
        boots = dd[rng.integers(0, n, size=(5000, n))].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        fired = sum(dd2[fire_key] for _, dd2 in rows)
        up = int((dd > 0).sum())
        dn = int((dd < 0).sum())
        gf = np.array([dd2[k] for gg2, dd2 in rows if gg2 == "FULL"]).mean()
        gp = np.array([dd2[k] for gg2, dd2 in rows if gg2 == "PART"]).mean()
        out.append((dd.mean(), k, v.mean(), lo, hi, (boots > 0).mean(), fired, up, dn, gf, gp))
    out.sort(reverse=True)
    for m, k, mr, lo, hi, p, fired, up, dn, gf, gp in out:
        print(f"{k:16s} {mr:8.4f} {m:+9.4f}   [{lo:+.4f}, {hi:+.4f}] {p:7.3f} "
              f"{fired:10.0f} {up:5d} {dn:5d} {gf:8.4f} {gp:8.4f}")


if __name__ == "__main__":
    main()
