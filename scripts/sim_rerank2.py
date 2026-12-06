"""Mô phỏng xếp lại hạng-1 trên danh sách CUỐI — đúng như overlay sẽ triển khai.

Khác `sim_rerank.py`: ở đây ta lấy chính danh sách cuối của bài thật
(`submission.csv`) và chỉ XẾP LẠI nó, nên mọi overlay khác của pipeline (frag-gap,
E2R2, v.v.) được giữ nguyên. Điểm RRF của mỗi ứng viên được tính lại từ
`prefusion` + `engine2` (cùng công thức ô 30).

Cơ chế đang thử: mô hình phổ dự đoán (GLACIER) hiện chỉ xáo trong nhóm ứng viên
CÙNG CÔNG THỨC (xem `gl_fuse.rerank_multi`). Ở đây ta áp nó TOÀN CỤC để nó có
quyền đổi hạng 1 giữa hai công thức khác nhau.

Biến thể:
  V0  danh sách cuối nguyên trạng (mốc)
  V1  xếp lại toàn cục, chỉ GLACIER, quét λ
  V2  xếp lại toàn cục, GLACIER + ICEBERG (λ_ice cố định 1.0), quét λ_gl
  V3  xếp lại trong nhóm cùng công thức (ngữ nghĩa hiện tại) trên danh sách cuối
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_rerank import (  # noqa: E402
    ALPHA, KRR, RUN, _z, gl_fuse, metric_fusion, metric_identity, _form,
)

LAMS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def rrf_score(smiles, pref_list, eng_list):
    """Điểm RRF của một ứng viên: vị trí trong prefusion và trong engine-2."""
    s = 0.0
    for lst, w in ((pref_list, 1.0), (eng_list, ALPHA)):
        for i, x in enumerate(lst, 1):
            if x == smiles:
                s += w / (KRR + i)
                break
    return s


def main() -> None:
    pref = json.load(open(RUN / "e004_candidate_inputs.json"))["prefusion"]
    eng = json.load(open(RUN / "eng_lists.json"))
    ice = json.load(open(RUN / "ice_work/ice_out.json"))
    gl = json.load(open(RUN / "gl_work/gl_out.json"))
    final = pd.read_csv(RUN / "submission.csv", dtype=str, keep_default_na=False)
    truth = pd.read_csv("holdout/truth.csv")
    want = dict(zip(truth.molecule_id, truth.inchikey14))
    grp = dict(zip(truth.molecule_id, truth.group))

    per = []          # (grp, rr_base, {variant: rr})
    for r in final.itertuples(index=False):
        mid = r.molecule_id
        w = want.get(mid)
        if w is None:
            continue
        toks = [t for t in str(r.smiles).split(";") if t and t != "CCO"]
        if not toks:
            continue
        p = pref.get(mid) or []
        e = (eng.get(mid) or {}).get("smiles") or []
        i_s = ice.get(mid) or {}
        g_s = gl.get(mid) or {}

        rrf = [rrf_score(t, p, e) for t in toks]
        gvals = [gl_fuse._clean(g_s.get(t)) for t in toks]
        ivals = [gl_fuse._clean(i_s.get(t)) for t in toks]
        forms = [_form(t) for t in toks]

        def rr(order):
            for i, t in enumerate(order, 1):
                if metric_identity(t) and metric_identity(t)[0] == w:
                    return 1.0 / i
            return 0.0

        res = {"V0": rr(toks)}
        # V1: toàn cục, chỉ GLACIER
        for lam in LAMS:
            zr = _z(rrf)
            zg = _z(gvals)
            fused = [a + lam * b for a, b in zip(zr, zg)]
            order = sorted(range(len(toks)), key=lambda i: (-fused[i], i))
            res[f"V1_gl{lam}"] = rr([toks[i] for i in order])
        # V2: toàn cục, GLACIER + ICEBERG
        for lam in LAMS:
            zr = _z(rrf)
            fused = [a + 1.0 * b for a, b in zip(zr, _z(ivals))]
            fused = [a + lam * b for a, b in zip(fused, _z(gvals))]
            order = sorted(range(len(toks)), key=lambda i: (-fused[i], i))
            res[f"V2_gl{lam}"] = rr([toks[i] for i in order])
        # V3: trong nhóm cùng công thức (ngữ nghĩa hiện tại) — dùng điểm RRF làm
        # "điểm ranker" và GL/ICE làm re-scorer
        o3 = gl_fuse.rerank_multi(toks, None, rrf, forms, [g_s], [1.0], top_n=len(toks))
        res["V3_formula"] = rr([toks[i] for i in o3])
        per.append((grp.get(mid, "?"), res))

    keys = list(per[0][1])
    base = np.array([d["V0"] for _, d in per])
    print(f"phân tử: {len(per)}")
    print(f"{'biến thể':14s} {'MRR':>8s} {'hiệu':>9s} {'95% CI':>20s} {'P(>0)':>7s}")
    rng = np.random.default_rng(0)
    n = len(base)
    for k in keys:
        v = np.array([d[k] for _, d in per])
        d = v - base
        boots = d[rng.integers(0, n, size=(5000, n))].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        mark = "  <= MỐC" if k == "V0" else ""
        print(f"{k:14s} {v.mean():8.4f} {d.mean():+9.4f}   [{lo:+.4f}, {hi:+.4f}] {(boots>0).mean():7.3f}{mark}")

    print("\n--- theo nhóm (chỉ biến thể đáng chú ý) ---")
    for g in ("FULL", "PART"):
        sub = [(gg, d) for gg, d in per if gg == g]
        b = np.array([d["V0"] for _, d in sub])
        line = [f"{g:5s} n={len(sub):3d} V0={b.mean():.4f}"]
        for k in keys:
            if k == "V0":
                continue
            v = np.array([d[k] for _, d in sub])
            if abs(v.mean() - b.mean()) > 0.002:
                line.append(f"{k}={v.mean():.4f}")
        print("  " + "  ".join(line))


if __name__ == "__main__":
    main()
