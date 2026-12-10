"""Mô phỏng TRUNG THÀNH tầng trộn cuối, rồi thay bước xếp lại bằng bản toàn cục.

Bản 3 — sửa hai lỗi của bản 1:
  * tầng trộn truyền `[{}, _gl]`, tức **ICEBERG rỗng** — chỉ GLACIER có tác dụng
    (`rerank_multi` lọc `if sc` nên dict rỗng bị bỏ). Bản 1 truyền cả ICE nên sai.
  * phải dùng đúng `chem.score_key` và `_form2` (CalcMolFormula).

Bước 1: tái hiện ô trộn → phải khớp bài thật gần như tuyệt đối (kiểm chứng).
Bước 2: thay `gl_fuse.rerank_multi` (chỉ xáo trong nhóm cùng công thức) bằng
        xếp lại TOÀN CỤC mọi ứng viên — để mô hình phổ dự đoán có quyền đổi
        hạng 1 giữa hai công thức khác nhau. Quét λ.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/tmp/fusemod")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gl_fuse  # noqa: E402
import chem as v4chem  # noqa: E402  (casmi/chem.py từ casmi26-v4b-models)
from sim_rerank import RUN, _z, metric_fusion, metric_identity, _form  # noqa: E402

ALPHA, KRR = 0.6, 3.0
ICE_LAM, GL_LAM = 1.0, 1.0
LAMS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]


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
    real = dict(zip(final.molecule_id, final.smiles))

    rows = []
    top1_same = 0
    n_tot = 0
    for r in final.itertuples(index=False):
        mid = r.molecule_id
        w = want.get(mid)
        if w is None:
            continue
        first = [s for s in pref.get(mid, []) if s and s != "CCO"]
        e2 = (eng.get(mid) or {}).get("smiles") or []
        if not first or not e2:
            continue
        cands, scores = metric_fusion(first, e2, metric_identity, alpha=ALPHA, offset=KRR)
        keys = [v4chem.score_key(s) or s for s in cands]
        forms = [_form(s) for s in cands]
        i_s = ice.get(mid) or {}
        g_s = gl.get(mid) or {}

        # --- A: đúng như ô trộn: rerank_multi với [{}, gl] (ICEBERG rỗng) ---
        oA = list(range(len(cands)))
        if i_s and g_s:
            oA = gl_fuse.rerank_multi(cands, keys, scores, forms, [{}, g_s],
                                       [ICE_LAM, GL_LAM], top_n=len(cands))
        listA = [cands[i] for i in oA]

        # --- B: xếp lại toàn cục, quét λ (chỉ GLACIER, giữ nguyên tín hiệu của pipeline) ---
        res = {"A": rr_of(listA[:25], w)}
        zr = _z(scores)
        gvals = [gl_fuse._clean(g_s.get(s)) for s in cands]
        zg = _z(gvals)
        for lam in LAMS:
            fused = [a + lam * b for a, b in zip(zr, zg)]
            order = sorted(range(len(cands)), key=lambda i: (-fused[i], i))
            res[f"B{lam}"] = rr_of([cands[i] for i in order][:25], w)
        # --- C: toàn cục + thêm ICEBERG (cơ chế khác: bật kênh đang tắt) ---
        ivals = [gl_fuse._clean(i_s.get(s)) for s in cands]
        zi = _z(ivals)
        for lam in LAMS:
            fused = [a + 1.0 * b + lam * c for a, b, c in zip(zr, zi, zg)]
            order = sorted(range(len(cands)), key=lambda i: (-fused[i], i))
            res[f"C{lam}"] = rr_of([cands[i] for i in order][:25], w)

        # kiểm chứng: hạng 1 của A có khớp bài thật không
        act = (real.get(mid) or "").split(";")
        t1 = metric_identity(act[0])[0] if act and act[0] else None
        a1 = metric_identity(listA[0])[0] if listA else None
        n_tot += 1
        top1_same += int(a1 == t1)
        rows.append((grp.get(mid, "?"), res))

    print(f"phân tử: {len(rows)}")
    print(f"KIỂM CHỨNG (tái hiện ô trộn): hạng 1 khớp bài thật ở {top1_same}/{n_tot} "
          f"({top1_same/max(n_tot,1):.1%})")
    keys = list(rows[0][1])
    base = np.array([d["A"] for _, d in rows])
    rng = np.random.default_rng(0)
    n = len(base)
    print(f"\n{'biến thể':8s} {'MRR':>8s} {'hiệu':>9s} {'95% CI':>20s} {'P(>0)':>7s}")
    for k in keys:
        v = np.array([d[k] for _, d in rows])
        d = v - base
        boots = d[rng.integers(0, n, size=(5000, n))].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        tag = "  <= ô trộn hiện tại" if k == "A" else ""
        print(f"{k:8s} {v.mean():8.4f} {d.mean():+9.4f}   [{lo:+.4f}, {hi:+.4f}] {(boots>0).mean():7.3f}{tag}")

    print("\n--- theo nhóm ---")
    for g in ("FULL", "PART"):
        sub = [(gg, d) for gg, d in rows if gg == g]
        b = np.array([d["A"] for _, d in sub])
        parts = [f"{g:5s} n={len(sub):3d} A={b.mean():.4f}"]
        for k in keys:
            if k == "A":
                continue
            v = np.array([d[k] for _, d in sub])
            parts.append(f"{k}={v.mean():.4f}")
        print("  " + "  ".join(parts))


if __name__ == "__main__":
    main()
