"""GLACIER trên rig có bị 'nhớ' phân tử train không?

Rủi ro: 400 phân tử holdout đều LÀ phân tử train ⇒ mô hình phổ dự đoán (và cả
ranker) đã thấy chúng khi huấn luyện. Nếu GLACIER nhớ được phổ của phân tử, thì
điểm của đáp án sẽ tách biệt dứt khoát (gần 1,0) khỏi ứng viên sai — và hiệu ứng
đo được trên rig sẽ không chuyển sang tập ẩn.

Dấu hiệu của nhớ: điểm GLACIER của đáp án ~1,0, phân bố hẹp, và mọi phân tử đều
được "giải quyết" dễ dàng. Dấu hiệu của phân biệt thật: điểm của đáp án chỉ nhỉnh
hơn ứng viên sai một chút, trải rộng, nhiều phân tử không phân biệt được.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_rerank import RUN, metric_identity  # noqa: E402


def main() -> None:
    gl = json.load(open(RUN / "gl_work/gl_out.json"))
    sub = pd.read_csv(RUN / "submission.csv", dtype=str, keep_default_na=False)
    truth = pd.read_csv("holdout/truth.csv")
    want = dict(zip(truth.molecule_id, truth.inchikey14))
    grp = dict(zip(truth.molecule_id, truth.group))

    rows = []
    for r in sub.itertuples(index=False):
        mid = r.molecule_id
        w = want.get(mid)
        g = gl.get(mid) or {}
        if not g or w is None:
            continue
        toks = [t for t in str(r.smiles).split(";") if t]
        ans_smi = [t for t in toks if (metric_identity(t) or (None,))[0] == w]
        if not ans_smi:
            continue
        a = g.get(ans_smi[0])
        if a is None:
            continue
        others = [v for t, v in g.items() if t not in ans_smi and v is not None]
        if not others:
            continue
        rank = next((i for i, t in enumerate(toks, 1) if (metric_identity(t) or (None,))[0] == w), None)
        rows.append(dict(mid=mid, grp=grp.get(mid, "?"), rank=rank,
                         ans=float(a), other_max=float(max(others)),
                         other_med=float(np.median(others)),
                         n_other=len(others),
                         gl_best=1 + sum(1 for v in others if v > a)))
    df = pd.DataFrame(rows)
    print(f"phân tử có điểm GLACIER cho đáp án: {len(df)}")
    print(f"\n{'nhóm':6s} {'n':>4s} {'điểm đáp án (trung vị)':>24s} {'điểm ứng viên sai (max)':>28s} "
          f"{'chênh':>8s} {'GL hạng1=đáp án':>16s}")
    for g, s in df.groupby("grp"):
        ch = s.ans - s.other_max
        top1 = (s.gl_best == 1).mean()
        print(f"{g:6s} {len(s):4d} {s.ans.median():24.3f} {s.other_max.median():28.3f} "
              f"{ch.median():+8.3f} {top1:15.1%}")
    print(f"{'ALL':6s} {len(df):4d} {df.ans.median():24.3f} {df.other_max.median():28.3f} "
          f"{(df.ans-df.other_max).median():+8.3f} {(df.gl_best==1).mean():15.1%}")

    print("\n--- phân bố điểm GLACIER của đáp án (nhớ quá mức ⇒ dồn quanh 1,0) ---")
    for lo, hi in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)]:
        n = int(((df.ans >= lo) & (df.ans < hi)).sum())
        print(f"  [{lo:.1f}, {hi:.1f}): {n:4d} ({n/len(df):5.1%})")

    print("\n--- điểm GLACIER của đáp án vs ứng viên SAI, tách theo hạng của đáp án ---")
    for rk, s in df.groupby("rank"):
        ch = (s.ans - s.other_max)
        print(f"  hạng đáp án = {rk}: n={len(s):3d}  điểm đáp án {s.ans.median():.3f}  "
              f"chênh so với ứng viên sai tốt nhất {ch.median():+.3f}  "
              f"GL đặt đáp án hạng 1: {(s.gl_best==1).mean():.0%}")


if __name__ == "__main__":
    main()
