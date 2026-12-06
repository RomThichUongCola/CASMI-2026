"""Quét ngưỡng phá hòa 1<->2 trên bảng holdout bền, kèm kiểm tra chống tự lừa.

Cảnh báo phương pháp: đây là CHỌN NGƯỠNG TRÊN CHÍNH DỮ LIỆU ĐO, nên con số tốt
nhất gần như chắc chắn lạc quan. Vì thế script in kèm:
  * khoảng tin cậy bootstrap của từng ngưỡng;
  * kiểm tra nửa-đôi: chọn ngưỡng tốt nhất trên nửa A rồi xem nó xếp thứ mấy trên
    nửa B — nếu hạng nhảy loạn thì "ngưỡng tốt nhất" chỉ là nhiễu;
  * đếm sửa/phá, và tách FULL/PART (phá chỉ xảy ra ở PART).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
RUN = REPO / "artifacts/holdout_runs/apexfull-ds-pub-tb"
RNG = np.random.default_rng(0)


def sc(r):
    r = np.asarray(r, float)
    return np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)


def mrr(r):
    return float(sc(r).mean())


def boot(a, b, n=4000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = RNG.integers(0, len(a), (n, len(a)))
    d = sc(b[idx]).mean(1) - sc(a[idx]).mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d > 0).mean())


def apply_gate(df, D, G):
    fire = (df.d_rrf < D) & (df.d_gl > G)
    new = df.rank_base.to_numpy().copy()
    new = np.where(fire & (df.rank_base == 2), 1, new)
    new = np.where(fire & (df.rank_base == 1), 2, new)
    return fire.to_numpy(), new


def main() -> None:
    df = pd.read_csv(RUN / "tiebreak_table.csv", dtype={"molecule_id": str})
    df["d_rrf"] = df.d_rrf.fillna(99.0)
    df["d_gl"] = df.d_gl.fillna(-99.0)
    base = mrr(df.rank_base)
    print(f"n={len(df)}  MRR gốc={base:.4f}  (hạng1 đúng {int((df.rank_base==1).sum())}, "
          f"hạng2 {int((df.rank_base==2).sum())})\n")

    DS = [0.5, 1.0, 1.5, 2.0, 3.0, 99.0]
    GS = [-99.0, -0.5, -0.25, 0.0, 0.1, 0.25, 0.35, 0.5]
    rows = []
    for D in DS:
        for G in GS:
            fire, new = apply_gate(df, D, G)
            m = mrr(new)
            fix = int((fire & (df.rank_base == 2)).sum())
            brk = int((fire & (df.rank_base == 1)).sum())
            lo, hi, p = boot(df.rank_base, new)
            rows.append(dict(D=D, G=G, mrrm=m, delta=m - base, fix=fix, brk=brk,
                             fired=int(fire.sum()), lo=lo, hi=hi, pgt0=p))
    res = pd.DataFrame(rows)
    print("--- quét D x G (delta MRR) ---")
    piv = res.pivot(index="D", columns="G", values="delta")
    print(piv.round(4).to_string())
    print("\n--- 8 cấu hình tốt nhất ---")
    top = res.sort_values("delta", ascending=False).head(8)
    for _, r in top.iterrows():
        print(f"  D={r.D:5.2f} G={r.G:6.2f}  MRR {r.mrrm:.4f} ({r.delta:+.4f}) "
              f"CI[{r.lo:+.4f},{r.hi:+.4f}] P={r.pgt0:.3f} sửa={r.fix:2.0f} phá={r.brk:2.0f} "
              f"bắn={r.fired:2.0f}")

    # ---- kiểm tra nửa đôi ----
    print("\n--- kiểm tra nửa đôi (chống chọn ngưỡng trên nhiễu) ---")
    rng = np.random.default_rng(7)
    hits, ranks = 0, []
    for _ in range(200):
        perm = rng.permutation(len(df))
        a, b = df.iloc[perm[:200]], df.iloc[perm[200:]]
        best, bestd = None, -9
        for D in DS:
            for G in GS:
                _, na = apply_gate(a, D, G)
                d = mrr(na) - mrr(a.rank_base)
                if d > bestd:
                    bestd, best = d, (D, G)
        # xếp hạng của cấu hình đó trên nửa B
        scores = []
        for D in DS:
            for G in GS:
                _, nb = apply_gate(b, D, G)
                scores.append(((D, G), mrr(nb) - mrr(b.rank_base)))
        order = sorted(scores, key=lambda kv: -kv[1])
        pos = [k for k, _ in order].index(best)
        ranks.append(pos)
        hits += pos < 8
    print(f"  top-1 của nửa A nằm trong top-8 của nửa B: {hits}/200 lần "
          f"({hits/2:.0f}%) | hạng trung vị {int(np.median(ranks))+1}/{len(DS)*len(GS)}")

    # ---- theo nhóm cho cấu hình đang chờ nộp và cấu hình tốt nhất ----
    print("\n--- theo nhóm ---")
    for label, D, G in [("đang chờ nộp (D=2,G=0.25)", 2.0, 0.25),
                        ("tốt nhất (D=2,G=0)", 2.0, 0.0),
                        ("dè (D=2,G=0.5)", 2.0, 0.5)]:
        fire, new = apply_gate(df, D, G)
        df2 = df.assign(rank_new=new)
        parts = [f"{label:26s} tổng {mrr(new):.4f} ({mrr(new)-base:+.4f})"]
        for g, s in df2.groupby("group"):
            f2 = fire[df2.index.isin(s.index)]
            parts.append(f"{g} {mrr(s.rank_new):.4f} "
                         f"(sửa {int((f2&(s.rank_base==2)).sum())} "
                         f"phá {int((f2&(s.rank_base==1)).sum())})")
        print("  " + " | ".join(parts))


if __name__ == "__main__":
    main()
