"""Đo overlay offline, TÁCH THEO NHÓM holdout (FULL = Class 2, PART = Class 1).

Câu hỏi: vì sao E2R2 được LB đo là +0,002 mà rig đo là -0,0036?
Trả lời có thể là MIX nhóm, không phải sai lệch phép đo.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "scripts")
from score_holdout import metric_key
from eval_overlay_offline import make_key, e2r2_row


def rr(order, want):
    for i, s in enumerate(order, 1):
        if metric_key(s) == want:
            return 1.0 / i
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="/tmp/hop3")
    ap.add_argument("--truth", default="holdout/truth.csv")
    ap.add_argument("--base", default="submission.csv")
    ap.add_argument("--overlay", default="e2r2")
    ap.add_argument("--n-boot", type=int, default=8000)
    a = ap.parse_args()
    run = Path(a.run)
    sub = pd.read_csv(run / a.base, dtype=str, keep_default_na=False)
    truth = pd.read_csv(a.truth)
    grp = {r.molecule_id: r.group for r in truth.itertuples()}
    want = {r.molecule_id: metric_key(r.smiles) for r in truth.itertuples()}
    key = make_key(metric_key)
    eng = json.load(open(run / "eng_lists.json"))

    recs = []
    for r in sub.itertuples(index=False):
        toks = [t for t in str(r.smiles).split(";") if t]
        w = want.get(r.molecule_id)
        g = grp.get(r.molecule_id, "?")
        base_rr = rr(toks, w) if w else 0.0
        rank = next((i for i, t in enumerate(toks, 1) if metric_key(t) == w), None)
        if a.overlay == "e2r2":
            e = eng.get(r.molecule_id, {})
            new, tag = e2r2_row(toks, e.get("smiles", []), key)
        else:
            new, tag = toks, "none"
        recs.append(dict(mid=r.molecule_id, grp=g, base=base_rr, after=rr(new, w) if w else 0.0,
                         rank=rank, tag=tag, x2_is_ans=bool(new and w and metric_key(new[1]) == w)))
    df = pd.DataFrame(recs)
    df["d"] = df["after"] - df["base"]

    print(f"=== base={a.base} overlay={a.overlay} ===")
    print(f"{'nhóm':6s} {'n':>4s} {'MRR base':>9s} {'MRR sau':>9s} {'hiệu':>9s} {'top1':>6s} {'ngoài 25':>8s}")
    for g, s in df.groupby("grp"):
        print(f"{g:6s} {len(s):4d} {s.base.mean():9.4f} {s.after.mean():9.4f} {s.d.mean():+9.4f} "
              f"{(s["rank"]==1).mean():6.3f} {(s["rank"].isna()).sum():8d}")
    print(f"{'ALL':6s} {len(df):4d} {df.base.mean():9.4f} {df.after.mean():9.4f} {df.d.mean():+9.4f} "
          f"{(df['rank']==1).mean():6.3f} {df['rank'].isna().sum():8d}")

    # bootstrap CI cho từng nhóm
    rng = np.random.default_rng(0)
    for g, s in df.groupby("grp"):
        d = s.d.to_numpy(); n = len(d)
        b = d[rng.integers(0, n, size=(a.n_boot, n))].mean(axis=1)
        lo, hi = np.percentile(b, [2.5, 97.5])
        print(f"  {g:6s} hiệu {d.mean():+.4f} [95% CI {lo:+.4f}, {hi:+.4f}]  P(>0)={(b>0).mean():.3f}"
              f"  đổi điểm: {int((d!=0).sum())} (tăng {int((d>0).sum())}, giảm {int((d<0).sum())})")

    # phân bố hạng theo nhóm
    print("\nphân bố hạng đáp án (None = không có trong 25):")
    for g, s in df.groupby("grp"):
        vc = s["rank"].value_counts().sort_index()
        print(f"  {g:6s}", {int(k): int(v) for k, v in vc.items()}, "None:", int(s["rank"].isna().sum()))

    # x2 có phải đáp án không
    ins = df[df.tag == "inserted"]
    print(f"\ntag 'inserted': {len(ins)} | x2 LÀ đáp án: {int(ins.x2_is_ans.sum())} | x2 không phải: {int((~ins.x2_is_ans).sum())}")
    for g, s in ins.groupby("grp"):
        print(f"  {g:6s} n={len(s):3d} x2 là đáp án: {int(s.x2_is_ans.sum()):3d}  "
              f"đáp án ở hạng2 mà bị đẩy: {int(((s.x2_is_ans==False)).sum())}")


if __name__ == "__main__":
    main()
