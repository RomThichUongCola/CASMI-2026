"""Train + đánh giá reranker cùng công thức.

So sánh trên cùng tập valid:
  - luật v0 (f_comb_max)
  - độ phổ biến (f_log_nsp)
  - LightGBM lambdarank trên toàn bộ đặc trưng
Chia ca theo modulo (80/20), báo cả train để phát hiện overfit.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

FEATS = ["f_expl_max", "f_expl_mean", "f_frac_max", "f_frac_mean", "f_nmatch_max",
         "f_comb_max", "f_comb_mean", "f_comp_max", "f_comp_mean",
         "f_loss_max", "f_loss_mean", "f_nfrag", "f_npair", "f_nring", "f_log_nsp"]


def metrics(df, score_col, topk=25):
    mrr = 0.0; n = 0; t1 = 0; t3 = 0
    for _, g in df.groupby("case", sort=False):
        r = g.sort_values(score_col, ascending=False).reset_index(drop=True)
        pos = int(np.flatnonzero(r.truth.values == 1)[0]) + 1
        n += 1
        t1 += pos == 1
        t3 += pos <= 3
        if pos <= topk:
            mrr += 1.0 / pos
    return dict(n=n, top1=t1 / n, top3=t3 / n, mrr=mrr / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="/tmp/rr_feats.parquet")
    ap.add_argument("--out", default="/tmp/rr_model.txt")
    ap.add_argument("--rounds", type=int, default=400)
    ap.add_argument("--eval", default="/tmp/rr_eval3k.pkl")
    a = ap.parse_args()

    import lightgbm as lgb

    df = pd.read_parquet(a.feats)
    df = df.sort_values(["case"], kind="stable").reset_index(drop=True)
    # chia theo CÔNG THỨC để không ca nào ở valid dùng chung bể đồng phân với train
    import pickle
    cases = pickle.load(open(a.eval, "rb"))
    case_formula = {i: c["formula"] for i, c in enumerate(cases)}
    df["formula"] = df.case.map(case_formula)
    valid_mask = (df.formula.map(lambda f: hash(f) % 5 == 0)).values
    tr, va = df[~valid_mask], df[valid_mask]
    print(f"train {tr.case.nunique()} ca / {len(tr)} dong | valid {va.case.nunique()} ca / {len(va)} dong")

    # baselines
    for name, col in (("v0 comb_max", "f_comb_max"), ("popularity", "f_log_nsp")):
        print(f"  {name:14s} valid: {metrics(va, col)}")

    def group_sizes(d):
        return d.groupby("case", sort=False).size().values

    dtr = lgb.Dataset(tr[FEATS], label=tr.truth.values, group=group_sizes(tr))
    dva = lgb.Dataset(va[FEATS], label=va.truth.values, group=group_sizes(va), reference=dtr)
    params = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[1, 5, 25],
                  learning_rate=0.05, num_leaves=31, min_child_samples=30,
                  feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
                  verbose=-1, label_gain=[0, 1])
    model = lgb.train(params, dtr, num_boost_round=a.rounds, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(40, verbose=False)])
    tr = tr.copy(); va = va.copy()
    tr["pred"] = model.predict(tr[FEATS])
    va["pred"] = model.predict(va[FEATS])
    print(f"  GBM (round {model.best_iteration}) train: {metrics(tr, 'pred')}")
    print(f"  GBM (round {model.best_iteration}) valid: {metrics(va, 'pred')}")
    model.save_model(a.out)
    imp = sorted(zip(FEATS, model.feature_importance("gain")), key=lambda t: -t[1])
    print("  top dac trung:", [(f, int(g)) for f, g in imp[:6]])
    json.dump(dict(valid=metrics(va, "pred"), train=metrics(tr, "pred"),
                   baseline_v0=metrics(va, "f_comb_max"), baseline_pop=metrics(va, "f_log_nsp"),
                   best_iter=model.best_iteration,
                   importance={f: float(g) for f, g in imp}), open(a.out + ".json", "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
