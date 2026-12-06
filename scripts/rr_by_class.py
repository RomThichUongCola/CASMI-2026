"""Đo reranker theo LỚP của cuộc thi.

Định nghĩa dùng ở đây (theo cấu trúc dữ liệu ta có):
  Class 1 — đáp án CÓ phổ tham chiếu trong train (n_spectra > 0)
  Class 2 — đáp án KHÔNG có phổ train, nhưng CÓ trong PubChem (có pubchem_cid)
  Class 3 — đáp án KHÔNG có phổ train và KHÔNG có trong PubChem
Bộ đánh giá hiện tại (rr_eval3k) lấy phân tử từ train nên phần lớn là Class 1; ở đây
phân lớp theo chính các tiêu chí trên để biết GBM giúp lớp nào.
"""
from __future__ import annotations

import argparse
import pickle

import numpy as np
import pandas as pd


def metrics(df, score_col):
    mrr = 0.0; n = 0; t1 = 0
    for _, g in df.groupby("case", sort=False):
        r = g.sort_values(score_col, ascending=False).reset_index(drop=True)
        pos = int(np.flatnonzero(r.truth.values == 1)[0]) + 1
        n += 1
        t1 += pos == 1
        mrr += 1.0 / pos
    return dict(n=n, top1=round(t1 / n, 4), mrr=round(mrr / n, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="/tmp/rr_feats.parquet")
    ap.add_argument("--eval", default="/tmp/rr_eval3k.pkl")
    ap.add_argument("--model", default="/tmp/rr_model.txt")
    ap.add_argument("--structs", default="artifacts/datasets/id_folds/structures.parquet")
    a = ap.parse_args()

    import lightgbm as lgb
    df = pd.read_parquet(a.feats)
    cases = pickle.load(open(a.eval, "rb"))
    feats = [c for c in df.columns if c.startswith("f_")]
    model = lgb.Booster(model_file=a.model)
    df = df.copy()
    df["pred"] = model.predict(df[feats])

    # phân lớp từng cấu trúc đáp án
    st = pd.read_parquet(a.structs, columns=["inchikey14", "n_spectra"])
    nsp = dict(zip(st.inchikey14, st.n_spectra))
    truth_key = {i: c["key"] for i, c in enumerate(cases)}
    df["truth_key"] = df.case.map(truth_key)

    def label(k):
        n = nsp.get(k, None)
        if n is None:
            return "khong_ro"
        return "C1_co_pho_train" if n > 0 else "C2/C3_khong_pho_train"

    df["cls"] = df.truth_key.map(label)
    print("so ca theo lop:", df.groupby("cls").case.nunique().to_dict())
    print("\n=== GBM vs luat v0 THEO LOP ===")
    rows = []
    for cls, g in df.groupby("cls"):
        m_gbm = metrics(g, "pred")
        m_v0 = metrics(g, "f_comb_max")
        print(f"  {cls:24s} n={m_gbm['n']:4d} | GBM top1 {m_gbm['top1']:.3f} MRR {m_gbm['mrr']:.3f}"
              f" || v0 top1 {m_v0['top1']:.3f} MRR {m_v0['mrr']:.3f}"
              f" || delta MRR {m_gbm['mrr']-m_v0['mrr']:+.3f}")
        rows.append(dict(cls=cls, gbm=m_gbm, v0=m_v0, delta_mrr=round(m_gbm["mrr"] - m_v0["mrr"], 4)))

    # thêm: theo số lượng đồng phân cùng công thức (nhóm lớn = khó)
    df["gsize"] = df.groupby("case").case.transform("size")
    print("\n=== GBM vs v0 THEO SO DONG PHAN (kich thuoc nhom) ===")
    for lo, hi in ((2, 8), (9, 20), (21, 49)):
        g = df[(df.gsize >= lo) & (df.gsize <= hi)]
        if not len(g):
            continue
        m_gbm = metrics(g, "pred"); m_v0 = metrics(g, "f_comb_max")
        print(f"  nhom {lo:2d}-{hi:2d}: n={m_gbm['n']:4d} | GBM MRR {m_gbm['mrr']:.3f} "
              f"| v0 MRR {m_v0['mrr']:.3f} | delta {m_gbm['mrr']-m_v0['mrr']:+.3f}")


if __name__ == "__main__":
    main()
