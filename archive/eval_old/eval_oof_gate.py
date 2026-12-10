"""Cổng chặn học được, kiểm định ngoài mẫu (out-of-fold) theo phân tử.

Vấn đề: kênh cosine thư viện rất mạnh khi phân tử có phổ tham chiếu (Class 1) và
vô dụng khi không có (Class 2). Trộn đều hai kênh làm Class 2 sụp, vì đáp án bị
loại khỏi kênh cosine một cách hệ thống còn ứng viên sai thì không. Nhưng bỏ hẳn
kênh cosine thì mất phần lớn sức mạnh ở Class 1.

Cổng chặn cứng theo ngưỡng `lib_max` là cách notebook đang làm. Câu hỏi: học cổng
đó từ nhiều đặc trưng bằng chứng có tốt hơn không?

Kỷ luật ngoài mẫu: cổng được huấn luyện trên K-1 phần và CHẤM trên phần còn lại,
chia theo phân tử. Không có phân tử nào vừa huấn luyện vừa chấm. Nếu không làm
vậy, mọi con số đều là khả năng ghi nhớ của mô hình cổng, không phải năng lực.

Cảnh báo trung thực: các siêu tham số của chính sách trộn (W_lo, W_hi) vẫn được
chọn trên cùng dữ liệu này, nên kết quả vẫn lạc quan nhẹ. Phần đánh giá cổng thì
sạch.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from casmi.harness import CLASS1, CLASS2, CLASS3
from casmi.validation import bootstrap, paired

ARTIFACTS = Path("artifacts")
KRR = 3.0
MAX_RANK = 25

FEATURES = [
    "lib_max", "lib_2nd", "lib_gap", "lib_top10_mean", "n_cand", "n_cand_with_ref",
    "frac_ref", "ana_max", "ana_2nd", "ana_gap", "nb_sim_max", "nb_sim_5th",
    "q_n_peaks", "q_mass", "n_query_spectra", "lib_max_minus_ana_max",
]


_ANA_CACHE: dict = {}


def notebook_analog(rec, power: float = 3.0) -> np.ndarray:
    """Kênh tương tự ĐÚNG như notebook làm, không phải bản đơn giản hoá.

    `kaggle/out/eng/pv.py::rank_features` tính:
        ap = (tanimoto(ứng_viên, hàng_xóm) * sim_phổ ** SIM_POWER).max(1)
    với `SIM_POWER = 3.0`, hàng xóm là top `N_ANALOG` theo độ giống phổ.

    Phép quét chính sách bản đầu dùng `max` trần (không trọng số), nên đánh giá
    thấp kênh này một cách hệ thống: ở k=200, `max` trần cho 0,4885 còn `wmax3`
    cho 0,5433. Mọi kết luận về việc trộn kênh phải được đo lại trên bản đúng.
    """
    # Đệm theo id(rec): mỗi chính sách gọi hàm này một lần cho mỗi phân tử, mà
    # ma trận Tanimoto là phần đắt nhất. Không đệm thì quét 40 chính sách mất
    # hàng trăm giây vô ích.
    _key = (id(rec), power)
    _hit = _ANA_CACHE.get(_key)
    if _hit is not None:
        return _hit
    from casmi.analog import pairwise_tanimoto, popcount
    nb_fp = rec.get("nb_fp")
    if nb_fp is None or nb_fp.shape[0] == 0 or not rec["cand_ok"].any():
        return np.zeros(len(rec["cand_keys"]), dtype=np.float32)
    T = pairwise_tanimoto(rec["cand_fp"], popcount(rec["cand_fp"]),
                          nb_fp, rec["nb_count"])
    w = np.clip(rec["nb_sim"].astype(np.float64), 0.0, None) ** power
    out = (T * w[None, :]).max(axis=1)
    _ANA_CACHE[_key] = out
    return out


def _rrf(cos, ana, w, krr=KRR):
    n = len(cos)
    out = np.zeros(n)
    fin = np.isfinite(cos)
    if fin.any():
        oc = np.argsort(-cos, kind="stable")
        rc = np.full(n, np.inf)
        rc[oc] = np.arange(1, n + 1)
        rc[~fin] = np.inf
        out += np.where(np.isfinite(rc), 1.0 / (krr + rc), 0.0)
    oa = np.argsort(-ana, kind="stable")
    ra = np.full(n, np.inf)
    ra[oa] = np.arange(1, n + 1)
    out += w * np.where(np.isfinite(ra), 1.0 / (krr + ra), 0.0)
    return out


def _rank(scores, keys, true_key):
    if len(keys) == 0:
        return None
    order = np.argsort(-scores, kind="stable")
    pos = np.flatnonzero(keys[order] == true_key)
    if pos.size == 0 or not np.isfinite(scores[order][pos[0]]):
        return None
    return int(pos[0]) + 1


def _rr_of(rank):
    return 0.0 if rank is None or rank > MAX_RANK else 1.0 / rank


def featurize(records) -> pd.DataFrame:
    rows = []
    for r in records:
        rows.append({
            "lib_max": r["lib_max"],
            "lib_2nd": r["lib_2nd"],
            "lib_gap": r["lib_max"] - r["lib_2nd"],
            "lib_top10_mean": r["lib_top10_mean"],
            "n_cand": r["n_cand"],
            "n_cand_with_ref": r["n_cand_with_ref"],
            "frac_ref": r["n_cand_with_ref"] / max(r["n_cand"], 1),
            "ana_max": r["ana_max"],
            "ana_2nd": r["ana_2nd"],
            "ana_gap": r["ana_max"] - r["ana_2nd"],
            "nb_sim_max": r["nb_sim_max"],
            "nb_sim_5th": r["nb_sim_5th"],
            "q_n_peaks": r["q_n_peaks"],
            "q_mass": r["q_mass"],
            "n_query_spectra": r["n_query_spectra"],
            "lib_max_minus_ana_max": r["lib_max"] - r["ana_max"],
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="seed0")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=4000)
    args = ap.parse_args()

    with (ARTIFACTS / f"channel_scores_{args.tag}.pkl").open("rb") as f:
        blob = pickle.load(f)
    records = blob["records"]
    n = len(records)
    print(f"{n} phân tử | mix {blob['mix']} | seed {blob['seed']}")

    X = featurize(records)
    cls = np.array([r["cls"] for r in records])

    r_cos, r_ana = [], []
    for r in records:
        r_cos.append(_rr_of(_rank(r["cos"], r["cand_keys"], r["true_key"])))
        r_ana.append(_rr_of(_rank(notebook_analog(r), r["cand_keys"], r["true_key"])))
    r_cos = np.array(r_cos)
    r_ana = np.array(r_ana)

    # Nhãn của cổng: ĐÁP ÁN có phổ tham chiếu trong thư viện hay không — tức là
    # "kênh cosine có dùng được cho phân tử này không". Đây mới là câu hỏi mà cổng
    # cần trả lời. Nhãn "cosine xếp hạng tốt hơn tương tự" không dùng được: khi cả
    # hai kênh cùng xếp đáp án hạng 1 thì nó bằng 0, nên gần như luôn bằng 0.
    y = np.array([bool(np.isfinite(r["cos"][np.flatnonzero(r["cand_keys"] == r["true_key"])[0]]))
                  if (r["cand_keys"] == r["true_key"]).any() else False
                  for r in records]).astype(int)
    print(f"nhãn cổng: đáp án có phổ tham chiếu ở {y.sum()}/{n} phân tử "
          f"({y.mean():.1%}) — theo lớp: "
          + ", ".join(f"lớp {c}: {y[cls == c].mean():.1%}"
                      for c in (CLASS1, CLASS2, CLASS3) if (cls == c).any()))
    print(f"  (cosine xếp hạng tốt hơn tương tự ở {(r_cos > r_ana).sum()}/{n} "
          f"phân tử; bằng nhau ở {(r_cos == r_ana).sum()})")

    # --- cổng học được, kiểm định ngoài mẫu theo phân tử ---
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(0)
    fold = np.zeros(n, dtype=int)
    for f, (_, te) in enumerate(
        StratifiedKFold(args.folds, shuffle=True, random_state=0).split(X, y)
    ):
        fold[te] = f

    probs = {}
    for name, make in (
        ("logreg", lambda: make_pipeline(StandardScaler(),
                                         LogisticRegression(max_iter=2000, C=1.0))),
        ("gbdt", lambda: HistGradientBoostingClassifier(max_iter=200, random_state=0)),
    ):
        p = np.zeros(n)
        for f in range(args.folds):
            tr, te = fold != f, fold == f
            if len(np.unique(y[tr])) < 2:
                p[te] = float(y[tr].mean())
                continue
            m = make()
            m.fit(X[tr], y[tr])
            p[te] = m.predict_proba(X[te])[:, 1]
        probs[name] = p
        from sklearn.metrics import roc_auc_score
        if len(np.unique(y)) > 1:
            print(f"  cổng {name}: AUC ngoài mẫu = {roc_auc_score(y, p):.4f}")
        else:
            print(f"  cổng {name}: nhãn chỉ có một lớp, bỏ qua AUC")

    def rr_for(score_fn):
        rr = np.zeros(n)
        cov = np.zeros(n, dtype=bool)
        for i, r in enumerate(records):
            rk = _rank(score_fn(i, r), r["cand_keys"], r["true_key"])
            cov[i] = rk is not None
            rr[i] = _rr_of(rk)
        return {"rr": rr, "cls": cls, "covered": cov, "n": n}

    res = {}
    res["ana_only"] = rr_for(lambda i, r: notebook_analog(r))
    res["cos_only"] = rr_for(lambda i, r: r["cos"])
    res["rrf_w1.0"] = rr_for(lambda i, r: _rrf(r["cos"], notebook_analog(r), 1.0))
    for tau in (0.7, 0.8, 0.9):
        res[f"gate_hard{tau}"] = rr_for(
            lambda i, r, tau=tau: _rrf(r["cos"], notebook_analog(r), 0.5)
            if r["lib_max"] >= tau else notebook_analog(r))
    for name, p in probs.items():
        # cổng mềm: bằng chứng cosine càng mạnh thì trọng số kênh tương tự càng nhỏ
        for w_lo, w_hi in ((0.3, 3.0), (0.5, 2.0)):
            res[f"oof_{name}_lo{w_lo}_hi{w_hi}"] = rr_for(
                lambda i, r, p=p, w_lo=w_lo, w_hi=w_hi:
                _rrf(r["cos"], notebook_analog(r), w_lo + (w_hi - w_lo) * (1.0 - p[i])))
        res[f"oof_{name}_hard"] = rr_for(
            lambda i, r, p=p: _rrf(r["cos"], notebook_analog(r), 0.5) if p[i] >= 0.5 else notebook_analog(r))

    # Đối chứng quan trọng: một trọng số W CỐ ĐỊNH nhưng được chọn ngoài mẫu.
    # Nếu nó đã bằng hoặc hơn cổng học được thì tính thích nghi không mang lại gì.
    GRID = [0.0, 0.2, 0.35, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 1e9]
    rr_oofw = np.zeros(n)
    picked = []
    for f in range(args.folds):
        tr, te = fold != f, fold == f
        best_w, best = None, -1.0
        for w in GRID:
            sc = np.mean([_rr_of(_rank(_rrf(records[i]["cos"], notebook_analog(records[i]), w),
                                        records[i]["cand_keys"], records[i]["true_key"]))
                          for i in np.flatnonzero(tr)])
            if sc > best:
                best, best_w = sc, w
        picked.append(best_w)
        for i in np.flatnonzero(te):
            rr_oofw[i] = _rr_of(_rank(_rrf(records[i]["cos"], notebook_analog(records[i]), best_w),
                                      records[i]["cand_keys"], records[i]["true_key"]))
    res["oof_global_W"] = {"rr": rr_oofw, "cls": cls,
                           "covered": np.array([r["n_cand"] > 0 for r in records]),
                           "n": n}
    print(f"\n  W chọn ngoài mẫu theo từng fold: {picked}")

    stats = {k: bootstrap(v, n_boot=args.n_boot) for k, v in res.items()}
    df = pd.DataFrame([
        {"policy": k, "mrr": s["mrr"], "se": s["se"], "coverage": s["coverage"],
         "c1": s.get("mrr_class1", np.nan), "c2": s.get("mrr_class2", np.nan),
         "c3": s.get("mrr_class3", np.nan),
         "cond_c2": s.get("cond_mrr_class2", np.nan)}
        for k, s in stats.items()
    ]).sort_values("mrr", ascending=False)
    print("\n=== MRR (kèm sai số chuẩn) ===")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== SO BẮT CẶP với `ana_only` ===")
    rows = []
    for k in df["policy"]:
        if k == "ana_only":
            continue
        d = paired(res[k], res["ana_only"], n_boot=args.n_boot)
        rows.append({"policy": k, "diff": d["diff"], "lo": d["lo"], "hi": d["hi"],
                     "p_tot_hon": d["p_a_better"],
                     "d_c1": d.get("diff_class1", np.nan),
                     "d_c2": d.get("diff_class2", np.nan)})
    cdf = pd.DataFrame(rows).sort_values("diff", ascending=False)
    print(cdf.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    X.assign(y=y, fold=fold, **{f"p_{k}": v for k, v in probs.items()},
             rr_cos=r_cos, rr_ana=r_ana, cls=cls).to_csv(
        ARTIFACTS / f"oof_gate_{args.tag}.csv", index=False)
    df.to_csv(ARTIFACTS / f"oof_policies_{args.tag}.csv", index=False)
    cdf.to_csv(ARTIFACTS / f"oof_paired_{args.tag}.csv", index=False)
    print(f"\n-> {ARTIFACTS}/oof_gate_{args.tag}.csv, oof_policies_{args.tag}.csv, "
          f"oof_paired_{args.tag}.csv")


if __name__ == "__main__":
    main()
