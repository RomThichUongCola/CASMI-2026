"""Ranker học được theo từng ứng viên, kiểm định ngoài mẫu — nhắm vào tầng xếp hạng.

Vì sao đây là thí nghiệm đúng chỗ: đo được ở mục 5.2 cho thấy độ phủ bể ứng viên
bằng 0,6700, đúng bằng tỉ lệ phân tử không thuộc Class 3. Nghĩa là với Class 1 và
Class 2, đáp án **luôn có mặt** trong bể; toàn bộ khoảng cách từ 0,5433 lên trần
0,6700 là mất do XẾP HẠNG. Nên đây là chỗ duy nhất còn dư địa, và cũng là chỗ mà
các chính sách trộn thủ công đã thất bại.

Cách làm: dựng đặc trưng cho từng cặp (truy vấn, ứng viên), gán nhãn 1 cho ứng
viên đúng, rồi huấn luyện bộ phân loại và xếp hạng theo xác suất. Kiểm định
**ngoài mẫu theo phân tử**: mô hình chấm một phân tử chỉ sau khi chưa từng thấy
phân tử đó. Không có kỷ luật này thì mọi con số chỉ là ghi nhớ.

Đối chứng bắt buộc: cùng thủ tục, nhưng nhãn bị HOÁN VỊ giữa các phân tử. Nếu
MRR vẫn cao thì đâu đó rò rỉ, và mọi kết quả khác vô nghĩa.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from casmi.analog import pairwise_tanimoto, popcount
from casmi.harness import CLASS1, CLASS2, CLASS3
from casmi.validation import bootstrap, paired

ARTIFACTS = Path("artifacts")
MAX_RANK = 25


def _T(rec) -> np.ndarray:
    """Ma trận Tanimoto (ứng viên × hàng xóm) — phần đắt nhất, tính một lần."""
    nb_fp = rec.get("nb_fp")
    if nb_fp is None or nb_fp.shape[0] == 0 or not rec["cand_ok"].any():
        return np.zeros((len(rec["cand_keys"]), 0), dtype=np.float32)
    return pairwise_tanimoto(rec["cand_fp"], popcount(rec["cand_fp"]),
                             nb_fp, rec["nb_count"])


def _rankscore(x: np.ndarray) -> np.ndarray:
    """Hạng chuẩn hoá về [0,1] (0 = tốt nhất)."""
    if len(x) == 0:
        return x
    o = np.argsort(-x, kind="stable")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    return r / max(1, len(x) - 1)


def featurize(rec, T: np.ndarray) -> pd.DataFrame:
    n = len(rec["cand_keys"])
    w = np.clip(rec["nb_sim"].astype(np.float64), 0.0, None) if T.shape[1] else np.zeros(0)
    cos = rec["cos"]
    f = {}
    f["n_cand"] = np.full(n, n, np.float32)
    if T.shape[1]:
        f["ana3"] = (T * (w ** 3)[None, :]).max(1)
        f["ana1"] = (T * w[None, :]).max(1)
        f["anamax"] = T.max(1)
        f["anasum3"] = (T @ (w ** 3)) / ((w ** 3).sum() + 1e-9)
        f["t0"] = T[:, 0]
        f["t1"] = T[:, 1] if T.shape[1] > 1 else np.zeros(n, np.float32)
        f["t2"] = T[:, 2] if T.shape[1] > 2 else np.zeros(n, np.float32)
        f["ana3_x_t0"] = f["ana3"] * f["t0"]
    else:
        for k in ("ana3", "ana1", "anamax", "anasum3", "t0", "t1", "t2", "ana3_x_t0"):
            f[k] = np.zeros(n, np.float32)
    fin = np.isfinite(cos)
    f["cos"] = np.where(fin, cos, -1.0)
    f["has_ref"] = fin.astype(np.float32)
    f["rank_ana3"] = _rankscore(f["ana3"])
    f["rank_anamax"] = _rankscore(f["anamax"])
    f["rank_cos"] = _rankscore(np.where(fin, cos, -1e9))
    # Độ đông đúc: ứng viên nằm giữa một cụm đồng phân thì khó hơn.
    if n > 1 and rec["cand_ok"].any():
        Tc = pairwise_tanimoto(rec["cand_fp"], popcount(rec["cand_fp"]),
                               rec["cand_fp"], popcount(rec["cand_fp"]))
        np.fill_diagonal(Tc, -1.0)
        f["crowd_max"] = Tc.max(1)
        f["crowd_mean"] = np.where(Tc.max(1) > -1, Tc.clip(min=0).mean(1), 0.0)
        f["fp_size"] = popcount(rec["cand_fp"]).astype(np.float32)
    else:
        for k in ("crowd_max", "crowd_mean", "fp_size"):
            f[k] = np.zeros(n, np.float32)
    return pd.DataFrame(f)


FEATS = ["ana3", "ana1", "anamax", "anasum3", "t0", "t1", "t2", "ana3_x_t0",
         "cos", "has_ref", "rank_ana3", "rank_anamax", "rank_cos",
         "crowd_max", "crowd_mean", "fp_size", "n_cand"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="seed0")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--shuffle", action="store_true", help="đối chứng hoán vị nhãn")
    ap.add_argument("--no-lib-feats", action="store_true",
                    help="bỏ cos/has_ref/rank_cos — để đo phần đóng góp của chúng")
    args = ap.parse_args()

    with (ARTIFACTS / f"channel_scores_{args.tag}.pkl").open("rb") as f:
        blob = pickle.load(f)
    records = blob["records"]
    n = len(records)
    cls = np.array([r["cls"] for r in records])
    print(f"{n} phân tử | mix {blob['mix']} | seed {blob['seed']}")

    # Dựng bảng đặc trưng
    parts, keys, mol = [], [], []
    n_pos = 0
    for i, r in enumerate(records):
        T = _T(r)
        df = featurize(r, T)
        lab = (r["cand_keys"] == r["true_key"]).astype(np.int8)
        n_pos += int(lab.sum())
        df["y"] = lab
        df["mol"] = i
        parts.append(df)
    X = pd.concat(parts, ignore_index=True)
    print(f"{len(X):,} dòng ứng viên | {n_pos} dương | "
          f"{int((X.groupby('mol').y.sum() > 0).sum())} phân tử có đáp án trong bể")

    if args.shuffle:
        # Đối chứng: hoán vị đáp án giữa các phân tử, giữ nguyên đặc trưng. Phá
        # quan hệ (đặc trưng, đáp án) nhưng giữ mọi thứ khác — nếu MRR vẫn cao thì
        # có rò rỉ và mọi kết quả khác vô nghĩa.
        rng = np.random.default_rng(0)
        perm = rng.permutation(n)
        labs = [(r["cand_keys"] == records[perm[i]]["true_key"]).astype(np.int8)
                for i, r in enumerate(records)]
        X["y"] = np.concatenate(labs)
        print(f"  [đối chứng] hoán vị nhãn -> {int(X.y.sum())} dương")

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold

    gkf = GroupKFold(args.folds)
    oof = np.zeros(len(X))
    for f, (tr, te) in enumerate(gkf.split(X, X.y, groups=X.mol)):
        if X.y.iloc[tr].sum() == 0:
            print(f"  fold {f}: không có dương, bỏ qua")
            continue
        feats = FEATS if not args.no_lib_feats else [
            f for f in FEATS if f not in ("cos", "has_ref", "rank_cos")]
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                           max_leaf_nodes=31, random_state=0)
        m.fit(X.iloc[tr][feats], X.y.iloc[tr])
        oof[te] = m.predict_proba(X.iloc[te][feats])[:, 1]
    X["oof"] = oof

    def rr_from(col):
        rr = np.zeros(n)
        cov = np.zeros(n, dtype=bool)
        for i, r in enumerate(records):
            sub = X[X.mol == i]
            s = sub[col].to_numpy()
            order = np.argsort(-s, kind="stable")
            ck = r["cand_keys"][order]
            pos = np.flatnonzero(ck == r["true_key"])
            if pos.size:
                cov[i] = True
                rk = int(pos[0]) + 1
                rr[i] = 1.0 / rk if rk <= MAX_RANK else 0.0
        return {"rr": rr, "cls": cls, "covered": cov, "n": n}

    res = {
        "ranker_oof": rr_from("oof"),
        "ana3_only": rr_from("ana3"),
    }
    # đối chứng: xếp theo ana3 nhưng cộng cosine khi có bằng chứng mạnh
    X["ana3_cos_gate"] = np.where(X["cos"] >= 0.9, X["ana3"] + 1.0, X["ana3"])
    res["ana3_cos_gate"] = rr_from("ana3_cos_gate")

    stats = {k: bootstrap(v, n_boot=args.n_boot) for k, v in res.items()}
    print(f"\n=== MRR ({'ĐỐI CHỨNG HOÁN VỊ NHÃN' if args.shuffle else 'thật'}) ===")
    for k, st in sorted(stats.items(), key=lambda kv: -kv[1]["mrr"]):
        print(f"  {k:<16s} MRR={st['mrr']:.4f} se={st['se']:.4f} "
              f"c1={st.get('mrr_class1', float('nan')):.4f} "
              f"c2={st.get('mrr_class2', float('nan')):.4f} "
              f"phủ={st['coverage']:.3f}")

    if not args.shuffle:
        print("\n=== SO BẮT CẶP với `ana3_only` ===")
        for k in res:
            if k == "ana3_only":
                continue
            d = paired(res[k], res["ana3_only"], n_boot=args.n_boot)
            print(f"  {k:<16s} hiệu={d['diff']:+.4f} "
                  f"[{d['lo']:+.4f}; {d['hi']:+.4f}] p={d['p_a_better']:.3f} "
                  f"| c1 {d.get('diff_class1', float('nan')):+.4f} "
                  f"c2 {d.get('diff_class2', float('nan')):+.4f}")
        imp = pd.Series(0.0, index=FEATS)
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                           max_leaf_nodes=31, random_state=0)
        _ff = FEATS if not args.no_lib_feats else [f for f in FEATS if f not in ("cos","has_ref","rank_cos")]
        m.fit(X[_ff], X.y)
        from sklearn.inspection import permutation_importance
        idx = np.random.default_rng(0).choice(len(X), size=min(20000, len(X)), replace=False)
        pi = permutation_importance(m, X.iloc[idx][_ff], X.y.iloc[idx],
                                    scoring="roc_auc", n_repeats=3, random_state=0, n_jobs=-1)
        imp = pd.Series(pi.importances_mean, index=_ff).sort_values(ascending=False)
        print("\n=== độ quan trọng đặc trưng (mức sụt AUC) ===")
        print(imp.head(10).to_string(float_format=lambda v: f"{v:.4f}"))

    X[["mol", "y", "oof"] + FEATS].to_parquet(ARTIFACTS / f"ranker_oof_{args.tag}.parquet")
    pd.DataFrame([{**{"policy": k}, **{kk: vv for kk, vv in v.items() if kk != 'rr'}}
                  for k, v in stats.items()]).to_csv(
        ARTIFACTS / f"ranker_stats_{args.tag}.csv", index=False)
    print(f"\n-> {ARTIFACTS}/ranker_oof_{args.tag}.parquet, ranker_stats_{args.tag}.csv")


if __name__ == "__main__":
    main()
