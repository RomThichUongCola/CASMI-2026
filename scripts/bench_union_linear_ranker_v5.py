"""Within-Molecule Scale-Invariant Ranker + Diverse Ensemble (5-Fold Group-OOF)
for Class 2 & Class 3 Union >25 (100% NO_PPM_NO_DESC, gate mlib < 0.65).

Key insight from v4 ablation:
  - Compact 47-feat L2 LogisticRegression hit Overall=0.38171 (C3=0.34841, C2 H25=49.0%)
  - 3_PLUS_V4 LightGBM/XGBoost hit C2=0.30151
Here we:
  1. Compute within-molecule z-score + gap-to-max for ALL continuous signals (true scale invariance!).
  2. Test L2 LogReg (C sweep), Pairwise Difference LogReg (RankSVM-style exact pairwise!),
     XGBRanker, LGBMRanker, and clean equal/nested-CV blends.
  3. Print top positive/negative weights so we understand exact physics of C2/C3 ranking.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

from bench_union_metaranker_v4 import add_neural_group_features, eval_predictions


def build_invariant_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()
    # Within-molecule z-score and gap-to-max for all continuous ranking signals
    sig_cols = [
        "scr_v4_pair", "scr_v4_cos", "scr_v3_pair", "scr_v3_cos",
        "ev_ice", "ev_gl", "ev_proxy_gl",
        "vt_fz", "vt_prior", "vt_s", "vt_pc", "vt_nb", "vt_ps", "vt_sn", "vt_tower_fz",
        "rrf_all", "tan_w_v4", "tan_w_v3", "tan_w_rrf", "tan_w_top10",
    ]
    for col in sig_cols:
        if col not in df.columns:
            continue
        grp = df.groupby("molecule_id")[col]
        mu = grp.transform("mean")
        sd = grp.transform("std").fillna(1.0).clip(lower=1e-5)
        mx = grp.transform("max")
        df[f"{col}_mz"] = (df[col] - mu) / sd
        df[f"{col}_mgap"] = df[col] - mx
        df[f"{col}_mrp"] = grp.rank(ascending=False, pct=True)

    # Non-linear top-rank indicators (clean, no leakage)
    df["is_sub_top1"] = (df["sub_rk"] <= 1).astype(np.float32)
    df["is_sub_top3"] = (df["sub_rk"] <= 3).astype(np.float32)
    df["is_v4_top1"] = (df["scr_v4_pair_mgap"] >= -1e-6).astype(np.float32)
    df["is_v3_top1"] = (df["scr_v3_pair_mgap"] >= -1e-6).astype(np.float32)
    df["is_ice_top1"] = (df["ev_ice_mgap"] >= -1e-6).astype(np.float32)
    df["is_gl_top1"] = (df["ev_gl_mgap"] >= -1e-6).astype(np.float32)
    df["v4_v3_agree_top1"] = df["is_v4_top1"] * df["is_v3_top1"]
    df["v4_ice_agree"] = df["scr_v4_pair_mz"].fillna(0) * df["ev_ice_mz"].fillna(0)
    df["v4_gl_agree"] = df["scr_v4_pair_mz"].fillna(0) * df["ev_gl_mz"].fillna(0)
    df["v4_vt_agree"] = df["scr_v4_pair_mz"].fillna(0) * df["vt_fz_mz"].fillna(0)

    feat_cols = [
        # Neural v4 & v3 (scale-invariant + raw)
        "scr_v4_pair", "scr_v4_pair_mz", "scr_v4_pair_mgap", "scr_v4_pair_mrp", "scr_v4_cos_mz",
        "scr_v3_pair_mz", "scr_v3_pair_mgap", "scr_v3_cos_mz",
        "scr_blend_z", "scr_v4_minus_v3_z", "scr_pair_min_z",
        "is_v4_top1", "is_v3_top1", "v4_v3_agree_top1",
        "v4_ice_agree", "v4_gl_agree", "v4_vt_agree",
        # Forward MS/MS & Pipeline Evidence
        "ev_ice_mz", "ev_ice_mgap", "ev_ice_mrp", "is_ice_top1",
        "ev_gl_mz", "ev_gl_mgap", "ev_gl_mrp", "is_gl_top1",
        "ev_proxy_gl_mz", "ev_main_rr", "ev_prefus_rr", "ev_eng2_rr", "ev_pc_rr", "ev_base_rr",
        # VT Retrieval
        "vt_in", "vt_rr", "vt_fz_mz", "vt_fz_mgap", "vt_prior_mz", "vt_s_mz", "vt_pc_mz", "vt_nb_mz", "vt_ps_mz", "vt_sn_mz", "vt_tower_fz_mz",
        # Stage & Structural Consensus
        "sub_rr", "is_sub_top1", "is_sub_top3", "rrf_all_mz", "rrf_all_mgap", "rrf_share", "n_stages",
        "fm_frac", "sc_frac", "tan_w_v4_mz", "tan_w_v3_mz", "tan_w_rrf_mz", "tan_w_top10_mz", "tan_top1_v4",
    ]
    feat_cols = [c for c in feat_cols if c in df.columns]
    return df, feat_cols


def fit_pairwise_lr(X_tr: np.ndarray, y_tr: np.ndarray, mids_tr: np.ndarray, X_va: np.ndarray, C: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Exact Pairwise RankSVM-style LogisticRegression on (x_pos - x_neg) pairs within each molecule!"""
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    sc = StandardScaler()
    X_tr_s = np.clip(sc.fit_transform(np.where(np.isfinite(X_tr), X_tr, med)), -5.0, 5.0)
    X_va_s = np.clip(sc.transform(np.where(np.isfinite(X_va), X_va, med)), -5.0, 5.0)

    diffs, labels = [], []
    df_g = pd.DataFrame({"mid": mids_tr, "y": y_tr})
    for _, g in df_g.groupby("mid", sort=False):
        idxs = g.index.to_numpy()
        ys = g["y"].to_numpy()
        pos_i = idxs[ys == 1]
        neg_i = idxs[ys == 0]
        if len(pos_i) == 0 or len(neg_i) == 0:
            continue
        p0 = pos_i[0]
        xp = X_tr_s[p0]
        for k_n, ni in enumerate(neg_i):
            d = xp - X_tr_s[ni]
            if k_n % 2 == 0:
                diffs.append(d)
                labels.append(1)
            else:
                diffs.append(-d)
                labels.append(0)
    X_pair = np.asarray(diffs, dtype=np.float32)
    y_pair = np.asarray(labels, dtype=np.int32)
    clf = LogisticRegression(C=C, max_iter=500, fit_intercept=False)
    clf.fit(X_pair, y_pair)
    w = clf.coef_[0]
    return X_va_s @ w, w


def main() -> None:
    t0 = time.time()
    val_dir = Path("artifacts/offline_pipeline_val")
    df = pd.read_parquet(val_dir / "union_features_400mol.parquet")
    scr = pd.read_parquet(val_dir / "union_scr_scores.parquet")
    df = df.merge(scr, on=["molecule_id", "smiles", "inchikey14"], how="left")
    df = add_neural_group_features(df)
    df, feat_cols = build_invariant_features(df)
    print(f"[v5-rank] Built {len(feat_cols)} scale-invariant NO_PPM_NO_DESC features", flush=True)

    gkf = GroupKFold(n_splits=5)
    mids = df["molecule_id"].to_numpy()
    X_all = df[feat_cols].to_numpy(dtype=np.float32)
    y_all = df["label"].to_numpy(dtype=np.int32)
    mlib_all = df["mol_lib_max"].to_numpy(dtype=np.float64)
    has_pos = df.groupby("molecule_id")["label"].transform("max").to_numpy() == 1

    oofs = {k: np.zeros(len(df), dtype=np.float64) for k in ("lr_c005", "lr_c01", "pair_c002", "pair_c005", "xgb_v5", "lgb_v5")}
    pair_ws = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_all, y_all, groups=mids)):
        tr_mask = np.zeros(len(df), dtype=bool)
        tr_mask[tr_idx] = True
        tr_mask &= (mlib_all < 0.65) & has_pos
        tr_df = df.iloc[np.where(tr_mask)[0]].sort_values("molecule_id", kind="mergesort")
        X_tr = tr_df[feat_cols].to_numpy(dtype=np.float32)
        y_tr = tr_df["label"].to_numpy(dtype=np.int32)
        g_tr = tr_df.groupby("molecule_id", sort=False).size().to_numpy()
        mids_tr = tr_df["molecule_id"].to_numpy()
        X_va = X_all[va_idx]

        # Pointwise LR
        med = np.nanmedian(X_tr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        sc = StandardScaler()
        X_tr_s = np.clip(sc.fit_transform(np.where(np.isfinite(X_tr), X_tr, med)), -5.0, 5.0)
        X_va_s = np.clip(sc.transform(np.where(np.isfinite(X_va), X_va, med)), -5.0, 5.0)
        for tag, c_val in (("lr_c005", 0.05), ("lr_c01", 0.1)):
            m = LogisticRegression(C=c_val, max_iter=500, class_weight="balanced")
            m.fit(X_tr_s, y_tr)
            oofs[tag][va_idx] = m.decision_function(X_va_s)

        # Exact Pairwise RankSVM-LR
        p002, w002 = fit_pairwise_lr(X_tr, y_tr, mids_tr, X_va, C=0.02)
        p005, w005 = fit_pairwise_lr(X_tr, y_tr, mids_tr, X_va, C=0.05)
        oofs["pair_c002"][va_idx] = p002
        oofs["pair_c005"][va_idx] = p005
        pair_ws.append(w002)

        # Compact XGB & LGB (3-seed bag)
        px, pl = [], []
        for s in range(3):
            mx = xgb.XGBRanker(
                objective="rank:ndcg", n_estimators=400, learning_rate=0.025,
                max_depth=3, min_child_weight=10, subsample=0.75, colsample_bytree=0.55,
                reg_alpha=2.0, reg_lambda=8.0, random_state=42 + fold * 10 + s, n_jobs=4, tree_method="hist",
            )
            mx.fit(X_tr, y_tr, group=g_tr, verbose=False)
            px.append(mx.predict(X_va))
            ml = lgb.LGBMRanker(
                objective="lambdarank", metric="ndcg", n_estimators=400, learning_rate=0.025,
                num_leaves=7, min_child_samples=25, subsample=0.75, colsample_bytree=0.55,
                reg_alpha=2.0, reg_lambda=8.0, random_state=42 + fold * 10 + s, n_jobs=4, verbose=-1,
            )
            ml.fit(X_tr, y_tr, group=g_tr)
            pl.append(ml.predict(X_va))
        oofs["xgb_v5"][va_idx] = np.mean(px, axis=0)
        oofs["lgb_v5"][va_idx] = np.mean(pl, axis=0)

    tmp = df[["molecule_id", "class_label", "label", "mol_lib_max", "sub_rk"]].copy()
    for k, arr in oofs.items():
        tmp[k] = arr
        grp = tmp.groupby("molecule_id")[k]
        tmp[f"{k}_z"] = (tmp[k] - grp.transform("mean")) / grp.transform("std").fillna(1.0).clip(lower=1e-5)

    tmp["ens_pair_lr"] = 0.50 * tmp["pair_c002_z"] + 0.50 * tmp["lr_c005_z"]
    tmp["ens_lin_tree"] = 0.35 * tmp["pair_c002_z"] + 0.25 * tmp["lr_c005_z"] + 0.20 * tmp["xgb_v5_z"] + 0.20 * tmp["lgb_v5_z"]
    tmp["ens_pair_lgb"] = 0.55 * tmp["pair_c002_z"] + 0.45 * tmp["lgb_v5_z"]

    print("\n=== V5 SCALE-INVARIANT 5-FOLD GROUP-OOF (NO_PPM_NO_DESC, gate mlib<0.65) ===", flush=True)
    out = {}
    for k in ("lr_c005", "lr_c01", "pair_c002", "pair_c005", "xgb_v5", "lgb_v5", "ens_pair_lr", "ens_lin_tree", "ens_pair_lgb"):
        ev = eval_predictions(tmp, k, gate_mlib=0.65)
        out[k] = ev
        print(f"  [{k:12s}] Overall={ev['overall']:.5f} | C1={ev['c1']:.5f} | C2={ev['c2']:.5f} (H25={ev['c2_hit25']:.1f}%) | C3={ev['c3']:.5f} (H25={ev['c3_hit25']:.1f}%) | LB50={ev['lb_50_25_25']:.5f}", flush=True)

    # Top feature weights of Pairwise LR
    w_mean = np.mean(pair_ws, axis=0)
    top_idx = np.argsort(-np.abs(w_mean))[:15]
    print("\n[v5-rank] Top 15 Pairwise-LR weights:")
    for i in top_idx:
        print(f"  {feat_cols[i]:22s}: {w_mean[i]:+.4f}")

    out_p = val_dir / "union_metaranker_v5_oof.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n[done] Saved -> {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
