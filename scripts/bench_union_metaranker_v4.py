"""5-Fold GroupKFold OOF Benchmark for Class 2 & Class 3 Union >25 Meta-Reranking
with SpecCrossRanker-v3-Hard + SpecCrossRanker-v4-PosIso (100% NO_PPM_NO_DESC, safe C1 gate mlib < 0.65).

Tests ablation ladder:
  0. Baseline 0.512 (submission.csv)
  1. Union >25 without SCR (stage + VT + evidence + Tanimoto)
  2. Union >25 + v3_hard
  3. Union >25 + v4_posiso
  4. Union >25 + v3_hard + v4_posiso (+ delta v4-v3, z-scores, margins, neural-weighted Tanimoto)
  5. 4-Family Ensemble (XGBoost LambdaRank + LightGBM LambdaRank + CatBoost YetiRank + HistGB/LogReg)
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRanker, Pool


def eval_predictions(df: pd.DataFrame, score_col: str, gate_mlib: float = 0.65) -> dict:
    """Evaluate MRR@25 and Hit@25 per class; for mlib >= gate_mlib, preserve exact 0.512 submission.csv order."""
    by_cls = {"C1": [], "C2": [], "C3": []}
    hit_cls = {"C1": [], "C2": [], "C3": []}
    for mid, grp in df.groupby("molecule_id", sort=False):
        cls = str(grp["class_label"].iloc[0])
        mlib = float(grp["mol_lib_max"].iloc[0])
        if mlib >= gate_mlib:
            g_sorted = grp.sort_values("sub_rk", ascending=True, kind="mergesort")
        else:
            g_sorted = grp.sort_values(score_col, ascending=False, kind="mergesort")
        labels = g_sorted["label"].to_numpy()[:25]
        pos = np.where(labels == 1)[0]
        if len(pos) > 0:
            rk = int(pos[0]) + 1
            by_cls[cls].append(1.0 / rk)
            hit_cls[cls].append(1.0)
        else:
            by_cls[cls].append(0.0)
            hit_cls[cls].append(0.0)
    c1 = float(np.mean(by_cls["C1"]))
    c2 = float(np.mean(by_cls["C2"]))
    c3 = float(np.mean(by_cls["C3"]))
    ov = float(np.mean(by_cls["C1"] + by_cls["C2"] + by_cls["C3"]))
    lb_50_25_25 = 0.50 * c1 + 0.25 * c2 + 0.25 * c3
    return {
        "overall": round(ov, 5),
        "c1": round(c1, 5),
        "c2": round(c2, 5),
        "c3": round(c3, 5),
        "c2_hit25": round(100.0 * float(np.mean(hit_cls["C2"])), 1),
        "c3_hit25": round(100.0 * float(np.mean(hit_cls["C3"])), 1),
        "lb_50_25_25": round(lb_50_25_25, 5),
    }


def add_neural_group_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Per-molecule z-score, gap-to-max, rank-pct, softmax prob for v3 and v4
    for col in ("scr_v3_pair", "scr_v3_cos", "scr_v4_pair", "scr_v4_cos"):
        grp = df.groupby("molecule_id")[col]
        mu = grp.transform("mean")
        sd = grp.transform("std").fillna(1.0).clip(lower=1e-5)
        mx = grp.transform("max")
        df[f"{col}_z"] = (df[col] - mu) / sd
        df[f"{col}_gap"] = df[col] - mx
        df[f"{col}_rpct"] = grp.rank(ascending=False, pct=True)

    # Blend & positional-isomer delta features!
    df["scr_blend_z"] = 0.5 * df["scr_v3_pair_z"] + 0.5 * df["scr_v4_pair_z"]
    df["scr_blend_40_60_z"] = 0.4 * df["scr_v3_pair_z"] + 0.6 * df["scr_v4_pair_z"]
    df["scr_v4_minus_v3_z"] = df["scr_v4_pair_z"] - df["scr_v3_pair_z"]
    df["scr_v4_minus_v3_raw"] = df["scr_v4_pair"] - df["scr_v3_pair"]
    df["scr_pair_min_z"] = np.minimum(df["scr_v3_pair_z"], df["scr_v4_pair_z"])
    df["scr_pair_max_z"] = np.maximum(df["scr_v3_pair_z"], df["scr_v4_pair_z"])
    df["scr_cos_blend_z"] = 0.5 * df["scr_v3_cos_z"] + 0.5 * df["scr_v4_cos_z"]
    # Interaction with ICEBERG / GLACIER / VT
    df["scr_x_ice"] = df["scr_blend_z"] * df["ev_ice_z"].fillna(0.0)
    df["scr_x_gl"] = df["scr_blend_z"] * df["ev_gl_z"].fillna(0.0)
    df["scr_x_vt"] = df["scr_blend_z"] * df["vt_fz_z"].fillna(0.0)
    df["scr_plus_ice_gl"] = df["scr_blend_z"] + 0.5 * df["ev_ice_z"].fillna(0.0) + 0.5 * df["ev_gl_z"].fillna(0.0)

    # Neural-weighted Tanimoto consensus (how close is candidate to top v4 & v3 picks?)
    tan_w_v4 = np.zeros(len(df), dtype=np.float32)
    tan_w_v3 = np.zeros(len(df), dtype=np.float32)
    tan_top1_v4 = np.zeros(len(df), dtype=np.float32)
    fp_cache = {}
    for mid, grp in df.groupby("molecule_id", sort=False):
        idxs = grp.index.to_numpy()
        smis = grp["smiles"].tolist()
        fps = []
        for s in smis:
            if s not in fp_cache:
                m = Chem.MolFromSmiles(s)
                fp_cache[s] = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m is not None else None
            fps.append(fp_cache[s])
        v4z = grp["scr_v4_pair_z"].fillna(-3.0).to_numpy(dtype=np.float64)
        v3z = grp["scr_v3_pair_z"].fillna(-3.0).to_numpy(dtype=np.float64)
        w4 = np.exp(np.clip(v4z - v4z.max(), -10, 0))
        w4 /= w4.sum() + 1e-9
        w3 = np.exp(np.clip(v3z - v3z.max(), -10, 0))
        w3 /= w3.sum() + 1e-9
        top1_i = int(np.argmax(v4z))
        for i in range(len(idxs)):
            if fps[i] is None:
                continue
            sims = np.array([DataStructs.TanimotoSimilarity(fps[i], f) if f is not None else 0.0 for f in fps], dtype=np.float64)
            sims[i] = 0.0
            tan_w_v4[idxs[i]] = float(np.dot(sims, w4))
            tan_w_v3[idxs[i]] = float(np.dot(sims, w3))
            tan_top1_v4[idxs[i]] = float(sims[top1_i]) if i != top1_i else 1.0
    df["tan_w_v4"] = tan_w_v4
    df["tan_w_v3"] = tan_w_v3
    df["tan_top1_v4"] = tan_top1_v4
    return df


def run_oof_rankers(df: pd.DataFrame, feat_cols: list[str], tag: str) -> dict:
    # Train ONLY on non-C1 (or mlib < 0.65) molecules that actually have a positive in union,
    # and predict OOF on ALL molecules!
    gkf = GroupKFold(n_splits=5)
    mids = df["molecule_id"].to_numpy()

    oof_xgb = np.zeros(len(df), dtype=np.float64)
    oof_lgb = np.zeros(len(df), dtype=np.float64)
    oof_cat = np.zeros(len(df), dtype=np.float64)
    oof_lr = np.zeros(len(df), dtype=np.float64)

    X_all = df[feat_cols].to_numpy(dtype=np.float32)
    y_all = df["label"].to_numpy(dtype=np.int32)
    mlib_all = df["mol_lib_max"].to_numpy(dtype=np.float64)

    # Identify molecules that have a positive (for pairwise/listwise training)
    has_pos = df.groupby("molecule_id")["label"].transform("max").to_numpy() == 1

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_all, y_all, groups=mids)):
        # Filter training to mlib < 0.65 & has_pos (so ranker focuses 100% on C2/C3!)
        tr_mask = np.zeros(len(df), dtype=bool)
        tr_mask[tr_idx] = True
        tr_mask &= (mlib_all < 0.65) & has_pos
        tr_df = df.iloc[np.where(tr_mask)[0]].sort_values("molecule_id", kind="mergesort")
        X_tr = tr_df[feat_cols].to_numpy(dtype=np.float32)
        y_tr = tr_df["label"].to_numpy(dtype=np.int32)
        g_tr = tr_df.groupby("molecule_id", sort=False).size().to_numpy()
        qid_tr = tr_df["molecule_id"].astype("category").cat.codes.to_numpy()

        X_va = X_all[va_idx]

        # 1. XGBoost LambdaRank (NDCG)
        m_xgb = xgb.XGBRanker(
            objective="rank:ndcg",
            n_estimators=350,
            learning_rate=0.035,
            max_depth=4,
            min_child_weight=8,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42 + fold,
            n_jobs=4,
            tree_method="hist",
        )
        m_xgb.fit(X_tr, y_tr, group=g_tr, verbose=False)
        oof_xgb[va_idx] = m_xgb.predict(X_va)

        # 2. LightGBM LambdaRank
        m_lgb = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            n_estimators=350,
            learning_rate=0.035,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42 + fold,
            n_jobs=4,
            verbose=-1,
        )
        m_lgb.fit(X_tr, y_tr, group=g_tr)
        oof_lgb[va_idx] = m_lgb.predict(X_va)

        # 3. CatBoost YetiRank
        tr_pool = Pool(data=X_tr, label=y_tr, group_id=qid_tr)
        m_cat = CatBoostRanker(
            loss_function="YetiRank",
            iterations=500,
            learning_rate=0.04,
            depth=5,
            l2_leaf_reg=6.0,
            random_seed=42 + fold,
            verbose=0,
            thread_count=4,
        )
        m_cat.fit(tr_pool)
        oof_cat[va_idx] = m_cat.predict(X_va)

        # 4. Logistic Regression (L2, standardized, NaN -> median)
        med = np.nanmedian(X_tr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        X_tr_i = np.where(np.isfinite(X_tr), X_tr, med)
        X_va_i = np.where(np.isfinite(X_va), X_va, med)
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr_i)
        X_va_s = sc.transform(X_va_i)
        m_lr = LogisticRegression(C=0.2, max_iter=500, class_weight="balanced")
        m_lr.fit(X_tr_s, y_tr)
        oof_lr[va_idx] = m_lr.decision_function(X_va_s)

    # Per-molecule z-normalize each family before blending
    tmp = df[["molecule_id", "class_label", "label", "mol_lib_max", "sub_rk"]].copy()
    for name, arr in (("xgb", oof_xgb), ("lgb", oof_lgb), ("cat", oof_cat), ("lr", oof_lr)):
        tmp[name] = arr
        grp = tmp.groupby("molecule_id")[name]
        tmp[f"{name}_z"] = (tmp[name] - grp.transform("mean")) / grp.transform("std").fillna(1.0).clip(lower=1e-5)

    tmp["ens4"] = 0.35 * tmp["xgb_z"] + 0.30 * tmp["lgb_z"] + 0.25 * tmp["cat_z"] + 0.10 * tmp["lr_z"]
    tmp["ens3_tree"] = 0.40 * tmp["xgb_z"] + 0.30 * tmp["lgb_z"] + 0.30 * tmp["cat_z"]

    res = {}
    for m_col in ("xgb", "lgb", "cat", "lr", "ens3_tree", "ens4"):
        ev = eval_predictions(tmp, m_col, gate_mlib=0.65)
        res[m_col] = ev
        print(f"  [{tag:16s} | {m_col:9s}] Overall={ev['overall']:.5f} | C1={ev['c1']:.5f} | C2={ev['c2']:.5f} (H25={ev['c2_hit25']:.1f}%) | C3={ev['c3']:.5f} (H25={ev['c3_hit25']:.1f}%) | LB50={ev['lb_50_25_25']:.5f}", flush=True)
    return res


def main() -> None:
    t0 = time.time()
    val_dir = Path("artifacts/offline_pipeline_val")
    df = pd.read_parquet(val_dir / "union_features_400mol.parquet")
    scr = pd.read_parquet(val_dir / "union_scr_scores.parquet")
    df = df.merge(scr, on=["molecule_id", "smiles", "inchikey14"], how="left")
    df = add_neural_group_features(df)

    # Baseline 0.512
    base = eval_predictions(df, "sub_rr", gate_mlib=0.65)
    print(f"[BASELINE 0.512]          Overall={base['overall']:.5f} | C1={base['c1']:.5f} | C2={base['c2']:.5f} (H25={base['c2_hit25']:.1f}%) | C3={base['c3']:.5f} (H25={base['c3_hit25']:.1f}%) | LB50={base['lb_50_25_25']:.5f}", flush=True)
    # Zero-shot SCR baselines on Union >25
    for zcol in ("scr_v3_pair", "scr_v4_pair", "scr_blend_z"):
        ev = eval_predictions(df, zcol, gate_mlib=0.65)
        print(f"[ZERO-SHOT {zcol:13s}] Overall={ev['overall']:.5f} | C1={ev['c1']:.5f} | C2={ev['c2']:.5f} (H25={ev['c2_hit25']:.1f}%) | C3={ev['c3']:.5f} (H25={ev['c3_hit25']:.1f}%) | LB50={ev['lb_50_25_25']:.5f}", flush=True)

    meta_cols = {"molecule_id", "class_label", "smiles", "inchikey14", "label", "mol_lib_max"}
    all_num = [c for c in df.columns if c not in meta_cols and pd.api.types.is_numeric_dtype(df[c])]
    no_scr = [c for c in all_num if not c.startswith("scr_") and c not in ("tan_w_v4", "tan_w_v3", "tan_top1_v4")]
    plus_v3 = no_scr + [c for c in all_num if "v3" in c and "v4" not in c]
    plus_v4 = no_scr + [c for c in all_num if "v4" in c and "v3" not in c]
    plus_both = all_num

    print("\n=== 5-FOLD GROUP-OOF ABLATION LADDER (NO_PPM_NO_DESC, gate mlib<0.65) ===", flush=True)
    out = {"baseline_0512": base}
    for tag, cols in (
        ("1_NO_SCR", no_scr),
        ("2_PLUS_V3", plus_v3),
        ("3_PLUS_V4", plus_v4),
        ("4_PLUS_V3_V4", plus_both),
    ):
        print(f"\n--- {tag} ({len(cols)} features) ---", flush=True)
        out[tag] = run_oof_rankers(df, cols, tag)

    out_p = val_dir / "union_metaranker_v4_oof.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n[done] Saved OOF results -> {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
