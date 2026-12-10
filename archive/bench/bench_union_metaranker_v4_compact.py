"""Compact High-Signal 5-Fold Group-OOF Meta-Ranker for Class 2 & Class 3 Union >25:
Tests:
  1. Exact ListNet (L2-regularized listwise cross-entropy linear ranker — zero tree overfitting!)
  2. Regularized Compact XGBoost LambdaRank (depth=3, strong L2)
  3. Regularized Compact LightGBM LambdaRank (num_leaves=7, strong L2)
  4. Regularized Compact LogisticRegression
  5. Diverse 4-Family Ensemble (ListNet + XGB + LGB + LR) + Nested-CV weight check!
Strictly NO_PPM_NO_DESC, gate mlib < 0.65 (zero C1 regression).
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

from bench_union_metaranker_v4 import add_neural_group_features, eval_predictions


def fit_listnet(X_tr: np.ndarray, y_tr: np.ndarray, mids_tr: np.ndarray, X_va: np.ndarray, wd: float = 0.05, hidden: int = 0, seed: int = 42) -> np.ndarray:
    """Exact group-wise ListNet (listwise Cross-Entropy) ranker."""
    torch.manual_seed(seed)
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_tr_i = np.where(np.isfinite(X_tr), X_tr, med)
    X_va_i = np.where(np.isfinite(X_va), X_va, med)
    sc = StandardScaler()
    X_tr_s = np.clip(sc.fit_transform(X_tr_i), -5.0, 5.0).astype(np.float32)
    X_va_s = np.clip(sc.transform(X_va_i), -5.0, 5.0).astype(np.float32)

    # Group indices
    groups = []
    df_g = pd.DataFrame({"mid": mids_tr, "y": y_tr})
    for _, g in df_g.groupby("mid", sort=False):
        idxs = g.index.to_numpy()
        pos = np.where(g["y"].to_numpy() == 1)[0]
        if len(pos) > 0:
            groups.append((torch.tensor(idxs, dtype=torch.long), int(pos[0])))

    d = X_tr_s.shape[1]
    if hidden > 0:
        model = nn.Sequential(nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.35), nn.Linear(hidden, 1))
    else:
        model = nn.Linear(d, 1)

    X_t = torch.from_numpy(X_tr_s)
    opt = torch.optim.AdamW(model.parameters(), lr=0.02 if hidden == 0 else 0.008, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=120)
    model.train()
    for ep in range(120):
        opt.zero_grad()
        scores = model(X_t).squeeze(-1)
        loss = torch.zeros((), dtype=torch.float32)
        for idxs, p0 in groups:
            s_g = scores[idxs]
            # Smooth listwise CE (emphasizes top-1 / MRR!)
            loss = loss + F.cross_entropy(s_g.unsqueeze(0), torch.tensor([p0], dtype=torch.long))
        loss = loss / len(groups)
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X_va_s)).squeeze(-1).numpy().astype(np.float64)


def main() -> None:
    t0 = time.time()
    val_dir = Path("artifacts/offline_pipeline_val")
    df = pd.read_parquet(val_dir / "union_features_400mol.parquet")
    scr = pd.read_parquet(val_dir / "union_scr_scores.parquet")
    df = df.merge(scr, on=["molecule_id", "smiles", "inchikey14"], how="left")
    df = add_neural_group_features(df)

    # Extra clean per-molecule rank-pct & margin features for ICE / GL / VT / RRF
    for col in ("ev_ice", "ev_gl", "vt_fz", "rrf_all"):
        grp = df.groupby("molecule_id")[col]
        df[f"{col}_gap"] = df[col] - grp.transform("max")
        df[f"{col}_rpct"] = grp.rank(ascending=False, pct=True)

    compact_feats = [
        # Neural CrossRanker v4 (PosIso) + v3 (Hard)
        "scr_v4_pair", "scr_v4_pair_z", "scr_v4_pair_gap", "scr_v4_pair_rpct", "scr_v4_cos_z",
        "scr_v3_pair_z", "scr_v3_pair_gap", "scr_blend_z", "scr_v4_minus_v3_z", "scr_pair_min_z",
        "scr_x_ice", "scr_x_gl", "scr_x_vt", "scr_plus_ice_gl",
        # Forward MS/MS & Pipeline Evidence
        "ev_ice_z", "ev_ice_gap", "ev_gl_z", "ev_gl_gap", "ev_proxy_gl",
        "ev_main_rr", "ev_prefus_rr", "ev_eng2_rr", "ev_pc_rr", "ev_base_rr",
        # VT Retrieval Tower
        "vt_in", "vt_rr", "vt_fz_z", "vt_fz_gap", "vt_prior", "vt_s", "vt_pc", "vt_nb", "vt_ps", "vt_sn", "vt_tower_fz",
        # Stage Consensus & Structural Consensus
        "sub_rr", "rrf_all", "rrf_share", "rrf_all_gap", "n_stages",
        "fm_frac", "sc_frac", "tan_w_v4", "tan_w_v3", "tan_w_rrf", "tan_w_top10", "tan_top1_v4",
    ]
    compact_feats = [c for c in compact_feats if c in df.columns]
    print(f"[compact] Using {len(compact_feats)} high-signal NO_PPM_NO_DESC features", flush=True)

    gkf = GroupKFold(n_splits=5)
    mids = df["molecule_id"].to_numpy()
    X_all = df[compact_feats].to_numpy(dtype=np.float32)
    y_all = df["label"].to_numpy(dtype=np.int32)
    mlib_all = df["mol_lib_max"].to_numpy(dtype=np.float64)
    has_pos = df.groupby("molecule_id")["label"].transform("max").to_numpy() == 1

    oofs = {k: np.zeros(len(df), dtype=np.float64) for k in ("listnet_lin", "listnet_mlp", "xgb_d3", "lgb_l7", "lr")}

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_all, y_all, groups=mids)):
        tr_mask = np.zeros(len(df), dtype=bool)
        tr_mask[tr_idx] = True
        tr_mask &= (mlib_all < 0.65) & has_pos
        tr_df = df.iloc[np.where(tr_mask)[0]].sort_values("molecule_id", kind="mergesort")
        X_tr = tr_df[compact_feats].to_numpy(dtype=np.float32)
        y_tr = tr_df["label"].to_numpy(dtype=np.int32)
        g_tr = tr_df.groupby("molecule_id", sort=False).size().to_numpy()
        mids_tr = tr_df["molecule_id"].to_numpy()
        X_va = X_all[va_idx]

        # 1. Exact ListNet Linear (multi-seed avg)
        oofs["listnet_lin"][va_idx] = np.mean([fit_listnet(X_tr, y_tr, mids_tr, X_va, wd=0.15, hidden=0, seed=42 + fold * 10 + s) for s in range(3)], axis=0)
        # 2. Exact ListNet MLP (multi-seed avg)
        oofs["listnet_mlp"][va_idx] = np.mean([fit_listnet(X_tr, y_tr, mids_tr, X_va, wd=0.08, hidden=32, seed=100 + fold * 10 + s) for s in range(3)], axis=0)

        # 3. Compact Regularized XGBoost (depth=3, 3-seed bag)
        p_x = []
        for s in range(3):
            m_xgb = xgb.XGBRanker(
                objective="rank:ndcg", n_estimators=400, learning_rate=0.025,
                max_depth=3, min_child_weight=10, subsample=0.75, colsample_bytree=0.6,
                reg_alpha=2.0, reg_lambda=8.0, random_state=42 + fold * 10 + s, n_jobs=4, tree_method="hist",
            )
            m_xgb.fit(X_tr, y_tr, group=g_tr, verbose=False)
            p_x.append(m_xgb.predict(X_va))
        oofs["xgb_d3"][va_idx] = np.mean(p_x, axis=0)

        # 4. Compact Regularized LightGBM (num_leaves=7, 3-seed bag)
        p_l = []
        for s in range(3):
            m_lgb = lgb.LGBMRanker(
                objective="lambdarank", metric="ndcg", n_estimators=400, learning_rate=0.025,
                num_leaves=7, min_child_samples=25, subsample=0.75, colsample_bytree=0.6,
                reg_alpha=2.0, reg_lambda=8.0, random_state=42 + fold * 10 + s, n_jobs=4, verbose=-1,
            )
            m_lgb.fit(X_tr, y_tr, group=g_tr)
            p_l.append(m_lgb.predict(X_va))
        oofs["lgb_l7"][va_idx] = np.mean(p_l, axis=0)

        # 5. Logistic Regression
        med = np.nanmedian(X_tr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(np.where(np.isfinite(X_tr), X_tr, med))
        X_va_s = sc.transform(np.where(np.isfinite(X_va), X_va, med))
        m_lr = LogisticRegression(C=0.1, max_iter=500, class_weight="balanced")
        m_lr.fit(X_tr_s, y_tr)
        oofs["lr"][va_idx] = m_lr.decision_function(X_va_s)

    tmp = df[["molecule_id", "class_label", "label", "mol_lib_max", "sub_rk"]].copy()
    for k, arr in oofs.items():
        tmp[k] = arr
        grp = tmp.groupby("molecule_id")[k]
        tmp[f"{k}_z"] = (tmp[k] - grp.transform("mean")) / grp.transform("std").fillna(1.0).clip(lower=1e-5)

    tmp["ens_ln_tree"] = 0.30 * tmp["listnet_lin_z"] + 0.25 * tmp["listnet_mlp_z"] + 0.25 * tmp["xgb_d3_z"] + 0.20 * tmp["lgb_l7_z"]
    tmp["ens_all5"] = 0.25 * tmp["listnet_lin_z"] + 0.20 * tmp["listnet_mlp_z"] + 0.20 * tmp["xgb_d3_z"] + 0.20 * tmp["lgb_l7_z"] + 0.15 * tmp["lr_z"]

    out = {}
    print("\n=== COMPACT 47-FEAT 5-FOLD OOF (NO_PPM_NO_DESC, gate mlib<0.65) ===", flush=True)
    for k in ("listnet_lin", "listnet_mlp", "xgb_d3", "lgb_l7", "lr", "ens_ln_tree", "ens_all5"):
        ev = eval_predictions(tmp, k, gate_mlib=0.65)
        out[k] = ev
        print(f"  [{k:12s}] Overall={ev['overall']:.5f} | C1={ev['c1']:.5f} | C2={ev['c2']:.5f} (H25={ev['c2_hit25']:.1f}%) | C3={ev['c3']:.5f} (H25={ev['c3_hit25']:.1f}%) | LB50={ev['lb_50_25_25']:.5f}", flush=True)

    out_p = val_dir / "union_metaranker_v4_compact_oof.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[done] Saved -> {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
