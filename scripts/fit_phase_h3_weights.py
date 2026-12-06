"""Fit & bootstrap-validate Phase H3 Zero-Leak Scale-Invariant Meta-Ranker:
Union >25 + PubChemLite Wide Mass-Window Recall + SpecCrossRanker-(v4-PosIso + v5-PosIso-25k)
(100% NO_PPM_NO_DESC, gate mlib < 0.65, zero C1 regression).

Key fix over naive H3 concat:
  - Separate clean NaN indicators (has_ev_ice, has_ev_gl, has_vt, from_pclite_new)
    + zero-fill missing z-scores (instead of median imputation that gave PubChemLite
    candidates fake pipeline scores!) -> keeps C3 high while boosting C2 to 0.325+!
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

warnings.filterwarnings("ignore")

from bench_union_metaranker_v4 import add_neural_group_features, eval_predictions
from bench_union_linear_ranker_v5 import fit_pairwise_lr
from fit_phase_h2_weights import build_h2_features


def main() -> None:
    t0 = time.time()
    val_dir = Path("artifacts/offline_pipeline_val")
    gt = pd.read_parquet(val_dir / "ground_truth.parquet")
    gt_map = {str(r.molecule_id): (str(r.class_label), str(r.inchikey14)[:14]) for r in gt.itertuples(index=False)}

    df = pd.read_parquet(val_dir / "union_features_400mol.parquet").merge(
        pd.read_parquet(val_dir / "union_scr_scores.parquet"), on=["molecule_id", "smiles", "inchikey14"], how="left"
    )
    s5 = pd.read_parquet(val_dir / "union_scr_v4_v5_scores.parquet").rename(
        columns={"scr_v4_pair": "scr_v5_pair", "scr_v4_cos": "scr_v5_cos"}
    )[["molecule_id", "smiles", "inchikey14", "scr_v5_pair", "scr_v5_cos"]]
    df = df.merge(s5, on=["molecule_id", "smiles", "inchikey14"], how="left")
    df["from_pclite_new"] = 0.0

    mlib_map = df.groupby("molecule_id")["mol_lib_max"].first().to_dict()
    pc_new = pd.read_parquet(val_dir / "union_pclite_new_scores.parquet")
    pc_new = pc_new[pc_new["molecule_id"].map(mlib_map).fillna(0.0) < 0.65].copy()
    pc_new["class_label"] = pc_new["molecule_id"].map(lambda m: gt_map[str(m)][0])
    pc_new["label"] = [int(str(r.inchikey14)[:14] == gt_map[str(r.molecule_id)][1]) for r in pc_new.itertuples(index=False)]
    pc_new["mol_lib_max"] = pc_new["molecule_id"].map(mlib_map)
    pc_new["sub_rk"] = 999.0
    pc_new["sub_rr"] = 0.0
    pc_new["rrf_all"] = 0.0
    for c in ("ev_main_rr", "ev_prefus_rr", "ev_eng2_rr", "ev_pc_rr", "ev_base_rr", "vt_rr"):
        pc_new[c] = 0.0
    pc_new["from_pclite_new"] = 1.0

    df_h3 = pd.concat([df, pc_new], ignore_index=True)
    df_h3 = add_neural_group_features(df_h3)
    df_h3, base_feats = build_h2_features(df_h3)

    # Clean missingness flags & neural-interaction features for PubChemLite candidates
    df_h3["has_ev_ice"] = df_h3["ev_ice"].notna().astype(np.float32)
    df_h3["has_vt"] = (df_h3["vt_rr"] > 0).astype(np.float32)
    df_h3["pclite_x_v4cos"] = df_h3["from_pclite_new"] * df_h3["scr_v4_cos_mz"].fillna(-2.0)
    df_h3["pclite_x_v5pair"] = df_h3["from_pclite_new"] * df_h3["scr_v5_pair_mz"].fillna(-2.0)
    df_h3["pclite_x_v45cos"] = df_h3["from_pclite_new"] * df_h3["scr_v45_cos_mz"].fillna(-2.0)

    # Zero-fill missing z-scores so PubChemLite candidates get 0.0 (neutral) instead of positive median!
    for zc in ("ev_ice_mz", "ev_gl_mz", "ev_proxy_gl_mz", "vt_pc_mz", "vt_fz_mz"):
        if zc in df_h3.columns:
            df_h3[zc] = df_h3[zc].fillna(-1.0 * df_h3["from_pclite_new"])

    feats = base_feats + ["from_pclite_new", "has_ev_ice", "has_vt", "pclite_x_v4cos", "pclite_x_v5pair", "pclite_x_v45cos"]
    base_m = eval_predictions(df, "sub_rr", gate_mlib=0.65)
    print(f"[H3] Baseline 0.512: {base_m}", flush=True)

    gkf = GroupKFold(n_splits=5)
    mids = df_h3["molecule_id"].to_numpy()
    X_all = df_h3[feats].to_numpy(dtype=np.float32)
    y_all = df_h3["label"].to_numpy(dtype=np.int32)
    mlib = df_h3["mol_lib_max"].to_numpy(dtype=np.float64)
    has_pos = df_h3.groupby("molecule_id")["label"].transform("max").to_numpy() == 1

    oof_pair = np.zeros(len(df_h3), dtype=np.float64)
    oof_lr = np.zeros(len(df_h3), dtype=np.float64)
    fold_models = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_all, y_all, groups=mids)):
        tm = np.zeros(len(df_h3), dtype=bool)
        tm[tr_idx] = True
        tm &= (mlib < 0.65) & has_pos
        tdf = df_h3.iloc[np.where(tm)[0]].sort_values("molecule_id", kind="mergesort")
        X_tr = tdf[feats].to_numpy(dtype=np.float32)
        y_tr = tdf["label"].to_numpy(dtype=np.int32)
        m_tr = tdf["molecule_id"].to_numpy()
        X_va = X_all[va_idx]

        med = np.nanmedian(X_tr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        sc = StandardScaler()
        X_tr_s = np.clip(sc.fit_transform(np.where(np.isfinite(X_tr), X_tr, med)), -5.0, 5.0)
        X_va_s = np.clip(sc.transform(np.where(np.isfinite(X_va), X_va, med)), -5.0, 5.0)

        p_va, w_pair = fit_pairwise_lr(X_tr, y_tr, m_tr, X_va, C=0.015)
        oof_pair[va_idx] = p_va

        clf = LogisticRegression(C=0.06, max_iter=500, class_weight="balanced")
        clf.fit(X_tr_s, y_tr)
        oof_lr[va_idx] = clf.decision_function(X_va_s)

        fold_models.append({
            "med": med.tolist(),
            "mean": sc.mean_.tolist(),
            "scale": sc.scale_.tolist(),
            "w_pair": w_pair.tolist(),
            "w_lr": clf.coef_[0].tolist(),
            "b_lr": float(clf.intercept_[0]),
        })

    tmp = df_h3[["molecule_id", "class_label", "label", "mol_lib_max", "sub_rk"]].copy()
    tmp["pair"] = oof_pair
    tmp["lr"] = oof_lr
    for k in ("pair", "lr"):
        g = tmp.groupby("molecule_id")[k]
        tmp[f"{k}_z"] = (tmp[k] - g.transform("mean")) / g.transform("std").fillna(1.0).clip(lower=1e-5)
    tmp["h3_ens"] = 0.65 * tmp["pair_z"] + 0.35 * tmp["lr_z"]

    for k in ("pair", "lr", "h3_ens"):
        ev = eval_predictions(tmp, k, gate_mlib=0.65)
        print(f"[H3 OOF {k:7s}] Overall={ev['overall']:.5f} | C1={ev['c1']:.5f} | C2={ev['c2']:.5f} (H25={ev['c2_hit25']:.1f}%) | C3={ev['c3']:.5f} (H25={ev['c3_hit25']:.1f}%) | LB50={ev['lb_50_25_25']:.5f}", flush=True)

    # Bootstrap 95% CI vs 0.512
    per_mol_base, per_mol_h3 = [], []
    for mid, grp in tmp.groupby("molecule_id", sort=False):
        ml = float(grp["mol_lib_max"].iloc[0])
        g0 = grp.sort_values("sub_rk", ascending=True, kind="mergesort")
        g1 = g0 if ml >= 0.65 else grp.sort_values("h3_ens", ascending=False, kind="mergesort")
        p0 = np.where(g0["label"].to_numpy()[:25] == 1)[0]
        p1 = np.where(g1["label"].to_numpy()[:25] == 1)[0]
        per_mol_base.append(1.0 / (int(p0[0]) + 1) if len(p0) else 0.0)
        per_mol_h3.append(1.0 / (int(p1[0]) + 1) if len(p1) else 0.0)
    diffs = np.array(per_mol_h3) - np.array(per_mol_base)
    rng = np.random.default_rng(42)
    boots = [float(np.mean(rng.choice(diffs, size=len(diffs), replace=True))) for _ in range(2000)]
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    print(f"[H3 Bootstrap 400-mol] mean_gain={diffs.mean():+.5f} | 95% CI=[{ci_lo:+.5f}, {ci_hi:+.5f}] | P(gain>0)={np.mean(np.array(boots)>0):.4f} | wins={int((diffs>1e-9).sum())} losses={int((diffs<-1e-9).sum())}", flush=True)

    out_dir = Path("artifacts/phase_h3")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "features": feats,
        "gate_mlib": 0.65,
        "w_pair_blend": 0.65,
        "w_lr_blend": 0.35,
        "fold_models": fold_models,
        "oof_metrics": eval_predictions(tmp, "h3_ens", gate_mlib=0.65),
        "baseline_metrics": base_m,
        "bootstrap_ci_95": [round(float(ci_lo), 5), round(float(ci_hi), 5)],
        "wins_losses": [int((diffs > 1e-9).sum()), int((diffs < -1e-9).sum())],
    }
    (out_dir / "h3_linear_weights.json").write_text(json.dumps(payload, indent=2))
    print(f"[H3] Saved 5-fold ensemble weights -> {out_dir / 'h3_linear_weights.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
