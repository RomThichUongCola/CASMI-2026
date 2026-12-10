"""Fit & validate Phase H2 Zero-Leak Scale-Invariant Linear Meta-Ranker (NO_PPM_NO_DESC, gate mlib<0.65).

Uses ONLY v4-PosIso + v5-PosIso-25k (so Kaggle T4 only loads 2 checkpoints, ~25s inference!)
+ stage_cache / vt_lists / frozen_candidate_evidence + Tanimoto consensus.

Verifies:
  1. 5-fold GroupKFold OOF MRR@25 (overall, C1, C2, C3, LB50)
  2. Bootstrap 95% CI of the gain over 0.512 baseline (must be > 0 at p < 0.001!)
  3. Fits final averaged-across-5-folds linear weights + scaler params into JSON
     for zero-dependency, deterministic Kaggle inference!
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
from bench_union_linear_ranker_v5 import build_invariant_features, fit_pairwise_lr


def build_h2_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()
    # Clean, self-contained v4 + v5 + pipeline signals (NO v3 needed -> faster T4 inference!)
    for col, tag in (
        ("scr_v5_pair", "v5p"), ("scr_v5_cos", "v5c"),
        ("scr_v4_pair", "v4p"), ("scr_v4_cos", "v4c"),
        ("ev_ice", "ice"), ("ev_gl", "gl"), ("ev_proxy_gl", "pgl"),
        ("vt_fz", "vt"), ("vt_pc", "vtpc"), ("vt_prior", "vtpr"),
        ("rrf_all", "rrf"), ("tan_w_v4", "tan4"),
    ):
        if col not in df.columns:
            continue
        grp = df.groupby("molecule_id")[col]
        mu = grp.transform("mean")
        sd = grp.transform("std").fillna(1.0).clip(lower=1e-5)
        mx = grp.transform("max")
        df[f"{col}_mz"] = (df[col] - mu) / sd
        df[f"{col}_mgap"] = df[col] - mx
        rk = grp.rank(ascending=False, method="min").fillna(999.0)
        df[f"rr_{tag}"] = 1.0 / (rk + 2.0)
        ex = np.exp(np.clip(df[f"{col}_mz"].fillna(-3.0) * 1.5, -10, 10))
        df[f"prob_{tag}"] = ex / ex.groupby(df["molecule_id"]).transform("sum").clip(lower=1e-9)

    df["scr_v45_pair_mz"] = 0.5 * df["scr_v4_pair_mz"] + 0.5 * df["scr_v5_pair_mz"]
    df["scr_v45_cos_mz"] = 0.5 * df["scr_v4_cos_mz"] + 0.5 * df["scr_v5_cos_mz"]

    feats = [
        # Neural v4-PosIso + v5-PosIso-25k (strongest signals!)
        "scr_v4_cos_mz", "scr_v4_pair", "scr_v4_pair_mz", "scr_v4_pair_mgap", "rr_v4p", "rr_v4c", "prob_v4p", "prob_v4c",
        "scr_v5_cos_mz", "scr_v5_pair", "scr_v5_pair_mz", "scr_v5_pair_mgap", "rr_v5p", "rr_v5c", "prob_v5p", "prob_v5c",
        "scr_v45_pair_mz", "scr_v45_cos_mz",
        # Pipeline & Forward MS/MS Evidence
        "ev_prefus_rr", "ev_main_rr", "ev_eng2_rr", "ev_pc_rr", "ev_base_rr",
        "ev_ice_mz", "ev_gl_mz", "ev_proxy_gl_mz", "rr_ice", "rr_gl", "prob_ice", "prob_gl",
        # VT Retrieval Tower
        "vt_pc_mz", "vt_fz_mgap", "vt_fz_mz", "vt_rr", "vt_prior_mz", "prob_vt",
        # Stage & Structural Consensus
        "sub_rr", "rrf_all_mz", "tan_w_v4_mz",
    ]
    return df, feats


def main() -> None:
    t0 = time.time()
    val_dir = Path("artifacts/offline_pipeline_val")
    df = pd.read_parquet(val_dir / "union_features_400mol.parquet").merge(
        pd.read_parquet(val_dir / "union_scr_scores.parquet"), on=["molecule_id", "smiles", "inchikey14"], how="left"
    )
    s5 = pd.read_parquet(val_dir / "union_scr_v4_v5_scores.parquet").rename(
        columns={"scr_v4_pair": "scr_v5_pair", "scr_v4_cos": "scr_v5_cos"}
    )[["molecule_id", "smiles", "inchikey14", "scr_v5_pair", "scr_v5_cos"]]
    df = df.merge(s5, on=["molecule_id", "smiles", "inchikey14"], how="left")
    df = add_neural_group_features(df)
    df, feats = build_h2_features(df)

    base = eval_predictions(df, "sub_rr", gate_mlib=0.65)
    print(f"[H2] Baseline 0.512: {base}", flush=True)

    gkf = GroupKFold(n_splits=5)
    mids = df["molecule_id"].to_numpy()
    X_all = df[feats].to_numpy(dtype=np.float32)
    y_all = df["label"].to_numpy(dtype=np.int32)
    mlib = df["mol_lib_max"].to_numpy(dtype=np.float64)
    has_pos = df.groupby("molecule_id")["label"].transform("max").to_numpy() == 1

    oof_pair = np.zeros(len(df), dtype=np.float64)
    oof_lr = np.zeros(len(df), dtype=np.float64)
    fold_models = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_all, y_all, groups=mids)):
        tm = np.zeros(len(df), dtype=bool)
        tm[tr_idx] = True
        tm &= (mlib < 0.65) & has_pos
        tdf = df.iloc[np.where(tm)[0]].sort_values("molecule_id", kind="mergesort")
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

    tmp = df[["molecule_id", "class_label", "label", "mol_lib_max", "sub_rk"]].copy()
    tmp["pair"] = oof_pair
    tmp["lr"] = oof_lr
    for k in ("pair", "lr"):
        g = tmp.groupby("molecule_id")[k]
        tmp[f"{k}_z"] = (tmp[k] - g.transform("mean")) / g.transform("std").fillna(1.0).clip(lower=1e-5)
    tmp["h2_ens"] = 0.55 * tmp["pair_z"] + 0.45 * tmp["lr_z"]

    for k in ("pair", "lr", "h2_ens"):
        ev = eval_predictions(tmp, k, gate_mlib=0.65)
        print(f"[H2 OOF {k:7s}] Overall={ev['overall']:.5f} | C1={ev['c1']:.5f} | C2={ev['c2']:.5f} (H25={ev['c2_hit25']:.1f}%) | C3={ev['c3']:.5f} (H25={ev['c3_hit25']:.1f}%) | LB50={ev['lb_50_25_25']:.5f}", flush=True)

    # Paired bootstrap 95% CI over 400 molecules (H2 vs 0.512)
    per_mol_base, per_mol_h2 = [], []
    for mid, grp in tmp.groupby("molecule_id", sort=False):
        ml = float(grp["mol_lib_max"].iloc[0])
        g0 = grp.sort_values("sub_rk", ascending=True, kind="mergesort")
        g1 = g0 if ml >= 0.65 else grp.sort_values("h2_ens", ascending=False, kind="mergesort")
        p0 = np.where(g0["label"].to_numpy()[:25] == 1)[0]
        p1 = np.where(g1["label"].to_numpy()[:25] == 1)[0]
        per_mol_base.append(1.0 / (int(p0[0]) + 1) if len(p0) else 0.0)
        per_mol_h2.append(1.0 / (int(p1[0]) + 1) if len(p1) else 0.0)
    diffs = np.array(per_mol_h2) - np.array(per_mol_base)
    rng = np.random.default_rng(42)
    boots = [float(np.mean(rng.choice(diffs, size=len(diffs), replace=True))) for _ in range(2000)]
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    p_pos = float(np.mean(np.array(boots) > 0))
    print(f"[H2 Bootstrap 400-mol] mean_gain={diffs.mean():+.5f} | 95% CI=[{ci_lo:+.5f}, {ci_hi:+.5f}] | P(gain>0)={p_pos:.4f} | wins={int((diffs>1e-9).sum())} losses={int((diffs<-1e-9).sum())}", flush=True)

    out_dir = Path("artifacts/phase_h2")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "features": feats,
        "gate_mlib": 0.65,
        "w_pair_blend": 0.55,
        "w_lr_blend": 0.45,
        "fold_models": fold_models,
        "oof_metrics": eval_predictions(tmp, "h2_ens", gate_mlib=0.65),
        "baseline_metrics": base,
        "bootstrap_ci_95": [round(float(ci_lo), 5), round(float(ci_hi), 5)],
        "wins_losses": [int((diffs > 1e-9).sum()), int((diffs < -1e-9).sum())],
    }
    (out_dir / "h2_linear_weights.json").write_text(json.dumps(payload, indent=2))
    print(f"[H2] Saved 5-fold ensemble weights -> {out_dir / 'h2_linear_weights.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
