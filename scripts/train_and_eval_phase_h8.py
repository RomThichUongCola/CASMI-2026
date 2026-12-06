"""Train & Validate Phase H8 Final Model Bundle (100% Class-Blind, 5-Fold Molecule-Grouped OOF):
  - Full Spectral-Library Lock (Stage-1 mol_lib_max >= 0.85 OR Stage-7 ExtLib2 promoted)
  - 3-Model Ensemble (0.40*PLR + 0.40*HGB + 0.20*5-seed PairwiseMLP) over:
      GLACIER + ICEBERG + Mol2Spec-DualMode-timsTOF-600k + SpecCrossRanker-(v4, v6, v7) + neural_fp + sub_inv_rk
  - Top-12 v7/m2s Outsiders with GLACIER + ICEBERG forward MS2 simulation
  - Unbiased PubChem 100M ±0.5ppm Wide Recall (Top-250 NP+PubMed Popularity + Top-150 Tanimoto)
      scored by Mol2Spec-DualMode-timsTOF-600k -> Top-4 -> Dual-Mode Promotion (GL > max_gl+0.03 OR Neg m2s > max_m2s+0.03) + Tail!
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

from bench_phase_h8_compact import (
    _eval_df,
    _fit_mlp_ensemble,
    _fit_plr,
    _pred_mlp_ensemble,
    _z_mol,
)

VAL_DIR = Path("/kaggle/input/casmi26-offline-pipeline-val")
WORK_DIR = Path("/workspace/c2c3_dev")


def main():
    t0 = time.time()
    gt = pd.read_parquet(VAL_DIR / "ground_truth.parquet")
    test_df = pd.read_parquet(VAL_DIR / "test.parquet")
    gt_map = dict(zip(gt["molecule_id"], gt["inchikey14"]))
    cls_map = dict(zip(gt["molecule_id"], gt["class_label"]))
    subc_map = dict(zip(gt["molecule_id"], gt["subclass"]))
    neg_mids = {str(m) for m, g in test_df.groupby("molecule_id") if all(str(a).endswith("-") for a in g["adduct"].tolist())}

    u = pd.read_parquet(WORK_DIR / "clean502525_union_features.parquet")
    gl_out = json.loads((WORK_DIR / "outsider_top12_gl_out.json").read_text())
    ice_out = json.loads((WORK_DIR / "outsider_top12_ice_out.json").read_text())
    gl_v = u["gl"].to_numpy(dtype=np.float64, copy=True)
    ice_v = u["ice"].to_numpy(dtype=np.float64, copy=True)
    for i, (m, s) in enumerate(zip(u["molecule_id"].tolist(), u["smiles"].tolist())):
        if np.isnan(gl_v[i]) and m in gl_out and gl_out[m].get(s) is not None:
            gl_v[i] = float(gl_out[m][s])
        if np.isnan(ice_v[i]) and m in ice_out and ice_out[m].get(s) is not None:
            ice_v[i] = float(ice_out[m][s])
    u["gl"] = gl_v
    u["ice"] = ice_v
    u["is_outsider"] = (u["sub_inv_rk"] == 0).astype(np.float32)

    u["v7_os"] = 0.50 * u["scr_v7_cos"].fillna(0) + 0.30 * u["scr_v7_pair"].fillna(0) + 0.20 * u["neural_fp"].fillna(0)
    u_top25 = u[u["is_outsider"] == 0]
    u_out12 = u[u["is_outsider"] == 1].sort_values("v7_os", ascending=False).groupby("molecule_id", sort=False).head(12)
    df = pd.concat([u_top25, u_out12], ignore_index=True)

    # Exact H8a features (compact, low-variance, high-SNR)
    new_cols = {}
    for col in ["scr_v4_cos", "scr_v4_pair", "scr_v6_cos", "scr_v6_pair", "scr_v7_cos", "scr_v7_pair",
                "m2s_frag", "m2s_nl", "m2s_comb", "neural_cos", "neural_fp", "neural_score", "ice", "gl"]:
        if col not in df.columns:
            df[col] = np.nan
        mu = df.groupby("molecule_id")[col].transform("mean")
        sd = df.groupby("molecule_id")[col].transform("std").fillna(1.0).replace(0.0, 1.0)
        new_cols[f"{col}_z"] = ((df[col] - mu) / sd).fillna(0.0)
        mx = df.groupby("molecule_id")[col].transform("max")
        new_cols[f"{col}_gap"] = (df[col] - mx).fillna(-2.0)
        rk = df.groupby("molecule_id")[col].rank(ascending=False, method="min").fillna(37.0)
        new_cols[f"{col}_rr"] = 1.0 / (rk + 1.0)
        new_cols[f"{col}_is1"] = (rk == 1.0).astype(np.float32)
    df = df.drop(columns=[k for k in new_cols if k in df.columns])
    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    df["sub_rr"] = np.where(df["is_outsider"] == 1, 1.0 / 31.0, 1.0 / (df["sub_rk"].clip(lower=1) + 1.0))
    df["sub_is1"] = ((df["is_outsider"] == 0) & (df["sub_rk"] == 1)).astype(np.float32)
    df["gl_missing"] = df["gl"].isna().astype(np.float32)
    df["ice_missing"] = df["ice"].isna().astype(np.float32)
    df["gl_ice_mean_z"] = 0.6 * df["gl_z"] + 0.4 * df["ice_z"]
    df["c_z"] = (df["scr_v4_cos_z"] + df["scr_v6_cos_z"] + df["scr_v7_cos_z"]) / 3.0
    df["p_z"] = (df["scr_v4_pair_z"] + df["scr_v6_pair_z"] + df["scr_v7_pair_z"]) / 3.0
    df["c_gap"] = (df["scr_v4_cos_gap"] + df["scr_v6_cos_gap"] + df["scr_v7_cos_gap"]) / 3.0
    df["c_rr"] = (df["sub_rr"] + df["gl_rr"] + df["ice_rr"] + df["neural_fp_rr"] + df["scr_v4_cos_rr"] + df["scr_v6_cos_rr"] + df["scr_v7_cos_rr"]) / 7.0
    df["n_rk1"] = (df["sub_is1"] + df["gl_is1"] + df["ice_is1"] + df["neural_fp_is1"] + df["scr_v4_cos_is1"] + df["scr_v6_cos_is1"] + df["scr_v7_cos_is1"]) / 7.0
    df["fwd_x"] = df["gl_ice_mean_z"] * df["c_z"]
    df["rank_x_gl"] = df["sub_inv_rk"] * df["gl_z"]
    df["fwd3_z"] = np.where(df["gl_missing"] > 0.5, df["m2s_comb_z"], 0.45 * df["gl_z"] + 0.30 * df["ice_z"] + 0.25 * df["m2s_comb_z"])
    df["fwd3_x"] = df["fwd3_z"] * df["c_z"]

    feat_compact = [
        "sub_inv_rk", "sub_rr", "is_outsider",
        "gl_z", "ice_z", "gl_gap", "ice_gap",
        "neural_fp_z", "neural_score_z",
        "c_z", "p_z", "c_gap", "c_rr", "n_rk1",
        "m2s_comb_z", "m2s_comb_gap",
    ]
    feat_rich = feat_compact + [
        "gl_missing", "ice_missing", "fwd_x", "rank_x_gl", "mol_lib_max",
        "m2s_frag_z", "m2s_nl_z", "fwd3_z", "fwd3_x",
    ]

    # 5-fold OOF evaluation
    lock = (df["mol_lib_max"] >= 0.85) | (df["extlib_promo"] == 1)
    unlocked_mids = df.loc[~lock, "molecule_id"].unique().tolist()
    y_cls = [cls_map[m] for m in unlocked_mids]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lmask = lock.to_numpy()
    oof = np.full(len(df), -1e9, dtype=np.float64)
    oof[lmask] = df.loc[lmask, "sub_inv_rk"].to_numpy() * 10.0

    for fold, (tr_i, va_i) in enumerate(skf.split(unlocked_mids, y_cls)):
        tr_mids = set(unlocked_mids[i] for i in tr_i)
        va_mids = set(unlocked_mids[i] for i in va_i)
        trm = (~lmask) & df["molecule_id"].isin(tr_mids).to_numpy()
        vam = (~lmask) & df["molecule_id"].isin(va_mids).to_numpy()

        Xtr_c = df.loc[trm, feat_compact].fillna(0.0).to_numpy(dtype=np.float64)
        Xtr_r = df.loc[trm, feat_rich].fillna(0.0).to_numpy(dtype=np.float64)
        ytr = df.loc[trm, "is_gt"].to_numpy(dtype=np.int32)
        gtr = df.loc[trm, "molecule_id"].to_numpy()
        Xva_c = df.loc[vam, feat_compact].fillna(0.0).to_numpy(dtype=np.float64)
        Xva_r = df.loc[vam, feat_rich].fillna(0.0).to_numpy(dtype=np.float64)
        mva = df.loc[vam, "molecule_id"]

        w_plr = _fit_plr(Xtr_c, ytr, gtr, C=0.05)
        z_plr = _z_mol(Xva_c @ w_plr, mva)
        hgb = HistGradientBoostingClassifier(max_iter=120, max_depth=3, learning_rate=0.04, l2_regularization=5.0, min_samples_leaf=25, random_state=42 + fold)
        hgb.fit(Xtr_r, ytr)
        z_hgb = _z_mol(hgb.predict_proba(Xva_r)[:, 1], mva)
        mlps = _fit_mlp_ensemble(Xtr_c, ytr, gtr)
        z_mlp = _z_mol(_pred_mlp_ensemble(mlps, Xva_c), mva)
        oof[vam] = 0.40 * z_plr + 0.40 * z_hgb + 0.20 * z_mlp

    df["oof_score"] = oof
    r_base, h_base = _eval_df(df, "oof_score", gt_map, cls_map, subc_map, neg_mids)
    print(f"[H8 Rerank Only             ] ALL={r_base['ALL']:.5f} | C1={r_base['C1']:.5f} | C2={r_base['C2']:.5f}(H={h_base['C2']}) | C3={r_base['C3']:.5f}(H={h_base['C3']}) | POS={r_base['C23_POS']:.4f} | NEG={r_base['C23_NEG']:.4f}(H={h_base['C23_NEG']})", flush=True)

    # Evaluate Unbiased PubChem 100M Top-4 (Mol2Spec-ranked) + Dual-Mode Promotion!
    pc_u = pd.read_parquet(WORK_DIR / "clean502525_pc100m_unbiased.parquet")
    pc_gl = json.loads((WORK_DIR / "pc100m_top8_gl_out.json").read_text())
    pc_u["gl"] = [float(pc_gl[m][s]) if (m in pc_gl and pc_gl[m].get(s) is not None) else np.nan for m, s in zip(pc_u["molecule_id"], pc_u["smiles"])]
    pc_top4 = pc_u.sort_values("m2s_comb", ascending=False).groupby("molecule_id", sort=False).head(4)
    pc_by_mid = {m: g for m, g in pc_top4.groupby("molecule_id", sort=False)}
    lock_mids = set(df.loc[lock, "molecule_id"].unique())

    for m2s_thr in (0.03, 0.05, 99.0):
        rows_f = []
        n_gl_p, n_m2s_p = 0, 0
        for mid, grp in df.groupby("molecule_id", sort=False):
            g_sorted = grp.sort_values("oof_score", ascending=False, kind="mergesort")
            iks, seen = [], set()
            for ik in g_sorted["ik14"].tolist():
                if ik not in seen:
                    seen.add(ik)
                    iks.append(ik)
            if mid not in lock_mids and mid in pc_by_mid:
                pg = pc_by_mid[mid]
                has_gl = grp["gl"].notna().any()
                max_gl = float(grp["gl"].max()) if has_gl else np.nan
                max_m2s = float(grp["m2s_comb"].max()) if grp["m2s_comb"].notna().any() else np.nan
                new_iks, promo_ik = [], None
                for _, r in pg.iterrows():
                    ik = r["ik14"]
                    if ik in seen:
                        continue
                    if promo_ik is None and has_gl and not np.isnan(r["gl"]) and float(r["gl"]) > max_gl + 0.03:
                        promo_ik = ik
                        n_gl_p += 1
                    elif promo_ik is None and (not has_gl) and not np.isnan(max_m2s) and not np.isnan(r["m2s_comb"]) and float(r["m2s_comb"]) > max_m2s + m2s_thr:
                        promo_ik = ik
                        n_m2s_p += 1
                    else:
                        new_iks.append(ik)
                base_iks = iks[:22]
                if promo_ik is not None:
                    base_iks = base_iks[:2] + [promo_ik] + base_iks[2:21]
                iks = base_iks + new_iks[:3]
            for rk, ik in enumerate(iks[:25]):
                rows_f.append({"molecule_id": mid, "ik14": ik, "s": 25.0 - rk})
        df_fin = pd.DataFrame(rows_f)
        rf, hf = _eval_df(df_fin, "s", gt_map, cls_map, subc_map, neg_mids)
        print(
            f"[H8+UnbPC100M(m2s_thr={m2s_thr:4.2f})] ALL={rf['ALL']:.5f} | C1={rf['C1']:.5f} | C2={rf['C2']:.5f}(H={hf['C2']}) | C3={rf['C3']:.5f}(H={hf['C3']}) | "
            f"POS={rf['C23_POS']:.4f} | NEG={rf['C23_NEG']:.4f}(H={hf['C23_NEG']}) | promo(gl={n_gl_p},m2s={n_m2s_p})",
            flush=True,
        )

    # Fit & Save final full-data Phase H8 model bundle!
    trm = ~lmask
    Xc = df.loc[trm, feat_compact].fillna(0.0).to_numpy(dtype=np.float64)
    Xr = df.loc[trm, feat_rich].fillna(0.0).to_numpy(dtype=np.float64)
    y = df.loc[trm, "is_gt"].to_numpy(dtype=np.int32)
    g = df.loc[trm, "molecule_id"].to_numpy()

    w_plr = _fit_plr(Xc, y, g, C=0.05)
    hgb = HistGradientBoostingClassifier(max_iter=120, max_depth=3, learning_rate=0.04, l2_regularization=5.0, min_samples_leaf=25, random_state=42)
    hgb.fit(Xr, y)
    mlps = _fit_mlp_ensemble(Xc, y, g)

    bundle = {
        "version": "phase_h8_mol2spec_dualmode",
        "feat_compact": feat_compact,
        "feat_rich": feat_rich,
        "plr_coef": w_plr.astype(np.float64),
        "hgb_model": hgb,
        "mlp_models": mlps,
        "weights": {"plr": 0.40, "hgb": 0.40, "mlp": 0.20},
    }
    out_p = WORK_DIR / "phase_h8_mol2spec_bundle.pkl"
    with open(out_p, "wb") as f:
        pickle.dump(bundle, f)
    print(f"[H8] Saved final bundle -> {out_p} ({out_p.stat().st_size/1024:.1f} KB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
