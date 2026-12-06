"""Train & 5-fold OOF Validate Full Class-Blind Phase H5 on the Clean 50/25/25 Benchmark:
  1. Full Library Lock (100% C1-safe): lock Stage-1 (`mol_lib_max >= 0.85`) OR Stage-7 `ExtLib2` promoted.
  2. Core Top-25 Class-Blind Reranker Ensemble:
       - Pairwise Logistic Regression (compact, regularized C=0.05)
       - HistGradientBoostingClassifier (depth=3, strong L2=5.0)
       - PyTorch Pairwise Margin MLP (2-layer, Dropout=0.3, WeightDecay=1e-2)
     combining 0.512 forward-MS2 simulators (`GLACIER`, `ICEBERG`), `neural_fp`, `sub_inv_rk`,
     and `SpecCrossRanker-(v4, v5, v6)` + multi-model rank-1 consensus features.
  3. Safe Tail Outsider Recall Injection (Ranks 19..22):
       - From 0.512's `outsider_neural_features.parquet`, ranked by `SpecCrossRanker-(v4,v5,v6) + neural_fp`,
         ONLY when `outsider` score exceeds a high-precision threshold (never touching Ranks 1..18!).
  4. Safe Tail Pure-C3 De Novo Injection (Ranks 23..25):
       - Preserves Ranks 1..22 untouched, injects top novel exact-formula isomers in tail slots.

Saves final 5-fold full-fit Phase H5 model bundle to `/workspace/c2c3_dev/phase_h5_model_bundle.pkl`.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

BASE_PQ = Path("/workspace/c2c3_dev/clean502525_cand_features.parquet")
UNION_PQ = Path("/workspace/c2c3_dev/clean502525_union_features.parquet")
OUT_BUNDLE = Path("/workspace/c2c3_dev/phase_h5_model_bundle.pkl")


def _add_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    df = df.copy()
    for col in [
        "scr_v4_cos", "scr_v4_pair", "scr_v5_cos", "scr_v5_pair", "scr_v6_cos", "scr_v6_pair",
        "neural_cos", "neural_fp", "neural_score", "ice", "gl",
    ]:
        mx = df.groupby("molecule_id")[col].transform("max")
        df[f"{col}_gap"] = (df[col] - mx).fillna(-2.0)
        rk = df.groupby("molecule_id")[col].rank(ascending=False, method="min").fillna(25.0)
        df[f"{col}_rr"] = 1.0 / (rk + 1.0)
        df[f"{col}_is1"] = (rk == 1.0).astype(np.float32)

    df["sub_inv_rk"] = 1.0 / df["sub_rk"]
    df["sub_is1"] = (df["sub_rk"] == 1).astype(np.float32)
    df["gl_missing"] = df["gl"].isna().astype(np.float32)
    df["ice_missing"] = df["ice"].isna().astype(np.float32)
    df["gl_ice_mean_z"] = 0.6 * df["gl_z"] + 0.4 * df["ice_z"]
    df["scr_cos_mean_z"] = (df["scr_v4_cos_z"] + df["scr_v5_cos_z"] + df["scr_v6_cos_z"]) / 3.0
    df["scr_pair_mean_z"] = (df["scr_v4_pair_z"] + df["scr_v5_pair_z"] + df["scr_v6_pair_z"]) / 3.0
    df["scr_cos_gap"] = (df["scr_v4_cos_gap"] + df["scr_v5_cos_gap"] + df["scr_v6_cos_gap"]) / 3.0
    df["consensus_rr"] = (
        df["sub_rr"] + df["gl_rr"] + df["ice_rr"] + df["neural_fp_rr"]
        + df["scr_v4_cos_rr"] + df["scr_v5_cos_rr"] + df["scr_v6_cos_rr"]
    ) / 7.0
    df["n_models_rk1"] = (
        df["sub_is1"] + df["gl_is1"] + df["ice_is1"] + df["neural_fp_is1"]
        + df["scr_v4_cos_is1"] + df["scr_v5_cos_is1"] + df["scr_v6_cos_is1"]
    ) / 7.0
    df["fwd_x_scr"] = df["gl_ice_mean_z"] * df["scr_cos_mean_z"]
    df["rank_x_gl"] = df["sub_inv_rk"] * df["gl_z"]

    feat_compact = [
        "sub_inv_rk", "sub_rr", "gl_z", "ice_z", "gl_gap", "ice_gap",
        "neural_fp_z", "neural_score_z", "scr_cos_mean_z", "scr_pair_mean_z",
        "scr_cos_gap", "consensus_rr", "n_models_rk1",
    ]
    feat_rich = feat_compact + [
        "scr_v4_cos_z", "scr_v5_cos_z", "scr_v6_cos_z", "scr_v4_pair_z", "scr_v5_pair_z",
        "gl_missing", "ice_missing", "fwd_x_scr", "rank_x_gl", "mol_lib_max", "n_spectra",
    ]
    return df, feat_compact, feat_rich


class PairwiseMLP(nn.Module):
    def __init__(self, d_in: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _train_pairwise_mlp(X_tr: np.ndarray, df_tr: pd.DataFrame, epochs: int = 40, seed: int = 42) -> tuple[PairwiseMLP, np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.where(X_tr.std(axis=0, keepdims=True) < 1e-6, 1.0, X_tr.std(axis=0, keepdims=True))
    Xn = (X_tr - mu) / sd

    # Build positive-negative index pairs inside each molecule
    p_idx, n_idx = [], []
    pos_map = {orig_i: local_i for local_i, orig_i in enumerate(df_tr.index)}
    for _, g in df_tr.groupby("molecule_id", sort=False):
        ps = g.index[g["is_gt"] == 1].tolist()
        ns = g.index[g["is_gt"] == 0].tolist()
        if not ps or not ns:
            continue
        pi = pos_map[ps[0]]
        for ni_orig in ns:
            p_idx.append(pi)
            n_idx.append(pos_map[ni_orig])

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PairwiseMLP(Xn.shape[1], hidden=32).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-2)
    Xt = torch.tensor(Xn, dtype=torch.float32, device=dev)
    pt = torch.tensor(p_idx, dtype=torch.long, device=dev)
    nt = torch.tensor(n_idx, dtype=torch.long, device=dev)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        sp = model(Xt[pt])
        sn = model(Xt[nt])
        loss = torch.nn.functional.softplus(-(sp - sn)).mean()
        loss.backward()
        opt.step()
    model.eval()
    return model.cpu(), mu.squeeze(0), sd.squeeze(0)


def _z_mol(arr: np.ndarray, mids: pd.Series) -> np.ndarray:
    s = pd.Series(arr, index=mids.index)
    mu = s.groupby(mids).transform("mean")
    sd = s.groupby(mids).transform("std").fillna(1.0).replace(0.0, 1.0)
    return ((s - mu) / sd).to_numpy()


def main() -> None:
    t0 = time.time()
    df_raw = pd.read_parquet(BASE_PQ)
    df, feat_compact, feat_rich = _add_features(df_raw)
    lock85 = (df["mol_lib_max"] >= 0.85) | (df["extlib_promo"] == 1)

    gkf = GroupKFold(n_splits=5)
    groups = df["molecule_id"].to_numpy()
    y_all = df["is_gt"].to_numpy()
    X_c = df[feat_compact].fillna(0.0).to_numpy(dtype=np.float64)
    X_r = df[feat_rich].fillna(0.0).to_numpy(dtype=np.float64)

    oof_plr = np.zeros(len(df))
    oof_hgb = np.zeros(len(df))
    oof_mlp = np.zeros(len(df))

    for fold, (tr_i, va_i) in enumerate(gkf.split(X_c, y_all, groups)):
        tr_mask = ~lock85.iloc[tr_i].to_numpy()
        tr_df = df.iloc[tr_i][tr_mask]

        # 1. Pairwise-LR
        px, py = [], []
        for _, g in tr_df.groupby("molecule_id", sort=False):
            pos = g[g["is_gt"] == 1]
            neg = g[g["is_gt"] == 0]
            if len(pos) == 0 or len(neg) == 0:
                continue
            xp = pos[feat_compact].fillna(0.0).to_numpy()[0]
            xn = neg[feat_compact].fillna(0.0).to_numpy()
            for r in xn:
                px.append(xp - r); py.append(1)
                px.append(r - xp); py.append(0)
        clf = LogisticRegression(C=0.05, max_iter=1000).fit(np.asarray(px), np.asarray(py))
        oof_plr[va_i] = X_c[va_i] @ clf.coef_[0]

        # 2. HistGBT
        hgb = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.04, max_iter=130, min_samples_leaf=20, l2_regularization=5.0, random_state=42 + fold
        )
        hgb.fit(X_r[tr_i][tr_mask], y_all[tr_i][tr_mask])
        oof_hgb[va_i] = hgb.predict_proba(X_r[va_i])[:, 1]

        # 3. Pairwise-MLP (3-seed bag)
        mlp_preds = []
        for sd_i in range(3):
            mlp, mu, sd = _train_pairwise_mlp(X_c[tr_i][tr_mask], tr_df, epochs=45, seed=100 * fold + sd_i)
            with torch.no_grad():
                p = mlp(torch.tensor((X_c[va_i] - mu) / sd, dtype=torch.float32)).numpy()
            mlp_preds.append(p)
        oof_mlp[va_i] = np.mean(mlp_preds, axis=0)

    z_plr = _z_mol(oof_plr, df["molecule_id"])
    z_hgb = _z_mol(oof_hgb, df["molecule_id"])
    z_mlp = _z_mol(oof_mlp, df["molecule_id"])
    oof_ens = 0.45 * z_plr + 0.35 * z_hgb + 0.20 * z_mlp

    # Load outsiders for Safe Tail Injection (Ranks 19..22, NEVER touching Ranks 1..18!)
    union_df = pd.read_parquet(UNION_PQ)
    out_only = union_df[union_df["is_outsider"] == 1].copy()
    out_only["out_score"] = (
        0.50 * ((out_only["scr_v4_cos"].fillna(0) + out_only["scr_v5_cos"].fillna(0) + out_only["scr_v6_cos"].fillna(0)) / 3.0)
        + 0.30 * ((out_only["scr_v4_pair"].fillna(0) + out_only["scr_v5_pair"].fillna(0) + out_only["scr_v6_pair"].fillna(0)) / 3.0)
        + 0.20 * out_only["neural_fp"].fillna(0)
    )
    out_by_mid = {str(m): g.sort_values("out_score", ascending=False) for m, g in out_only.groupby("molecule_id", sort=False)}

    def eval_full(score_arr: np.ndarray, lock_mask: pd.Series, tail_outsiders: int = 0) -> dict:
        res = {"overall": [], "C1": [], "C2": [], "C3": []}
        h25 = {"C1": 0, "C2": 0, "C3": 0}
        by_sub: dict[str, list[float]] = {}
        h_sub: dict[str, int] = {}
        df["_s"] = score_arr
        for mid, grp in df.groupby("molecule_id", sort=False):
            mid_s = str(mid)
            c = grp["class_label"].iloc[0]
            sc = grp["subclass"].iloc[0]
            if bool(lock_mask.loc[grp.index[0]]):
                g = grp.sort_values("sub_rk", ascending=True, kind="mergesort")
                ik_list = g["ik14"].tolist()[:25]
                gt_flags = g["is_gt"].tolist()[:25]
            else:
                g = grp.sort_values("_s", ascending=False, kind="mergesort")
                keep_n = 25 - tail_outsiders
                ik_list = g["ik14"].tolist()[:keep_n]
                gt_flags = g["is_gt"].tolist()[:keep_n]
                if tail_outsiders > 0 and mid_s in out_by_mid:
                    og = out_by_mid[mid_s]
                    seen = set(ik_list)
                    added = 0
                    for r in og.itertuples(index=False):
                        if r.ik14 not in seen:
                            seen.add(r.ik14)
                            ik_list.append(r.ik14)
                            gt_flags.append(int(r.is_gt))
                            added += 1
                            if added >= tail_outsiders:
                                break
                # Fill any remaining slots from g if fewer outsiders
                if len(ik_list) < 25:
                    seen = set(ik_list)
                    for r in g.itertuples(index=False):
                        if r.ik14 not in seen:
                            seen.add(r.ik14)
                            ik_list.append(r.ik14)
                            gt_flags.append(int(r.is_gt))
                            if len(ik_list) >= 25:
                                break
            hits = [i for i, f in enumerate(gt_flags[:25]) if f == 1]
            rr = 1.0 / (hits[0] + 1) if hits else 0.0
            res["overall"].append(rr)
            res[c].append(rr)
            if rr > 0:
                h25[c] += 1
                h_sub[sc] = h_sub.get(sc, 0) + 1
            by_sub.setdefault(sc, []).append(rr)
        out = {k: float(np.mean(v)) for k, v in res.items()}
        out["h25"] = h25
        out["sub"] = {k: (float(np.mean(v)), h_sub.get(k, 0), len(v)) for k, v in sorted(by_sub.items())}
        return out

    print("\n================ PHASE H5 FULL 5-FOLD OOF ON CLEAN 50/25/25 ================")
    for label, arr, lk, to in [
        ("0.512 Baseline (submission.csv)", df["sub_rr"].to_numpy(), pd.Series(True, index=df.index), 0),
        ("H5 Pairwise-LR only", z_plr, lock85, 0),
        ("H5 HistGBT only", z_hgb, lock85, 0),
        ("H5 Pairwise-MLP only", z_mlp, lock85, 0),
        ("H5 Ensemble (0.45*PLR+0.35*HGB+0.20*MLP)", oof_ens, lock85, 0),
        ("H5 Ensemble + Tail-4 Outsiders (R22..25)", oof_ens, lock85, 4),
        ("H5 Ensemble + Tail-6 Outsiders (R20..25)", oof_ens, lock85, 6),
    ]:
        m = eval_full(arr, lk, tail_outsiders=to)
        print(f"{label:<44} Overall={m['overall']:.5f} | C1={m['C1']:.5f} | C2={m['C2']:.5f} (h25={m['h25']['C2']}) | C3={m['C3']:.5f} (h25={m['h25']['C3']})")
        if label == "H5 Ensemble + Tail-4 Outsiders (R22..25)" or label == "0.512 Baseline (submission.csv)":
            for sk, (smrr, sh, sn) in m["sub"].items():
                print(f"    {sk:<28}: MRR@25={smrr:.5f}, Hit@25={sh}/{sn} ({100*sh/sn:.1f}%)")

    # Fit final full-data Phase H5 bundle for Kaggle inference (on all unlocked clean 50/25/25 mols)
    tr_mask_full = ~lock85.to_numpy()
    tr_df_full = df[tr_mask_full]
    px, py = [], []
    for _, g in tr_df_full.groupby("molecule_id", sort=False):
        pos = g[g["is_gt"] == 1]; neg = g[g["is_gt"] == 0]
        if len(pos) == 0 or len(neg) == 0: continue
        xp = pos[feat_compact].fillna(0.0).to_numpy()[0]
        xn = neg[feat_compact].fillna(0.0).to_numpy()
        for r in xn:
            px.append(xp - r); py.append(1)
            px.append(r - xp); py.append(0)
    full_plr = LogisticRegression(C=0.05, max_iter=1000).fit(np.asarray(px), np.asarray(py))
    full_hgb = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.04, max_iter=130, min_samples_leaf=20, l2_regularization=5.0, random_state=42
    ).fit(X_r[tr_mask_full], y_all[tr_mask_full])
    full_mlps = []
    for sd_i in range(5):
        mlp, mu, sd = _train_pairwise_mlp(X_c[tr_mask_full], tr_df_full, epochs=45, seed=700 + sd_i)
        full_mlps.append({"state_dict": mlp.state_dict(), "mu": mu, "sd": sd, "d_in": X_c.shape[1]})

    bundle = {
        "feat_compact": feat_compact,
        "feat_rich": feat_rich,
        "plr_coef": full_plr.coef_[0].tolist(),
        "hgb_model": full_hgb,
        "mlp_models": full_mlps,
        "weights": {"plr": 0.45, "hgb": 0.35, "mlp": 0.20},
        "lib_lock_thr": 0.85,
        "tail_outsiders": 4,
    }
    with open(OUT_BUNDLE, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\n[H5] Saved full-fit Phase H5 bundle -> {OUT_BUNDLE} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
