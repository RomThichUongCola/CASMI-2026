"""Benchmark & Train Phase H8 Compact Ensemble (built directly on Phase H6 0.67295 exact feature set)
+ Mol2Spec-DualMode-timsTOF-600k (m2s_comb, m2s_frag, m2s_nl)
+ SpecCrossRanker-v8-PureReal-55k
+ Strictly-Additive PubChem 100M ±0.5ppm Wide Recall!

100% Class-Blind, 5-Fold Molecule-Grouped OOF on Clean 50/25/25!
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
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

VAL_DIR = Path("/kaggle/input/casmi26-offline-pipeline-val")
WORK_DIR = Path("/workspace/c2c3_dev")


class PairwiseMLP(nn.Module):
    def __init__(self, d_in: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _z_mol(scores: np.ndarray, mids: pd.Series) -> np.ndarray:
    s = pd.Series(scores, index=mids.index)
    mu = s.groupby(mids).transform("mean")
    sd = s.groupby(mids).transform("std").fillna(1.0).replace(0.0, 1.0)
    return ((s - mu) / sd).fillna(0.0).to_numpy(dtype=np.float64)


def _eval_df(df: pd.DataFrame, score_col: str, gt_map: dict, cls_map: dict, subc_map: dict, neg_mids: set):
    sc_d = {"ALL": [], "C1": [], "C2": [], "C3": [], "C1_s1": [], "C1_ext": [], "C23_POS": [], "C23_NEG": []}
    hits = {"C1": 0, "C2": 0, "C3": 0, "C23_NEG": 0}
    for mid, grp in df.groupby("molecule_id", sort=False):
        gik = str(gt_map[mid])[:14]
        c = cls_map[mid]
        subc = subc_map[mid]
        order = grp.sort_values(score_col, ascending=False, kind="mergesort")["ik14"].tolist()
        rr, seen, rk = 0.0, set(), 0
        for ik in order:
            if ik in seen:
                continue
            seen.add(ik)
            rk += 1
            if rk > 25:
                break
            if ik == gik:
                rr = 1.0 / rk
                break
        sc_d["ALL"].append(rr)
        sc_d[c].append(rr)
        if subc == "c1_stage1_train":
            sc_d["C1_s1"].append(rr)
        elif subc == "c1_stage7_extlib":
            sc_d["C1_ext"].append(rr)
        if rr > 0:
            hits[c] += 1
        if c in ("C2", "C3"):
            if mid in neg_mids:
                sc_d["C23_NEG"].append(rr)
                if rr > 0:
                    hits["C23_NEG"] += 1
            else:
                sc_d["C23_POS"].append(rr)
    return {k: float(np.mean(v)) if v else 0.0 for k, v in sc_d.items()}, hits


def _fit_plr(X: np.ndarray, y: np.ndarray, g: np.ndarray, C: float = 0.05):
    px, py = [], []
    tmp = pd.DataFrame({"g": g, "y": y, "i": np.arange(len(y))})
    for _, grp in tmp.groupby("g", sort=False):
        pos = grp.loc[grp["y"] == 1, "i"].to_numpy()
        neg = grp.loc[grp["y"] == 0, "i"].to_numpy()
        if len(pos) == 0 or len(neg) == 0:
            continue
        for pi in pos:
            d = X[pi] - X[neg]
            px.append(d)
            py.append(np.ones(len(neg), dtype=np.int32))
            px.append(-d)
            py.append(np.zeros(len(neg), dtype=np.int32))
    PX = np.concatenate(px, axis=0)
    PY = np.concatenate(py, axis=0)
    sc = StandardScaler()
    PXS = sc.fit_transform(PX)
    clf = LogisticRegression(C=C, max_iter=500, random_state=42)
    clf.fit(PXS, PY)
    w = clf.coef_[0] / np.where(sc.scale_ > 1e-8, sc.scale_, 1.0)
    return w


def _fit_mlp_ensemble(X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray, seeds=(0, 1, 2, 3, 4)):
    mu = X_tr.mean(axis=0)
    sd = np.where(X_tr.std(axis=0) > 1e-6, X_tr.std(axis=0), 1.0)
    Xn = ((X_tr - mu) / sd).astype(np.float32)

    groups = []
    tmp = pd.DataFrame({"g": g_tr, "y": y_tr, "i": np.arange(len(y_tr))})
    max_m = 0
    for _, grp in tmp.groupby("g", sort=False):
        idx = grp["i"].to_numpy()
        ys = grp["y"].to_numpy()
        if ys.sum() > 0 and len(ys) > 1:
            groups.append((idx, int(np.argmax(ys))))
            max_m = max(max_m, len(idx))
    G = len(groups)
    pad_idx = np.zeros((G, max_m), dtype=np.int64)
    pad_mask = np.zeros((G, max_m), dtype=np.bool_)
    pos_t = np.zeros(G, dtype=np.int64)
    for gi, (idx, pl) in enumerate(groups):
        pad_idx[gi, : len(idx)] = idx
        pad_mask[gi, : len(idx)] = True
        pos_t[gi] = pl

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xt = torch.from_numpy(Xn).to(dev)
    pit = torch.from_numpy(pad_idx).to(dev)
    pmt = torch.from_numpy(pad_mask).to(dev)
    pt = torch.from_numpy(pos_t).to(dev)

    models = []
    for sd_i in seeds:
        torch.manual_seed(sd_i * 137 + 42)
        net = PairwiseMLP(Xn.shape[1], hidden=32).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=4e-3, weight_decay=2e-2)
        net.train()
        for _ in range(45):
            opt.zero_grad(set_to_none=True)
            lg = net(Xt)[pit].masked_fill(~pmt, -1e9)
            loss = nn.functional.cross_entropy(lg, pt)
            loss.backward()
            opt.step()
        net.eval()
        models.append({
            "d_in": int(Xn.shape[1]),
            "mu": mu.astype(np.float64),
            "sd": sd.astype(np.float64),
            "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        })
    return models


def _pred_mlp_ensemble(models: list[dict], X: np.ndarray) -> np.ndarray:
    preds = []
    for mp in models:
        net = PairwiseMLP(mp["d_in"], hidden=32)
        net.load_state_dict(mp["state_dict"])
        net.eval()
        with torch.inference_mode():
            xn = torch.tensor((X - mp["mu"]) / mp["sd"], dtype=torch.float32)
            preds.append(net(xn).numpy())
    return np.mean(preds, axis=0)


def eval_5fold(df: pd.DataFrame, fc: list[str], fr: list[str], gt_map, cls_map, subc_map, neg_mids, tag: str, weights=(0.40, 0.40, 0.20)):
    df = df.copy()
    lock = (df["mol_lib_max"] >= 0.85) | (df["extlib_promo"] == 1)
    unlocked_mids = df.loc[~lock, "molecule_id"].unique().tolist()
    y_cls = [cls_map[m] for m in unlocked_mids]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof = np.full(len(df), -1e9, dtype=np.float64)
    lmask = lock.to_numpy()
    oof[lmask] = df.loc[lmask, "sub_inv_rk"].to_numpy() * 10.0

    for fold, (tr_i, va_i) in enumerate(skf.split(unlocked_mids, y_cls)):
        tr_mids = set(unlocked_mids[i] for i in tr_i)
        va_mids = set(unlocked_mids[i] for i in va_i)
        trm = (~lmask) & df["molecule_id"].isin(tr_mids).to_numpy()
        vam = (~lmask) & df["molecule_id"].isin(va_mids).to_numpy()

        Xtr_c = df.loc[trm, fc].fillna(0.0).to_numpy(dtype=np.float64)
        Xtr_r = df.loc[trm, fr].fillna(0.0).to_numpy(dtype=np.float64)
        ytr = df.loc[trm, "is_gt"].to_numpy(dtype=np.int32)
        gtr = df.loc[trm, "molecule_id"].to_numpy()

        Xva_c = df.loc[vam, fc].fillna(0.0).to_numpy(dtype=np.float64)
        Xva_r = df.loc[vam, fr].fillna(0.0).to_numpy(dtype=np.float64)
        mva = df.loc[vam, "molecule_id"]

        w_plr = _fit_plr(Xtr_c, ytr, gtr, C=0.05)
        z_plr = _z_mol(Xva_c @ w_plr, mva)

        hgb = HistGradientBoostingClassifier(max_iter=120, max_depth=3, learning_rate=0.04, l2_regularization=5.0, min_samples_leaf=25, random_state=42 + fold)
        hgb.fit(Xtr_r, ytr)
        z_hgb = _z_mol(hgb.predict_proba(Xva_r)[:, 1], mva)

        mlps = _fit_mlp_ensemble(Xtr_c, ytr, gtr)
        z_mlp = _z_mol(_pred_mlp_ensemble(mlps, Xva_c), mva)

        oof[vam] = weights[0] * z_plr + weights[1] * z_hgb + weights[2] * z_mlp

    df["oof_score"] = oof
    res, hits = _eval_df(df, "oof_score", gt_map, cls_map, subc_map, neg_mids)
    print(
        f"[{tag:<30}] ALL={res['ALL']:.5f} | C1={res['C1']:.5f} (s1={res['C1_s1']:.4f}, ext={res['C1_ext']:.4f}) | "
        f"C2={res['C2']:.5f} (H={hits['C2']:2d}) | C3={res['C3']:.5f} (H={hits['C3']:2d}) | "
        f"POS={res['C23_POS']:.4f} | NEG={res['C23_NEG']:.4f}(H={hits['C23_NEG']:2d})",
        flush=True,
    )
    return df, res, hits


def main():
    t0 = time.time()
    gt = pd.read_parquet(VAL_DIR / "ground_truth.parquet")
    test_df = pd.read_parquet(VAL_DIR / "test.parquet")
    gt_map = dict(zip(gt["molecule_id"], gt["inchikey14"]))
    cls_map = dict(zip(gt["molecule_id"], gt["class_label"]))
    subc_map = dict(zip(gt["molecule_id"], gt["subclass"]))

    neg_mids = set()
    for mid, grp in test_df.groupby("molecule_id"):
        if all(str(a).endswith("-") for a in grp["adduct"].tolist()):
            neg_mids.add(str(mid))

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

    # Exact H6 outsider selection: Top-12 by v7_os
    u["v7_os"] = 0.50 * u["scr_v7_cos"].fillna(0) + 0.30 * u["scr_v7_pair"].fillna(0) + 0.20 * u["neural_fp"].fillna(0)
    u_top25 = u[u["is_outsider"] == 0]
    u_out12 = u[u["is_outsider"] == 1].sort_values("v7_os", ascending=False).groupby("molecule_id", sort=False).head(12)
    df = pd.concat([u_top25, u_out12], ignore_index=True)

    # Build exact Phase H6 features + Mol2Spec + v8 features!
    for col in ["scr_v4_cos", "scr_v4_pair", "scr_v6_cos", "scr_v6_pair", "scr_v7_cos", "scr_v7_pair",
                "scr_v8_cos", "scr_v8_pair", "m2s_frag", "m2s_nl", "m2s_comb",
                "neural_cos", "neural_fp", "neural_score", "ice", "gl"]:
        if col not in df.columns:
            df[col] = np.nan
        mu = df.groupby("molecule_id")[col].transform("mean")
        sd = df.groupby("molecule_id")[col].transform("std").fillna(1.0).replace(0.0, 1.0)
        df[f"{col}_z"] = ((df[col] - mu) / sd).fillna(0.0)
        mx = df.groupby("molecule_id")[col].transform("max")
        df[f"{col}_gap"] = (df[col] - mx).fillna(-2.0)
        rk = df.groupby("molecule_id")[col].rank(ascending=False, method="min").fillna(37.0)
        df[f"{col}_rr"] = 1.0 / (rk + 1.0)
        df[f"{col}_is1"] = (rk == 1.0).astype(np.float32)

    df["sub_rr"] = np.where(df["is_outsider"] == 1, 1.0 / 31.0, 1.0 / (df["sub_rk"].clip(lower=1) + 1.0))
    df["sub_is1"] = ((df["is_outsider"] == 0) & (df["sub_rk"] == 1)).astype(np.float32)
    df["gl_missing"] = df["gl"].isna().astype(np.float32)
    df["ice_missing"] = df["ice"].isna().astype(np.float32)
    df["gl_ice_mean_z"] = 0.6 * df["gl_z"] + 0.4 * df["ice_z"]

    # H6 composites
    df["c_z"] = (df["scr_v4_cos_z"] + df["scr_v6_cos_z"] + df["scr_v7_cos_z"]) / 3.0
    df["p_z"] = (df["scr_v4_pair_z"] + df["scr_v6_pair_z"] + df["scr_v7_pair_z"]) / 3.0
    df["c_gap"] = (df["scr_v4_cos_gap"] + df["scr_v6_cos_gap"] + df["scr_v7_cos_gap"]) / 3.0
    df["c_rr"] = (df["sub_rr"] + df["gl_rr"] + df["ice_rr"] + df["neural_fp_rr"] + df["scr_v4_cos_rr"] + df["scr_v6_cos_rr"] + df["scr_v7_cos_rr"]) / 7.0
    df["n_rk1"] = (df["sub_is1"] + df["gl_is1"] + df["ice_is1"] + df["neural_fp_is1"] + df["scr_v4_cos_is1"] + df["scr_v6_cos_is1"] + df["scr_v7_cos_is1"]) / 7.0
    df["fwd_x"] = df["gl_ice_mean_z"] * df["c_z"]
    df["rank_x_gl"] = df["sub_inv_rk"] * df["gl_z"]

    # H8 composites: include v8 + Mol2Spec-DualMode + seamless Pos/Neg fwd3_mean_z!
    df["c_z8"] = (df["scr_v4_cos_z"] + df["scr_v6_cos_z"] + df["scr_v7_cos_z"] + df["scr_v8_cos_z"]) / 4.0
    df["p_z8"] = (df["scr_v4_pair_z"] + df["scr_v6_pair_z"] + df["scr_v7_pair_z"] + df["scr_v8_pair_z"]) / 4.0
    df["c_gap8"] = (df["scr_v4_cos_gap"] + df["scr_v6_cos_gap"] + df["scr_v7_cos_gap"] + df["scr_v8_cos_gap"]) / 4.0
    df["c_rr8"] = (df["sub_rr"] + df["gl_rr"] + df["ice_rr"] + df["m2s_comb_rr"] + df["neural_fp_rr"] + df["scr_v4_cos_rr"] + df["scr_v6_cos_rr"] + df["scr_v7_cos_rr"] + df["scr_v8_cos_rr"]) / 9.0
    df["n_rk1_8"] = (df["sub_is1"] + df["gl_is1"] + df["ice_is1"] + df["m2s_comb_is1"] + df["neural_fp_is1"] + df["scr_v4_cos_is1"] + df["scr_v6_cos_is1"] + df["scr_v7_cos_is1"] + df["scr_v8_cos_is1"]) / 9.0
    df["fwd3_z"] = np.where(df["gl_missing"] > 0.5, df["m2s_comb_z"], 0.45 * df["gl_z"] + 0.30 * df["ice_z"] + 0.25 * df["m2s_comb_z"])
    df["fwd3_x"] = df["fwd3_z"] * df["c_z8"]
    df["rank_x_fwd3"] = df["sub_inv_rk"] * df["fwd3_z"]

    fc_h6 = ['sub_inv_rk', 'sub_rr', 'is_outsider', 'gl_z', 'ice_z', 'gl_gap', 'ice_gap', 'neural_fp_z', 'neural_score_z', 'c_z', 'p_z', 'c_gap', 'c_rr', 'n_rk1']
    fr_h6 = fc_h6 + ['gl_missing', 'ice_missing', 'fwd_x', 'rank_x_gl', 'mol_lib_max']

    fc_h8a = fc_h6 + ['m2s_comb_z', 'm2s_comb_gap']
    fr_h8a = fr_h6 + ['m2s_comb_z', 'm2s_comb_gap', 'm2s_frag_z', 'm2s_nl_z', 'fwd3_z', 'fwd3_x']

    fc_h8b = ['sub_inv_rk', 'sub_rr', 'is_outsider', 'gl_z', 'ice_z', 'gl_gap', 'ice_gap',
              'm2s_comb_z', 'm2s_comb_gap', 'fwd3_z',
              'neural_fp_z', 'neural_score_z', 'c_z8', 'p_z8', 'c_gap8', 'c_rr8', 'n_rk1_8']
    fr_h8b = fc_h8b + ['m2s_frag_z', 'm2s_nl_z', 'gl_missing', 'ice_missing', 'fwd3_x', 'rank_x_fwd3', 'mol_lib_max']

    eval_5fold(df, fc_h6, fr_h6, gt_map, cls_map, subc_map, neg_mids, "H6_exact (ref=0.67295)")
    df_8a, r8a, _ = eval_5fold(df, fc_h8a, fr_h8a, gt_map, cls_map, subc_map, neg_mids, "H8a (H6 + m2s_comb)")
    df_8b, r8b, _ = eval_5fold(df, fc_h8b, fr_h8b, gt_map, cls_map, subc_map, neg_mids, "H8b (H6 + m2s + v8 + fwd3)")

    # Print learned PLR weights on full unlocked set for H8b
    lock = (df["mol_lib_max"] >= 0.85) | (df["extlib_promo"] == 1)
    trm = ~lock.to_numpy()
    w_full = _fit_plr(df.loc[trm, fc_h8b].fillna(0.0).to_numpy(dtype=np.float64), df.loc[trm, "is_gt"].to_numpy(dtype=np.int32), df.loc[trm, "molecule_id"].to_numpy(), C=0.05)
    print("[H8b PLR weights]:", {k: round(float(v), 3) for k, v in zip(fc_h8b, w_full)}, flush=True)

    # Now test Strictly-Additive PubChem 100M ±0.5ppm Wide Recall on top of the best of H8a/H8b!
    best_df = df_8b if r8b["ALL"] >= r8a["ALL"] else df_8a
    best_tag = "H8b" if r8b["ALL"] >= r8a["ALL"] else "H8a"

    pc = pd.read_parquet(WORK_DIR / "clean502525_pc100m_new.parquet")
    pc_gl = json.loads((WORK_DIR / "pc100m_top8_gl_out.json").read_text())
    pc_ice = json.loads((WORK_DIR / "pc100m_top8_ice_out.json").read_text())
    pc["gl"] = [float(pc_gl[m][s]) if (m in pc_gl and pc_gl[m].get(s) is not None) else np.nan for m, s in zip(pc["molecule_id"], pc["smiles"])]
    pc["ice"] = [float(pc_ice[m][s]) if (m in pc_ice and pc_ice[m].get(s) is not None) else np.nan for m, s in zip(pc["molecule_id"], pc["smiles"])]
    pc["pc_sel_score"] = 0.45 * pc["m2s_comb"].fillna(0) + 0.15 * pc["m2s_frag"].fillna(0) + 0.40 * pc["v78_score"].fillna(0)

    pc_top4 = pc.sort_values("pc_sel_score", ascending=False).groupby("molecule_id", sort=False).head(4)
    pc_by_mid = {m: g for m, g in pc_top4.groupby("molecule_id", sort=False)}
    lock_mids = set(best_df.loc[(best_df["mol_lib_max"] >= 0.85) | (best_df["extlib_promo"] == 1), "molecule_id"].unique())

    for n_tail in (2, 3, 4):
        rows_f = []
        for mid, grp in best_df.groupby("molecule_id", sort=False):
            g_sorted = grp.sort_values("oof_score", ascending=False, kind="mergesort")
            iks, seen = [], set()
            for ik in g_sorted["ik14"].tolist():
                if ik not in seen:
                    seen.add(ik)
                    iks.append(ik)
            if mid not in lock_mids and mid in pc_by_mid:
                pg = pc_by_mid[mid]
                max_gl = float(grp["gl"].max()) if grp["gl"].notna().any() else np.nan
                new_iks, promo_ik = [], None
                for _, r in pg.iterrows():
                    ik = r["ik14"]
                    if ik in seen:
                        continue
                    if promo_ik is None and not np.isnan(max_gl) and not np.isnan(r["gl"]) and float(r["gl"]) > max_gl + 0.03:
                        promo_ik = ik
                    else:
                        new_iks.append(ik)
                base_iks = iks[: 25 - n_tail]
                if promo_ik is not None:
                    base_iks = base_iks[:2] + [promo_ik] + base_iks[2 : 25 - n_tail - 1]
                iks = base_iks + new_iks[:n_tail]
            for rk, ik in enumerate(iks[:25]):
                rows_f.append({"molecule_id": mid, "ik14": ik, "s": 25.0 - rk})
        df_fin = pd.DataFrame(rows_f)
        rf, hf = _eval_df(df_fin, "s", gt_map, cls_map, subc_map, neg_mids)
        print(
            f"[{best_tag}+PC100M(t={n_tail},GLprm)       ] ALL={rf['ALL']:.5f} | C1={rf['C1']:.5f} (s1={rf['C1_s1']:.4f}, ext={rf['C1_ext']:.4f}) | "
            f"C2={rf['C2']:.5f} (H={hf['C2']:2d}) | C3={rf['C3']:.5f} (H={hf['C3']:2d}) | "
            f"POS={rf['C23_POS']:.4f} | NEG={rf['C23_NEG']:.4f}(H={hf['C23_NEG']:2d})",
            flush=True,
        )

    print(f"[H8-compact] Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
