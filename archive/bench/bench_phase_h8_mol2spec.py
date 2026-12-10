"""Benchmark Phase H8 (Mol2Spec-DualMode-timsTOF-600k + Mode-Aware Split Reranker
+ SpecCrossRanker-v7/v8 + Top-12 GL/ICE Outsiders + PubChem 100M Wide Recall)
strictly 100% class-blind, 5-fold molecule-grouped OOF on Clean 50/25/25!
"""
from __future__ import annotations

import json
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
CACHE_DIR = Path("/workspace/stage_cache_502525_clean")
WORK_DIR = Path("/workspace/c2c3_dev")


def _mrr25_from_df(df: pd.DataFrame, score_col: str, gt_map: dict, cls_map: dict, subc_map: dict, neg_mids: set):
    scores = {"ALL": [], "C1": [], "C2": [], "C3": [], "C1_s1": [], "C1_ext": [], "C23_POS": [], "C23_NEG": []}
    hits = {"C1": 0, "C2": 0, "C3": 0, "C23_NEG": 0}
    for mid, grp in df.groupby("molecule_id", sort=False):
        gik = str(gt_map[mid])[:14]
        c = cls_map[mid]
        sc = subc_map[mid]
        order = grp.sort_values(score_col, ascending=False)["ik14"].tolist()[:25]
        rr = 0.0
        seen = set()
        rk = 0
        for ik in order:
            if ik in seen:
                continue
            seen.add(ik)
            rk += 1
            if ik == gik:
                rr = 1.0 / rk
                break
        scores["ALL"].append(rr)
        scores[c].append(rr)
        if sc in scores:
            scores[sc].append(rr)
        if rr > 0:
            hits[c] += 1
        if c in ("C2", "C3"):
            if mid in neg_mids:
                scores["C23_NEG"].append(rr)
                if rr > 0:
                    hits["C23_NEG"] += 1
            else:
                scores["C23_POS"].append(rr)
    return {k: float(np.mean(v)) if v else 0.0 for k, v in scores.items()}, hits


def _add_group_feats(df: pd.DataFrame, cols: list[str]) -> list[str]:
    new_cols = []
    for c in cols:
        if c not in df.columns:
            continue
        vals = df[c].astype(np.float64)
        g = vals.groupby(df["molecule_id"], sort=False)
        mu = g.transform("mean")
        sd = g.transform("std").fillna(0.0).clip(lower=1e-4)
        mx = g.transform("max")
        rk = g.rank(ascending=False, method="min")
        df[f"{c}_z"] = ((vals - mu) / sd).fillna(0.0).clip(-4.0, 4.0).astype(np.float32)
        df[f"{c}_gap"] = (vals - mx).fillna(-2.0).clip(-5.0, 0.0).astype(np.float32)
        df[f"{c}_rr"] = (1.0 / (rk.fillna(50.0) + 1.0)).astype(np.float32)
        df[f"{c}_is1"] = (rk == 1.0).astype(np.float32)
        new_cols.extend([f"{c}_z", f"{c}_gap", f"{c}_rr", f"{c}_is1"])
    return new_cols


def _fit_pairwise_lr(X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray, C: float = 0.08):
    px, py = [], []
    df_tmp = pd.DataFrame({"g": g_tr, "y": y_tr, "i": np.arange(len(y_tr))})
    for _, grp in df_tmp.groupby("g", sort=False):
        pos = grp.loc[grp["y"] == 1, "i"].to_numpy()
        neg = grp.loc[grp["y"] == 0, "i"].to_numpy()
        if len(pos) == 0 or len(neg) == 0:
            continue
        for pi in pos:
            diff = X_tr[pi] - X_tr[neg]
            px.append(diff)
            py.append(np.ones(len(neg), dtype=np.int32))
            px.append(-diff)
            py.append(np.zeros(len(neg), dtype=np.int32))
    PX = np.concatenate(px, axis=0)
    PY = np.concatenate(py, axis=0)
    sc = StandardScaler()
    PXS = sc.fit_transform(PX)
    clf = LogisticRegression(C=C, max_iter=500, random_state=42)
    clf.fit(PXS, PY)
    return sc, clf


def _pred_pairwise_lr(sc, clf, X: np.ndarray) -> np.ndarray:
    w = clf.coef_[0] / np.where(sc.scale_ > 1e-8, sc.scale_, 1.0)
    return (X @ w).astype(np.float64)


def _fit_and_pred_listnet_mlp(X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray, X_va: np.ndarray, seeds=(0, 1, 2, 3, 4)) -> np.ndarray:
    sc = StandardScaler()
    Xtr = sc.fit_transform(X_tr).astype(np.float32)
    Xva = sc.transform(X_va).astype(np.float32)

    # Vectorized padded group indices (G, M) -> 100x faster!
    groups = []
    df_tmp = pd.DataFrame({"g": g_tr, "y": y_tr, "i": np.arange(len(y_tr))})
    max_m = 0
    for _, grp in df_tmp.groupby("g", sort=False):
        idx = grp["i"].to_numpy()
        ys = grp["y"].to_numpy()
        if ys.sum() > 0 and len(ys) > 1:
            groups.append((idx, int(np.argmax(ys))))
            max_m = max(max_m, len(idx))

    G = len(groups)
    pad_idx = np.zeros((G, max_m), dtype=np.int64)
    pad_mask = np.zeros((G, max_m), dtype=np.bool_)
    pos_t = np.zeros(G, dtype=np.int64)
    for gi, (idx, pos_local) in enumerate(groups):
        L = len(idx)
        pad_idx[gi, :L] = idx
        pad_mask[gi, :L] = True
        pos_t[gi] = pos_local

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xtr_t = torch.from_numpy(Xtr).to(dev)
    Xva_t = torch.from_numpy(Xva).to(dev)
    pad_idx_t = torch.from_numpy(pad_idx).to(dev)
    pad_mask_t = torch.from_numpy(pad_mask).to(dev)
    pos_tt = torch.from_numpy(pos_t).to(dev)
    preds = np.zeros(len(X_va), dtype=np.float64)
    in_dim = Xtr.shape[1]

    for sd in seeds:
        torch.manual_seed(sd * 137 + 42)
        net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(32, 1),
        ).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=2e-2)
        net.train()
        for ep in range(40):
            opt.zero_grad(set_to_none=True)
            logits = net(Xtr_t).squeeze(-1)
            glg = logits[pad_idx_t].masked_fill(~pad_mask_t, -1e9)
            loss = nn.functional.cross_entropy(glg, pos_tt)
            loss.backward()
            opt.step()
        net.eval()
        with torch.inference_mode():
            preds += net(Xva_t).squeeze(-1).cpu().numpy() / len(seeds)
    return preds


def run_5fold_ensemble(df: pd.DataFrame, feat_cols_pos: list[str], feat_cols_neg: list[str] | None,
                       gt_map: dict, cls_map: dict, subc_map: dict, neg_mids: set,
                       mode_aware: bool = False, tag: str = ""):
    df = df.copy()
    lock = (df["mol_lib_max"] >= 0.85) | (df["extlib_promo"] == 1)
    unlocked_mids = df.loc[~lock, "molecule_id"].unique().tolist()
    y_cls = [cls_map[m] for m in unlocked_mids]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_score = np.full(len(df), -1e9, dtype=np.float64)

    # Locked molecules keep exact 0.512 order!
    locked_mask = lock.to_numpy()
    oof_score[locked_mask] = df.loc[locked_mask, "sub_inv_rk"].to_numpy() * 10.0

    # Observable at test time: does this molecule have GLACIER coverage?
    mol_has_gl = df.groupby("molecule_id")["gl"].apply(lambda s: s.notna().any()).to_dict()
    df["has_gl"] = df["molecule_id"].map(mol_has_gl).astype(bool)

    for fold, (tr_i, va_i) in enumerate(skf.split(unlocked_mids, y_cls)):
        tr_mids = set(unlocked_mids[i] for i in tr_i)
        va_mids = set(unlocked_mids[i] for i in va_i)

        tr_mask = (~locked_mask) & df["molecule_id"].isin(tr_mids).to_numpy()
        va_mask = (~locked_mask) & df["molecule_id"].isin(va_mids).to_numpy()

        # 1) Full (Pos-covered) 3-model ensemble
        Xtr = df.loc[tr_mask, feat_cols_pos].fillna(0.0).to_numpy(dtype=np.float32)
        ytr = df.loc[tr_mask, "is_gt"].to_numpy(dtype=np.int32)
        gtr = df.loc[tr_mask, "molecule_id"].to_numpy()
        Xva = df.loc[va_mask, feat_cols_pos].fillna(0.0).to_numpy(dtype=np.float32)

        sc_lr, clf_lr = _fit_pairwise_lr(Xtr, ytr, gtr, C=0.06)
        p_lr = _pred_pairwise_lr(sc_lr, clf_lr, Xva)
        hgb = HistGradientBoostingClassifier(max_iter=120, max_depth=3, learning_rate=0.04, l2_regularization=5.0, min_samples_leaf=25, random_state=42 + fold)
        hgb.fit(Xtr, ytr)
        p_hgb = hgb.predict_proba(Xva)[:, 1]
        p_mlp = _fit_and_pred_listnet_mlp(Xtr, ytr, gtr, Xva)

        # Rank-normalize within each molecule before blending!
        va_df = pd.DataFrame({"mid": df.loc[va_mask, "molecule_id"].to_numpy(), "lr": p_lr, "hgb": p_hgb, "mlp": p_mlp})
        for col in ("lr", "hgb", "mlp"):
            g = va_df.groupby("mid")[col]
            va_df[col] = ((va_df[col] - g.transform("mean")) / g.transform("std").fillna(1.0).clip(lower=1e-4)).fillna(0.0)
        p_pos = (0.45 * va_df["lr"] + 0.35 * va_df["hgb"] + 0.20 * va_df["mlp"]).to_numpy()

        if mode_aware and feat_cols_neg is not None:
            # 2) No-GL/ICE model trained on ALL unlocked train molecules (for Neg/uncovered test mols!)
            Xtr_n = df.loc[tr_mask, feat_cols_neg].fillna(0.0).to_numpy(dtype=np.float32)
            Xva_n = df.loc[va_mask, feat_cols_neg].fillna(0.0).to_numpy(dtype=np.float32)

            sc_lr_n, clf_lr_n = _fit_pairwise_lr(Xtr_n, ytr, gtr, C=0.06)
            p_lr_n = _pred_pairwise_lr(sc_lr_n, clf_lr_n, Xva_n)
            hgb_n = HistGradientBoostingClassifier(max_iter=120, max_depth=3, learning_rate=0.04, l2_regularization=5.0, min_samples_leaf=25, random_state=142 + fold)
            hgb_n.fit(Xtr_n, ytr)
            p_hgb_n = hgb_n.predict_proba(Xva_n)[:, 1]
            p_mlp_n = _fit_and_pred_listnet_mlp(Xtr_n, ytr, gtr, Xva_n)

            va_df_n = pd.DataFrame({"mid": df.loc[va_mask, "molecule_id"].to_numpy(), "lr": p_lr_n, "hgb": p_hgb_n, "mlp": p_mlp_n})
            for col in ("lr", "hgb", "mlp"):
                g = va_df_n.groupby("mid")[col]
                va_df_n[col] = ((va_df_n[col] - g.transform("mean")) / g.transform("std").fillna(1.0).clip(lower=1e-4)).fillna(0.0)
            p_neg = (0.45 * va_df_n["lr"] + 0.35 * va_df_n["hgb"] + 0.20 * va_df_n["mlp"]).to_numpy()

            has_gl_va = df.loc[va_mask, "has_gl"].to_numpy()
            oof_score[va_mask] = np.where(has_gl_va, p_pos, p_neg)
        else:
            oof_score[va_mask] = p_pos

    df["oof_score"] = oof_score
    res, hits = _mrr25_from_df(df, "oof_score", gt_map, cls_map, subc_map, neg_mids)
    print(
        f"[{tag:<28}] ALL={res['ALL']:.5f} | C1={res['C1']:.5f} (s1={res['C1_s1']:.4f}, ext={res['C1_ext']:.4f}) | "
        f"C2={res['C2']:.5f} (H={hits['C2']:2d}) | C3={res['C3']:.5f} (H={hits['C3']:2d}) | "
        f"C23_POS={res['C23_POS']:.4f} | C23_NEG(36)={res['C23_NEG']:.4f} (H={hits['C23_NEG']:2d})",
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

    # Identify purely Negative-mode molecules (observable from test.parquet adducts!)
    neg_mids = set()
    for mid, grp in test_df.groupby("molecule_id"):
        adds = set(grp["adduct"].astype(str).tolist())
        if all(a.endswith("-") for a in adds):
            neg_mids.add(str(mid))

    # Load union df (Top-25 + Outsiders) & inject Top-12 GL/ICE outsider scores
    u = pd.read_parquet(WORK_DIR / "clean502525_union_features.parquet")
    gl_out = json.loads((WORK_DIR / "outsider_top12_gl_out.json").read_text())
    ice_out = json.loads((WORK_DIR / "outsider_top12_ice_out.json").read_text())

    # Inject outsider GL/ICE scores where missing
    gl_vals = u["gl"].to_numpy(dtype=np.float64, copy=True)
    ice_vals = u["ice"].to_numpy(dtype=np.float64, copy=True)
    for i, (mid, smi) in enumerate(zip(u["molecule_id"].tolist(), u["smiles"].tolist())):
        if np.isnan(gl_vals[i]) and mid in gl_out and gl_out[mid].get(smi) is not None:
            gl_vals[i] = float(gl_out[mid][smi])
        if np.isnan(ice_vals[i]) and mid in ice_out and ice_out[mid].get(smi) is not None:
            ice_vals[i] = float(ice_out[mid][smi])
    u["gl"] = gl_vals
    u["ice"] = ice_vals
    u["is_outsider"] = (u["sub_inv_rk"] == 0).astype(np.float32)

    # Keep Top-25 + Top-12 v7/m2s outsiders per molecule (same pool size as H6)
    u["out_rank_key"] = np.where(
        u["is_outsider"] > 0,
        0.5 * u["scr_v7_cos"].fillna(0) + 0.5 * u["m2s_comb"].fillna(0),
        10.0 + u["sub_inv_rk"],
    )
    # Keep all Top-25 + Top-12 outsiders
    u_top25 = u[u["is_outsider"] == 0]
    u_out12 = u[u["is_outsider"] == 1].sort_values("out_rank_key", ascending=False).groupby("molecule_id", sort=False).head(12)
    df_h6 = pd.concat([u_top25, u_out12], ignore_index=True)

    # Baseline 0.512
    res_base, hits_base = _mrr25_from_df(u_top25, "sub_inv_rk", gt_map, cls_map, subc_map, neg_mids)
    print(
        f"[0.512 Baseline              ] ALL={res_base['ALL']:.5f} | C1={res_base['C1']:.5f} (s1={res_base['C1_s1']:.4f}, ext={res_base['C1_ext']:.4f}) | "
        f"C2={res_base['C2']:.5f} (H={hits_base['C2']:2d}) | C3={res_base['C3']:.5f} (H={hits_base['C3']:2d}) | "
        f"C23_POS={res_base['C23_POS']:.4f} | C23_NEG(36)={res_base['C23_NEG']:.4f} (H={hits_base['C23_NEG']:2d})",
        flush=True,
    )

    # Engineer group features
    score_cols_base = ["gl", "ice", "neural_fp", "scr_v4_cos", "scr_v4_pair", "scr_v6_cos", "scr_v6_pair", "scr_v7_cos", "scr_v7_pair"]
    score_cols_v8 = score_cols_base + ["scr_v8_cos", "scr_v8_pair"]
    score_cols_m2s = score_cols_v8 + ["m2s_frag", "m2s_nl", "m2s_comb"]

    _add_group_feats(df_h6, score_cols_m2s)
    df_h6["n_models_rk1"] = (
        df_h6["gl_is1"] + df_h6["ice_is1"] + df_h6["scr_v7_cos_is1"] + df_h6["scr_v8_pair_is1"] + df_h6["m2s_comb_is1"]
    ).astype(np.float32)
    df_h6["n_models_rk1_nogl"] = (
        df_h6["neural_fp_is1"] + df_h6["scr_v7_cos_is1"] + df_h6["scr_v8_pair_is1"] + df_h6["m2s_comb_is1"] + df_h6["m2s_frag_is1"]
    ).astype(np.float32)

    def _feat_list(cols, extra):
        out = list(extra)
        for c in cols:
            out.extend([f"{c}_z", f"{c}_gap", f"{c}_rr", f"{c}_is1"])
        return out

    f_h6 = _feat_list(score_cols_base, ["sub_inv_rk", "is_outsider"])
    f_v8 = _feat_list(score_cols_v8, ["sub_inv_rk", "is_outsider"])
    f_m2s = _feat_list(score_cols_m2s, ["sub_inv_rk", "is_outsider", "n_models_rk1"])
    score_cols_neg = ["neural_fp", "scr_v4_cos", "scr_v4_pair", "scr_v6_cos", "scr_v6_pair", "scr_v7_cos", "scr_v7_pair", "scr_v8_cos", "scr_v8_pair", "m2s_frag", "m2s_nl", "m2s_comb"]
    f_neg = _feat_list(score_cols_neg, ["sub_inv_rk", "is_outsider", "n_models_rk1_nogl"])

    run_5fold_ensemble(df_h6, f_h6, None, gt_map, cls_map, subc_map, neg_mids, mode_aware=False, tag="H6_ref (v4+v6+v7+GL/ICE)")
    run_5fold_ensemble(df_h6, f_v8, None, gt_map, cls_map, subc_map, neg_mids, mode_aware=False, tag="H8_0 (+v8_PureReal)")
    run_5fold_ensemble(df_h6, f_m2s, None, gt_map, cls_map, subc_map, neg_mids, mode_aware=False, tag="H8a (+Mol2Spec Unified)")
    df_h8b, _, _ = run_5fold_ensemble(df_h6, f_m2s, f_neg, gt_map, cls_map, subc_map, neg_mids, mode_aware=True, tag="H8b (+Mol2Spec Mode-Aware!)")

    # Now test H8c: Strictly-Additive PubChem 100M ±0.5ppm Wide Recall (ranked by Mol2Spec + v8 + GL/ICE!)
    pc = pd.read_parquet(WORK_DIR / "clean502525_pc100m_new.parquet")
    pc_gl = json.loads((WORK_DIR / "pc100m_top8_gl_out.json").read_text())
    pc_ice = json.loads((WORK_DIR / "pc100m_top8_ice_out.json").read_text())
    pc["gl"] = [float(pc_gl[m][s]) if (m in pc_gl and pc_gl[m].get(s) is not None) else np.nan for m, s in zip(pc["molecule_id"], pc["smiles"])]
    pc["ice"] = [float(pc_ice[m][s]) if (m in pc_ice and pc_ice[m].get(s) is not None) else np.nan for m, s in zip(pc["molecule_id"], pc["smiles"])]

    # Combine Mol2Spec + v78 to pick Top-8 NEW PubChem 100M candidates per unlocked molecule!
    pc["pc_sel_score"] = (
        0.45 * pc["m2s_comb"].fillna(0)
        + 0.15 * pc["m2s_frag"].fillna(0)
        + 0.40 * pc["v78_score"].fillna(0)
    )
    for k in (4, 8, 12):
        tk = pc.sort_values("pc_sel_score", ascending=False).groupby("molecule_id", sort=False).head(k)
        print(f"[H8c-PC] Mol2Spec+v78 Top-{k:<2} NEW PubChem 100M GT hits: {tk['is_gt'].sum()} ({tk.groupby('class_label')['is_gt'].sum().to_dict()})", flush=True)

    # Strictly-additive tail injection (Ranks 22..25) or GL/ICE-gated promotion of Top-4 NEW PubChem 100M
    pc_top4 = pc.sort_values("pc_sel_score", ascending=False).groupby("molecule_id", sort=False).head(4)
    pc_by_mid = {m: g for m, g in pc_top4.groupby("molecule_id", sort=False)}
    lock_mids = set(df_h8b.loc[(df_h8b["mol_lib_max"] >= 0.85) | (df_h8b["extlib_promo"] == 1), "molecule_id"].unique())

    for n_tail in (2, 3, 4):
        rows_final = []
        for mid, grp in df_h8b.groupby("molecule_id", sort=False):
            g_sorted = grp.sort_values("oof_score", ascending=False)
            iks = []
            seen = set()
            for ik in g_sorted["ik14"].tolist():
                if ik not in seen:
                    seen.add(ik)
                    iks.append(ik)
            if mid not in lock_mids and mid in pc_by_mid:
                pg = pc_by_mid[mid]
                # If a NEW PubChem cand beats max GLACIER of Top-25 by +0.03, promote to Rank 3!
                max_gl = float(grp["gl"].max()) if grp["gl"].notna().any() else np.nan
                new_iks = []
                promo_ik = None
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
            iks = iks[:25]
            for rk, ik in enumerate(iks):
                rows_final.append({"molecule_id": mid, "ik14": ik, "s": 25.0 - rk})
        df_fin = pd.DataFrame(rows_final)
        res_f, hits_f = _mrr25_from_df(df_fin, "s", gt_map, cls_map, subc_map, neg_mids)
        print(
            f"[H8c (+PC100M tail={n_tail}+GLprm)] ALL={res_f['ALL']:.5f} | C1={res_f['C1']:.5f} (s1={res_f['C1_s1']:.4f}, ext={res_f['C1_ext']:.4f}) | "
            f"C2={res_f['C2']:.5f} (H={hits_f['C2']:2d}) | C3={res_f['C3']:.5f} (H={hits_f['C3']:2d}) | "
            f"C23_POS={res_f['C23_POS']:.4f} | C23_NEG(36)={res_f['C23_NEG']:.4f} (H={hits_f['C23_NEG']:2d})",
            flush=True,
        )

    print(f"[H8] Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
