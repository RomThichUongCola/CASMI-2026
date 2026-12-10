"""Score 0.512's `outsider_neural_features.parquet` (7,255 overflow/PubChem/Engine2 candidates)
with SpecCrossRanker-(v4, v5, v6) on 14 CPUs + RTX 3060, merge with Top-25 into a unified
candidate pool, and run 5-fold OOF class-blind reranking benchmark on clean 50/25/25.
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, "/workspace/c2c3_dev/runtime")
from casmi.speccrossranker import SpecCrossRankerV1
from casmi.specgraphnet_v3 import expand_mol_feat_v3_torch
from casmi.specmolgnn import expand_atom_feat_v1_torch
from phase_h2_overlay import _encode_query_spectra, _load_model
from phase_h3_overlay import _feat_worker

CACHE_DIR = Path("/workspace/stage_cache_502525_clean")
VAL_DIR = Path("/kaggle/input/casmi26-offline-pipeline-val")
BASE_PQ = Path("/workspace/c2c3_dev/clean502525_cand_features.parquet")
OUT_PQ = Path("/workspace/c2c3_dev/clean502525_union_features.parquet")


def _ik14(s: str) -> str:
    m = Chem.MolFromSmiles(s)
    return MolToInchiKey(m)[:14] if m is not None else ""


def main() -> None:
    t0 = time.time()
    base = pd.read_parquet(BASE_PQ)
    base["is_outsider"] = 0
    out_nf = pd.read_parquet(CACHE_DIR / "outsider_neural_features.parquet")
    gt = pd.read_parquet(VAL_DIR / "ground_truth.parquet")
    test_df = pd.read_parquet(VAL_DIR / "test.parquet")

    gt_map = dict(zip(gt["molecule_id"], gt["inchikey14"]))
    cls_map = dict(zip(gt["molecule_id"], gt["class_label"]))
    subc_map = dict(zip(gt["molecule_id"], gt["subclass"]))
    ext_map = base.groupby("molecule_id")["extlib_promo"].first().to_dict()
    mlib_map = base.groupby("molecule_id")["mol_lib_max"].first().to_dict()

    # Existing (molecule_id, ik14) pairs in Top-25
    existing = set(zip(base["molecule_id"].astype(str), base["ik14"].astype(str)))
    out_nf["ik14"] = out_nf["metric_key"].astype(str).str[:14]
    out_nf = out_nf.drop_duplicates(["molecule_id", "ik14"]).copy()
    keep_mask = [
        (str(m), str(k)) not in existing and isinstance(s, str) and len(s) > 0
        for m, k, s in zip(out_nf["molecule_id"], out_nf["ik14"], out_nf["smiles"])
    ]
    out_df = out_nf.loc[keep_mask].copy().reset_index(drop=True)
    out_df["sub_rk"] = 30
    out_df["sub_rr"] = 1.0 / 31.0
    out_df["bvt_rk"] = 30
    out_df["bvt_rr"] = 1.0 / 31.0
    out_df["extlib_promo"] = out_df["molecule_id"].map(ext_map).fillna(0).astype(int)
    out_df["mol_lib_max"] = out_df["molecule_id"].map(mlib_map).fillna(0.0).astype(float)
    out_df["class_label"] = out_df["molecule_id"].map(cls_map)
    out_df["subclass"] = out_df["molecule_id"].map(subc_map)
    out_df["is_gt"] = [int(str(k) == str(gt_map.get(str(m), ""))[:14]) for m, k in zip(out_df["molecule_id"], out_df["ik14"])]
    out_df["is_outsider"] = 1
    print(f"[union] New outsiders: {len(out_df)} rows, GT hits inside outsiders: {out_df['is_gt'].sum()} (by class: {out_df.groupby('class_label')['is_gt'].sum().to_dict()})", flush=True)

    # Featurize outsider SMILES on 14 CPUs
    n_workers = min(14, max(2, os.cpu_count() or 4))
    uniq_smis = out_df["smiles"].unique().tolist()
    smi_to_idx = {}
    mol_feats = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for s, val in ex.map(_feat_worker, uniq_smis, chunksize=64):
            if val is not None:
                smi_to_idx[s] = len(mol_feats)
                mol_feats.append(val)
    print(f"[union] Featurized {len(mol_feats)}/{len(uniq_smis)} outsider SMILES in {time.time()-t0:.1f}s", flush=True)

    spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test_df.groupby("molecule_id", sort=False)}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    @torch.inference_mode()
    def _encode_mols(net: SpecCrossRankerV1, bs: int = 512):
        n = len(mol_feats)
        cs = torch.empty((n, 16, 128), dtype=amp_dtype, device=dev)
        zm = torch.empty((n, 512), dtype=amp_dtype, device=dev)
        for st in range(0, n, bs):
            ch = mol_feats[st : st + bs]
            r2 = torch.from_numpy(np.stack([x[0] for x in ch])).to(dev)
            r3 = torch.from_numpy(np.stack([x[1] for x in ch])).to(dev)
            ap_a = torch.from_numpy(np.stack([x[2] for x in ch])).to(dev)
            mc = torch.from_numpy(np.stack([x[3] for x in ch])).to(dev)
            at = torch.from_numpy(np.stack([x[4] for x in ch])).to(dev)
            na = torch.from_numpy(np.asarray([x[5] for x in ch], dtype=np.uint8)).to(dev)
            pt = torch.from_numpy(np.stack([x[6] for x in ch])).to(dev)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                mf = expand_mol_feat_v3_torch(r2, r3, ap_a, mc)[0]
                af = expand_atom_feat_v1_torch(at, na.to(torch.int32))
                mo = net.encode_molecules(mf, af, na.to(torch.int32), pt)
                cs[st : st + len(ch)] = mo["c_slots"].to(amp_dtype)
                zm[st : st + len(ch)] = mo["z_mol"].to(amp_dtype)
        return cs, zm

    ckpts = [
        ("v4", "/workspace/c2c3_dev/ckpts/v4/speccrossranker_v4_posiso_ema.pt"),
        ("v5", "/workspace/c2c3_dev/ckpts/v5/speccrossranker_v5_posiso_25k_ema.pt"),
        ("v6", "/workspace/c2c3_dev/ckpts/v6/speccrossranker_v6_globcos_ema.pt"),
    ]
    for tag, ck_p in ckpts:
        tm = time.time()
        net = _load_model(ck_p, dev)
        c_all, z_all = _encode_mols(net)
        p_arr = np.full(len(out_df), np.nan, dtype=np.float32)
        c_arr = np.full(len(out_df), np.nan, dtype=np.float32)
        for mid, grp in out_df.groupby("molecule_id", sort=False):
            so = _encode_query_spectra(net, spec_by_mid.get(str(mid), []), dev, amp_dtype)
            if so is None:
                continue
            q_s, q_z = so["q_slots"][0], so["z_spec"][0]
            r_idxs = grp.index.to_numpy()
            m_idxs = [smi_to_idx.get(s, -1) for s in grp["smiles"].tolist()]
            vpos = [p for p, mi in enumerate(m_idxs) if mi >= 0]
            if not vpos:
                continue
            mi_t = torch.tensor([m_idxs[p] for p in vpos], dtype=torch.long, device=dev)
            with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                ps = net.pair_head.score_query_candidates(q_s, c_all[mi_t], q_z, z_all[mi_t], chunk_size=256).detach().float().cpu().numpy()
                co = (q_z.float().unsqueeze(0) * z_all[mi_t].float()).sum(dim=-1).detach().cpu().numpy()
            for j, p in enumerate(vpos):
                p_arr[r_idxs[p]] = ps[j]
                c_arr[r_idxs[p]] = co[j]
        out_df[f"scr_{tag}_pair"] = p_arr
        out_df[f"scr_{tag}_cos"] = c_arr
        del net, c_all, z_all
        torch.cuda.empty_cache()
        print(f"[union] Scored outsiders {tag} in {time.time()-tm:.1f}s", flush=True)

    # Concatenate Top-25 + Outsiders
    common_cols = [
        "molecule_id", "smiles", "ik14", "sub_rk", "sub_rr", "extlib_promo", "mol_lib_max",
        "class_label", "subclass", "is_gt", "is_outsider",
        "library_max", "ice", "gl", "neural_cos", "neural_fp", "neural_score", "neural_std",
        "scr_v4_cos", "scr_v4_pair", "scr_v5_cos", "scr_v5_pair", "scr_v6_cos", "scr_v6_pair",
    ]
    for c in common_cols:
        if c not in out_df.columns:
            out_df[c] = np.nan
        if c not in base.columns:
            base[c] = np.nan
    df = pd.concat([base[common_cols], out_df[common_cols]], ignore_index=True)

    # Compute within-molecule z-scores, gaps, and reciprocal ranks across the FULL union pool
    for col in ["scr_v4_cos", "scr_v4_pair", "scr_v5_cos", "scr_v5_pair", "scr_v6_cos", "scr_v6_pair",
                "neural_cos", "neural_fp", "neural_score", "ice", "gl"]:
        mu = df.groupby("molecule_id")[col].transform("mean")
        sd = df.groupby("molecule_id")[col].transform("std").fillna(1.0).replace(0.0, 1.0)
        df[f"{col}_z"] = ((df[col] - mu) / sd).fillna(0.0)
        mx = df.groupby("molecule_id")[col].transform("max")
        df[f"{col}_gap"] = (df[col] - mx).fillna(-2.0)
        rk = df.groupby("molecule_id")[col].rank(ascending=False, method="min").fillna(50.0)
        df[f"{col}_rr"] = 1.0 / (rk + 1.0)

    df["sub_inv_rk"] = np.where(df["is_outsider"] == 1, 0.0, 1.0 / df["sub_rk"])
    df["gl_missing"] = df["gl"].isna().astype(np.float32)
    df["ice_missing"] = df["ice"].isna().astype(np.float32)
    df["scr_cos_mean_z"] = (df["scr_v4_cos_z"] + df["scr_v5_cos_z"] + df["scr_v6_cos_z"]) / 3.0
    df["scr_pair_mean_z"] = (df["scr_v4_pair_z"] + df["scr_v5_pair_z"] + df["scr_v6_pair_z"]) / 3.0
    df["scr_cos_gap"] = (df["scr_v4_cos_gap"] + df["scr_v5_cos_gap"] + df["scr_v6_cos_gap"]) / 3.0
    df["consensus_rr"] = (df["sub_rr"] + df["gl_rr"] + df["ice_rr"] + df["neural_fp_rr"] + df["scr_v4_cos_rr"] + df["scr_v5_cos_rr"] + df["scr_v6_cos_rr"]) / 7.0
    df["gl_ice_mean_z"] = 0.6 * df["gl_z"] + 0.4 * df["ice_z"]
    df["fwd_x_scr"] = df["gl_ice_mean_z"] * df["scr_cos_mean_z"]
    df["rank_x_gl"] = df["sub_inv_rk"] * df["gl_z"]
    df.to_parquet(OUT_PQ, index=False)
    print(f"[union] Saved {OUT_PQ} ({len(df)} rows)", flush=True)

    lock85 = (df["mol_lib_max"] >= 0.85) | (df["extlib_promo"] == 1)

    def eval_scores(score_arr, lock_mask):
        res = {"overall": [], "C1": [], "C2": [], "C3": []}
        h25 = {"C1": 0, "C2": 0, "C3": 0}
        by_sub = {}
        df["_s"] = score_arr
        for mid, grp in df.groupby("molecule_id", sort=False):
            c = grp["class_label"].iloc[0]
            sc = grp["subclass"].iloc[0]
            if bool(lock_mask.loc[grp.index[0]]):
                g = grp.sort_values("sub_rk", ascending=True, kind="mergesort").head(25)
            else:
                g = grp.sort_values("_s", ascending=False, kind="mergesort").head(25)
            hits = np.where(g["is_gt"].to_numpy() == 1)[0]
            rr = 1.0 / (int(hits[0]) + 1) if len(hits) > 0 else 0.0
            res["overall"].append(rr)
            res[c].append(rr)
            if rr > 0:
                h25[c] += 1
            by_sub.setdefault(sc, []).append(rr)
        out = {k: float(np.mean(v)) for k, v in res.items()}
        out["c1_ext"] = float(np.mean(by_sub["c1_stage7_extlib"]))
        out["h25"] = h25
        return out

    feat_compact = [
        "sub_inv_rk", "sub_rr", "is_outsider", "gl_z", "ice_z", "gl_gap", "ice_gap",
        "neural_fp_z", "neural_score_z", "scr_cos_mean_z", "scr_pair_mean_z", "scr_cos_gap", "consensus_rr",
    ]
    feat_rich = feat_compact + [
        "scr_v4_cos_z", "scr_v5_cos_z", "scr_v6_cos_z", "scr_v4_pair_z", "scr_v5_pair_z",
        "gl_missing", "ice_missing", "fwd_x_scr", "rank_x_gl", "mol_lib_max",
    ]

    gkf = GroupKFold(n_splits=5)
    groups = df["molecule_id"].to_numpy()
    y_all = df["is_gt"].to_numpy()

    # 1. Pairwise-LR on Union
    oof_plr = np.zeros(len(df))
    X_c = df[feat_compact].fillna(0.0).to_numpy(dtype=np.float64)
    for tr_i, va_i in gkf.split(X_c, y_all, groups):
        tr_df = df.iloc[tr_i][~lock85.iloc[tr_i].to_numpy()]
        px, py = [], []
        for mid, g in tr_df.groupby("molecule_id", sort=False):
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

    # 2. HistGBT on Union
    oof_hgb = np.zeros(len(df))
    X_r = df[feat_rich].fillna(0.0).to_numpy(dtype=np.float64)
    for tr_i, va_i in gkf.split(X_r, y_all, groups):
        mask_tr = ~lock85.iloc[tr_i].to_numpy()
        hgb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.04, max_iter=140, min_samples_leaf=20, l2_regularization=5.0, random_state=42)
        hgb.fit(X_r[tr_i][mask_tr], y_all[tr_i][mask_tr])
        oof_hgb[va_i] = hgb.predict_proba(X_r[va_i])[:, 1]

    def z_mol(arr):
        s = pd.Series(arr, index=df.index)
        return ((s - s.groupby(df["molecule_id"]).transform("mean")) / s.groupby(df["molecule_id"]).transform("std").fillna(1.0).replace(0.0, 1.0)).to_numpy()

    oof_ens = 0.60 * z_mol(oof_plr) + 0.40 * z_mol(oof_hgb)

    print("\n================ UNION (TOP-25 + 7,255 OUTSIDERS) 5-FOLD OOF ================")
    for label, arr, lk in [
        ("0.512 Baseline (Top-25)", df["sub_rr"].to_numpy(), pd.Series(True, index=df.index)),
        ("Union + Pairwise-LR (lock>=0.85|ext)", oof_plr, lock85),
        ("Union + HistGBT (lock>=0.85|ext)", oof_hgb, lock85),
        ("Union + 0.60*PLR + 0.40*HGB (lock>=0.85|ext)", oof_ens, lock85),
    ]:
        m = eval_scores(arr, lk)
        print(f"{label:<46} Overall={m['overall']:.5f} | C1={m['C1']:.5f} (ext={m['c1_ext']:.4f}) | C2={m['C2']:.5f} (h25={m['h25']['C2']}) | C3={m['C3']:.5f} (h25={m['h25']['C3']})")


if __name__ == "__main__":
    main()
