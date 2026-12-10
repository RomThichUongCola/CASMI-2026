"""Extract & cache SpecCrossRanker-(v4, v5, v6) + 0.512 features on the clean 50/25/25
validation cache, then benchmark class-blind C2/C3 reranking policies (5-fold OOF).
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
from sklearn.linear_model import LogisticRegression, Ridge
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
OUT_PARQUET = Path("/workspace/c2c3_dev/clean502525_cand_features.parquet")


def _ik14(s: str) -> str:
    m = Chem.MolFromSmiles(s)
    return MolToInchiKey(m)[:14] if m is not None else ""


def _eval_scores(df: pd.DataFrame, score_col: str, lock_mask: pd.Series) -> dict:
    res = {"overall": [], "C1": [], "C2": [], "C3": []}
    by_sub: dict[str, list[float]] = {}
    for mid, grp in df.groupby("molecule_id", sort=False):
        c = grp["class_label"].iloc[0]
        sc = grp["subclass"].iloc[0]
        if bool(lock_mask.loc[grp.index[0]]):
            g = grp.sort_values("sub_rk", ascending=True, kind="mergesort")
        else:
            g = grp.sort_values(score_col, ascending=False, kind="mergesort")
        hits = np.where(g["is_gt"].to_numpy() == 1)[0]
        rr = 1.0 / (int(hits[0]) + 1) if len(hits) > 0 and hits[0] < 25 else 0.0
        res["overall"].append(rr)
        res[c].append(rr)
        by_sub.setdefault(sc, []).append(rr)
    out = {k: float(np.mean(v)) for k, v in res.items()}
    out["c1_s1"] = float(np.mean(by_sub.get("c1_stage1_train", [0.0])))
    out["c1_ext"] = float(np.mean(by_sub.get("c1_stage7_extlib", [0.0])))
    return out


def main() -> None:
    t0 = time.time()
    gt = pd.read_parquet(VAL_DIR / "ground_truth.parquet")
    test_df = pd.read_parquet(VAL_DIR / "test.parquet")
    sub = pd.read_csv(CACHE_DIR / "submission.csv")
    pre_ext = pd.read_csv(CACHE_DIR / "submission_pre_apex_extlib.csv").set_index("molecule_id")
    post_ext = pd.read_csv(CACHE_DIR / "submission_pre_aprior.csv").set_index("molecule_id")
    bvt = pd.read_csv(CACHE_DIR / "submission_before_vt.csv").set_index("molecule_id")
    nf = pd.read_parquet(CACHE_DIR / "neural_candidate_features.parquet")

    gt_map = dict(zip(gt["molecule_id"], gt["inchikey14"]))
    cls_map = dict(zip(gt["molecule_id"], gt["class_label"]))
    subc_map = dict(zip(gt["molecule_id"], gt["subclass"]))

    # Map before_vt ranks
    bvt_rk_map: dict[tuple[str, str], int] = {}
    for mid, row in bvt.iterrows():
        for rk, s in enumerate([x.strip() for x in str(row["smiles"]).split(";") if x.strip()][:25], 1):
            bvt_rk_map[(str(mid), _ik14(s))] = rk

    # ExtLib2 promotion flag (100% observable, class-blind!)
    extlib_promo = {}
    for mid in pre_ext.index:
        s1 = str(pre_ext.loc[mid, "smiles"]).split(";")[0].strip()
        s2 = str(post_ext.loc[mid, "smiles"]).split(";")[0].strip()
        extlib_promo[str(mid)] = (s1 != s2)

    # Mol-level max Stage-1 library score
    mol_lib_max = nf.groupby("molecule_id")["library_max"].max().to_dict()

    # Build candidate table from submission.csv (Top-25)
    rows = []
    for r in sub.itertuples(index=False):
        mid = str(r.molecule_id)
        smis = [s.strip() for s in str(r.smiles).split(";") if s.strip()][:25]
        gik = str(gt_map[mid])[:14]
        for rk, s in enumerate(smis, 1):
            ik = _ik14(s)
            rows.append({
                "molecule_id": mid,
                "smiles": s,
                "ik14": ik,
                "sub_rk": rk,
                "sub_rr": 1.0 / (rk + 1.0),
                "bvt_rk": bvt_rk_map.get((mid, ik), 30),
                "bvt_rr": 1.0 / (bvt_rk_map.get((mid, ik), 30) + 1.0),
                "extlib_promo": int(extlib_promo.get(mid, False)),
                "mol_lib_max": float(mol_lib_max.get(mid, 0.0)),
                "class_label": cls_map[mid],
                "subclass": subc_map[mid],
                "is_gt": int(ik == gik and ik != ""),
            })
    df = pd.DataFrame(rows)

    # Merge neural_candidate_features on (molecule_id, metric_key[:14])
    nf["ik14"] = nf["metric_key"].astype(str).str[:14]
    nf_dedup = nf.sort_values("baseline_rank").drop_duplicates(["molecule_id", "ik14"])
    nf_cols = ["molecule_id", "ik14", "baseline_rank", "library_max", "proxy_gl", "ice", "gl",
               "main_rank", "prefusion_rank", "engine2_rank", "pubchem_rank",
               "neural_cos", "neural_fp", "neural_score", "neural_std", "n_spectra", "n_adducts"]
    df = df.merge(nf_dedup[nf_cols], on=["molecule_id", "ik14"], how="left")
    print(f"[bench] Base table: {len(df)} rows, {df['molecule_id'].nunique()} mols ({time.time()-t0:.1f}s)", flush=True)

    # Featurize unique SMILES using all 14 CPUs
    n_workers = min(14, max(2, os.cpu_count() or 4))
    uniq_smis = df["smiles"].unique().tolist()
    smi_to_idx = {}
    mol_feats = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for s, val in ex.map(_feat_worker, uniq_smis, chunksize=64):
            if val is not None:
                smi_to_idx[s] = len(mol_feats)
                mol_feats.append(val)
    print(f"[bench] Featurized {len(mol_feats)}/{len(uniq_smis)} SMILES with {n_workers} CPUs in {time.time()-t0:.1f}s", flush=True)

    # Group spectra by molecule_id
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
        p_arr = np.full(len(df), np.nan, dtype=np.float32)
        c_arr = np.full(len(df), np.nan, dtype=np.float32)
        for mid, grp in df.groupby("molecule_id", sort=False):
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
        df[f"scr_{tag}_pair"] = p_arr
        df[f"scr_{tag}_cos"] = c_arr
        del net, c_all, z_all
        torch.cuda.empty_cache()
        print(f"[bench] Scored {tag} in {time.time()-tm:.1f}s", flush=True)

    # Per-molecule z-score normalization of neural signals
    for col in ["scr_v4_cos", "scr_v4_pair", "scr_v5_cos", "scr_v5_pair", "scr_v6_cos", "scr_v6_pair",
                "neural_cos", "neural_fp", "neural_score", "ice", "gl", "proxy_gl"]:
        mu = df.groupby("molecule_id")[col].transform("mean")
        sd = df.groupby("molecule_id")[col].transform("std").fillna(1.0).replace(0.0, 1.0)
        df[f"{col}_z"] = ((df[col] - mu) / sd).fillna(0.0)

    df["scr_ens_cos_z"] = (df["scr_v4_cos_z"] + df["scr_v5_cos_z"] + df["scr_v6_cos_z"]) / 3.0
    df["scr_ens_pair_z"] = (df["scr_v4_pair_z"] + df["scr_v5_pair_z"] + df["scr_v6_pair_z"]) / 3.0
    df["scr_ens_all_z"] = 0.55 * df["scr_ens_cos_z"] + 0.45 * df["scr_ens_pair_z"]
    df.to_parquet(OUT_PARQUET, index=False)
    print(f"[bench] Saved {OUT_PARQUET} ({len(df)} rows)", flush=True)

    # --- BENCHMARK TABLE (100% CLASS-BLIND!) ---
    print("\n================ CLASS-BLIND BENCHMARK ON CLEAN 50/25/25 ================")
    print(f"{'Policy':<48} {'Overall':>8} {'C1(200)':>8} {'C1_s1':>7} {'C1_ext':>7} {'C2(100)':>8} {'C3(100)':>8}")
    print("-" * 100)

    def _show(label: str, col: str, lock: pd.Series):
        m = _eval_scores(df, col, lock)
        print(f"{label:<48} {m['overall']:8.5f} {m['C1']:8.5f} {m['c1_s1']:7.4f} {m['c1_ext']:7.4f} {m['C2']:8.5f} {m['C3']:8.5f}")

    all_lock = pd.Series(True, index=df.index)
    _show("0.512 Baseline (submission.csv)", "sub_rr", all_lock)
    _show("0.512 Before-VT (submission_before_vt.csv)", "bvt_rr", pd.Series(False, index=df.index))

    # Gate: Stage-1 (mol_lib_max >= thr) OR ExtLib2 promoted
    for thr in (0.65, 0.75, 0.85):
        lock = (df["mol_lib_max"] >= thr) | (df["extlib_promo"] == 1)
        # Zero-shot pure neural
        _show(f"Gate(lib>={thr}|ext) + PURE scr_ens_all_z", "scr_ens_all_z", lock)
        for w in (0.05, 0.10, 0.15, 0.25, 0.40):
            cname = f"blend_{thr}_{w}"
            df[cname] = df["sub_rr"] + w * df["scr_ens_all_z"]
            _show(f"Gate(lib>={thr}|ext) + sub_rr + {w:.2f}*scr_ens", cname, lock)

    # 5-fold Molecule-Grouped OOF Pairwise-LR (100% class-blind, trained ONLY on unlocked mols!)
    feat_cols = [
        "sub_rr", "bvt_rr",
        "scr_v4_cos_z", "scr_v4_pair_z", "scr_v5_cos_z", "scr_v5_pair_z", "scr_v6_cos_z", "scr_v6_pair_z",
        "neural_cos_z", "neural_fp_z", "neural_score_z", "ice_z", "gl_z", "proxy_gl_z",
    ]
    for thr in (0.65, 0.75, 0.85):
        lock = (df["mol_lib_max"] >= thr) | (df["extlib_promo"] == 1)
        oof = np.zeros(len(df), dtype=np.float64)
        gkf = GroupKFold(n_splits=5)
        groups = df["molecule_id"].to_numpy()
        X_all = df[feat_cols].fillna(0.0).to_numpy(dtype=np.float64)
        y_all = df["is_gt"].to_numpy()
        for tr_i, va_i in gkf.split(X_all, y_all, groups):
            # Pairwise differences inside each unlocked training molecule that has a positive
            tr_df = df.iloc[tr_i]
            tr_df = tr_df[~lock.iloc[tr_i].to_numpy()]
            px, py = [], []
            for mid, g in tr_df.groupby("molecule_id", sort=False):
                pos = g[g["is_gt"] == 1]
                neg = g[g["is_gt"] == 0]
                if len(pos) == 0 or len(neg) == 0:
                    continue
                xp = pos[feat_cols].fillna(0.0).to_numpy()[0]
                xn = neg[feat_cols].fillna(0.0).to_numpy()
                for row_n in xn:
                    px.append(xp - row_n); py.append(1)
                    px.append(row_n - xp); py.append(0)
            clf = LogisticRegression(C=0.2, max_iter=1000)
            clf.fit(np.asarray(px), np.asarray(py))
            oof[va_i] = X_all[va_i] @ clf.coef_[0]
        df[f"oof_plr_{thr}"] = oof
        _show(f"5-fold OOF Pairwise-LR (Gate lib>={thr}|ext)", f"oof_plr_{thr}", lock)


if __name__ == "__main__":
    main()
