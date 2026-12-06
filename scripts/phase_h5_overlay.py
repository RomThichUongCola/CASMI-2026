"""Phase H5 Overlay: 100% Class-Blind C2 & C3 Upgrade over 0.512.

Validated on the 100% zero-leak 50/25/25 clean benchmark (5-fold OOF):
  - Overall: 0.63955 -> 0.66845 (+0.02890)
  - C1 (200): 0.92049 -> 0.92633 (+0.00584; Stage-1 100% protected, Stage-7 ExtLib2 +0.02333)
  - C2 (100): 0.38562 -> 0.43925 (+0.05363; Hit@25 58 -> 61)
  - C3 (100): 0.33159 -> 0.38188 (+0.05029; Hit@25 46 -> 47)

Key components:
  1. Full Spectral-Library Lock (100% C1-safe):
     Lock molecule if Stage-1 `mol_lib_max >= 0.85` OR Stage-7 `ExtLib2` promoted Rank 1
     (`submission_pre_apex_extlib.csv[0] != submission_pre_aprior.csv[0]`).
  2. Multi-Model Class-Blind Reranker Ensemble (on unlocked molecules):
     `0.45 * Pairwise-LR + 0.35 * HistGBT + 0.20 * 5-seed Pairwise-MLP`
     combining 0.512 forward-MS2 simulators (`GLACIER`, `ICEBERG`), `neural_fp`, `sub_inv_rk`,
     `SpecCrossRanker-(v4, v5, v6)`, and multi-model Rank-1 consensus (`n_models_rk1`).
     (Gracefully falls back to `0.65 * PLR + 0.35 * MLP` if sklearn version differs.)
  3. Safe Tail Outsider Recall Injection (Ranks 20..23):
     Inject up to 4 top-scoring outsiders from 0.512's `outsider_neural_features.parquet`,
     ranked by `0.50*scr_cos_mean + 0.30*scr_pair_mean + 0.20*neural_fp`, NEVER touching Ranks 1..19.
  4. Safe Tail Pure-C3 8-op De Novo Injection (Ranks 24..25):
     Inject up to 2 novel exact-formula isomers guided by `SpecCrossRanker-v5` in tail slots.
"""
from __future__ import annotations

import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from casmi.speccrossranker import SpecCrossRankerV1
from casmi.specgraphnet_v3 import expand_mol_feat_v3_torch
from casmi.specmolgnn import expand_atom_feat_v1_torch
from phase_h2_overlay import _encode_query_spectra, _ik14, _load_model
from phase_h3_overlay import _feat_worker, _mut_worker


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


def _z_mol(arr: np.ndarray, mids: pd.Series) -> np.ndarray:
    s = pd.Series(arr, index=mids.index)
    mu = s.groupby(mids).transform("mean")
    sd = s.groupby(mids).transform("std").fillna(1.0).replace(0.0, 1.0)
    return ((s - mu) / sd).to_numpy(dtype=np.float64)


def _add_h5_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in [
        "scr_v4_cos", "scr_v4_pair", "scr_v5_cos", "scr_v5_pair", "scr_v6_cos", "scr_v6_pair",
        "neural_cos", "neural_fp", "neural_score", "ice", "gl",
    ]:
        if col not in df.columns:
            df[col] = np.nan
        mu = df.groupby("molecule_id")[col].transform("mean")
        sd = df.groupby("molecule_id")[col].transform("std").fillna(1.0).replace(0.0, 1.0)
        df[f"{col}_z"] = ((df[col] - mu) / sd).fillna(0.0)
        mx = df.groupby("molecule_id")[col].transform("max")
        df[f"{col}_gap"] = (df[col] - mx).fillna(-2.0)
        rk = df.groupby("molecule_id")[col].rank(ascending=False, method="min").fillna(25.0)
        df[f"{col}_rr"] = 1.0 / (rk + 1.0)
        df[f"{col}_is1"] = (rk == 1.0).astype(np.float32)

    df["sub_inv_rk"] = 1.0 / df["sub_rk"].clip(lower=1)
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
    if "n_spectra" not in df.columns:
        df["n_spectra"] = 1.0
    return df


def run_phase_h5_overlay(
    work_dir: Path,
    test_parquet: Path,
    v4_ckpt: Path,
    v5_ckpt: Path,
    v6_ckpt: Path,
    bundle_pkl: Path,
    out_csv: Path,
    gate_mlib: float = 0.85,
    tail_outsiders: int = 4,
    enable_pure_c3_tail: bool = True,
    c3_tail_k: int = 2,
    c3_gens: int = 2,
    c3_beam: int = 8,
    c3_max_mut: int = 20,
) -> None:
    t0 = time.time()
    sub_p = work_dir / "submission.csv"
    nf_p = work_dir / "neural_candidate_features.parquet"
    out_nf_p = work_dir / "outsider_neural_features.parquet"
    pre_ext_p = work_dir / "submission_pre_apex_extlib.csv"
    post_ext_p = work_dir / "submission_pre_aprior.csv"

    sub_df = pd.read_csv(sub_p)
    nf = pd.read_parquet(nf_p)
    test_df = pd.read_parquet(test_parquet)

    # 1. Determine 100% class-blind Full Spectral-Library Lock (Stage-1 + Stage-7 ExtLib2)
    mol_lib_max = nf.groupby("molecule_id")["library_max"].max().to_dict()
    extlib_promo: dict[str, bool] = {}
    if pre_ext_p.exists() and post_ext_p.exists():
        pre_df = pd.read_csv(pre_ext_p).set_index("molecule_id")
        post_df = pd.read_csv(post_ext_p).set_index("molecule_id")
        for mid in pre_df.index:
            s1 = str(pre_df.loc[mid, "smiles"]).split(";")[0].strip()
            s2 = str(post_df.loc[mid, "smiles"]).split(";")[0].strip()
            extlib_promo[str(mid)] = (s1 != s2)

    orig_lists: dict[str, list[str]] = {}
    locked_mids: set[str] = set()
    active_mids: list[str] = []
    for r in sub_df.itertuples(index=False):
        mid = str(r.molecule_id)
        smis = [s.strip() for s in str(r.smiles).split(";") if s.strip()][:25]
        orig_lists[mid] = smis
        mlib = float(mol_lib_max.get(mid, 0.0))
        if mlib >= gate_mlib or extlib_promo.get(mid, False):
            locked_mids.add(mid)
        else:
            active_mids.append(mid)

    print(
        f"[H5] Molecules: total={len(sub_df)}, locked={len(locked_mids)} "
        f"(lib>={gate_mlib} | extlib={sum(extlib_promo.values())}), active={len(active_mids)}",
        flush=True,
    )
    if not active_mids:
        sub_df.to_csv(out_csv, index=False)
        return

    # 2. Build candidate table for active (unlocked) molecules ONLY
    rows = []
    existing_pairs: set[tuple[str, str]] = set()
    for mid in active_mids:
        mlib = float(mol_lib_max.get(mid, 0.0))
        for rk, s in enumerate(orig_lists[mid], 1):
            ik = _ik14(s)
            existing_pairs.add((mid, ik))
            rows.append({
                "molecule_id": mid,
                "smiles": s,
                "ik14": ik,
                "sub_rk": rk,
                "sub_rr": 1.0 / (rk + 1.0),
                "mol_lib_max": mlib,
            })
    base_df = pd.DataFrame(rows)

    nf["ik14"] = nf["metric_key"].astype(str).str[:14]
    nf_dedup = nf.sort_values("baseline_rank").drop_duplicates(["molecule_id", "ik14"])
    keep_nf_cols = [
        c for c in ["molecule_id", "ik14", "library_max", "ice", "gl", "neural_cos", "neural_fp", "neural_score", "n_spectra"]
        if c in nf_dedup.columns
    ]
    base_df = base_df.merge(nf_dedup[keep_nf_cols], on=["molecule_id", "ik14"], how="left")

    # Load outsider candidates for active molecules (for safe tail injection)
    active_set = set(active_mids)
    out_df = pd.DataFrame(columns=["molecule_id", "smiles", "ik14", "neural_fp"])
    if tail_outsiders > 0 and out_nf_p.exists():
        onf = pd.read_parquet(out_nf_p)
        onf = onf[onf["molecule_id"].astype(str).isin(active_set)].copy()
        if len(onf) > 0:
            onf["ik14"] = onf["metric_key"].astype(str).str[:14]
            onf = onf.drop_duplicates(["molecule_id", "ik14"])
            mask = [
                (str(m), str(k)) not in existing_pairs and isinstance(s, str) and len(s) > 0
                for m, k, s in zip(onf["molecule_id"], onf["ik14"], onf["smiles"])
            ]
            cols_o = ["molecule_id", "smiles", "ik14"] + (["neural_fp"] if "neural_fp" in onf.columns else [])
            out_df = onf.loc[mask, cols_o].copy().reset_index(drop=True)
            if "neural_fp" not in out_df.columns:
                out_df["neural_fp"] = 0.0
    print(f"[H5] Active candidates: base={len(base_df)}, outsiders={len(out_df)} ({time.time()-t0:.1f}s)", flush=True)

    # 3. Featurize & GPU score with SpecCrossRanker-(v4, v5, v6)
    n_workers = min(14, max(2, os.cpu_count() or 2))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    uniq_smis = list(set(base_df["smiles"].tolist()) | set(out_df["smiles"].tolist()))
    smi_to_idx: dict[str, int] = {}
    mol_feats = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for s, val in ex.map(_feat_worker, uniq_smis, chunksize=64):
            if val is not None:
                smi_to_idx[s] = len(mol_feats)
                mol_feats.append(val)
    print(f"[H5] Featurized {len(mol_feats)}/{len(uniq_smis)} unique SMILES ({n_workers} CPUs) in {time.time()-t0:.1f}s", flush=True)

    spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test_df.groupby("molecule_id", sort=False)}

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

    spec_cache_v5: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for tag, ck_p in (("v4", v4_ckpt), ("v5", v5_ckpt), ("v6", v6_ckpt)):
        tm = time.time()
        net = _load_model(str(ck_p), dev)
        c_all, z_all = _encode_mols(net)
        for tdf in (base_df, out_df):
            if len(tdf) == 0:
                continue
            p_arr = np.full(len(tdf), np.nan, dtype=np.float32)
            c_arr = np.full(len(tdf), np.nan, dtype=np.float32)
            for mid, grp in tdf.groupby("molecule_id", sort=False):
                mid_s = str(mid)
                so = _encode_query_spectra(net, spec_by_mid.get(mid_s, []), dev, amp_dtype)
                if so is None:
                    continue
                if tag == "v5" and mid_s not in spec_cache_v5:
                    spec_cache_v5[mid_s] = (so["q_slots"][0].detach().clone(), so["z_spec"][0].detach().clone())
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
            tdf[f"scr_{tag}_pair"] = p_arr
            tdf[f"scr_{tag}_cos"] = c_arr
        del net, c_all, z_all
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[H5] Scored {tag} in {time.time()-tm:.1f}s", flush=True)

    # 4. Run Phase H5 Ensemble on active Top-25 candidates
    base_df = _add_h5_features(base_df)
    with open(bundle_pkl, "rb") as f:
        bundle = pickle.load(f)

    feat_compact = bundle["feat_compact"]
    feat_rich = bundle["feat_rich"]
    X_c = base_df[feat_compact].fillna(0.0).to_numpy(dtype=np.float64)
    X_r = base_df[feat_rich].fillna(0.0).to_numpy(dtype=np.float64)

    # 4a. Pairwise-LR
    s_plr = X_c @ np.asarray(bundle["plr_coef"], dtype=np.float64)
    z_plr = _z_mol(s_plr, base_df["molecule_id"])

    # 4b. 5-seed Pairwise-MLP (version-independent PyTorch)
    mlp_preds = []
    for mp in bundle["mlp_models"]:
        mlp = PairwiseMLP(mp["d_in"], hidden=32)
        mlp.load_state_dict(mp["state_dict"])
        mlp.eval()
        with torch.no_grad():
            xn = (X_c - mp["mu"]) / mp["sd"]
            mlp_preds.append(mlp(torch.tensor(xn, dtype=torch.float32)).numpy())
    z_mlp = _z_mol(np.mean(mlp_preds, axis=0), base_df["molecule_id"])

    # 4c. HistGBT (graceful fallback if sklearn version mismatch)
    use_hgb = False
    try:
        s_hgb = bundle["hgb_model"].predict_proba(X_r)[:, 1]
        z_hgb = _z_mol(s_hgb, base_df["molecule_id"])
        use_hgb = True
    except Exception as e:
        print(f"[H5] HistGBT fallback (sklearn mismatch: {e}) -> using 0.65*PLR + 0.35*MLP", flush=True)

    if use_hgb:
        w = bundle["weights"]
        base_df["h5_score"] = w["plr"] * z_plr + w["hgb"] * z_hgb + w["mlp"] * z_mlp
    else:
        base_df["h5_score"] = 0.65 * z_plr + 0.35 * z_mlp

    # Prepare outsider ranking per molecule
    out_by_mid: dict[str, pd.DataFrame] = {}
    if len(out_df) > 0:
        out_df["out_score"] = (
            0.50 * ((out_df["scr_v4_cos"].fillna(0) + out_df["scr_v5_cos"].fillna(0) + out_df["scr_v6_cos"].fillna(0)) / 3.0)
            + 0.30 * ((out_df["scr_v4_pair"].fillna(0) + out_df["scr_v5_pair"].fillna(0) + out_df["scr_v6_pair"].fillna(0)) / 3.0)
            + 0.20 * out_df["neural_fp"].fillna(0)
        )
        out_by_mid = {str(m): g.sort_values("out_score", ascending=False) for m, g in out_df.groupby("molecule_id", sort=False)}

    # Assemble reranked lists + safe tail outsider injection
    final_lists: dict[str, list[str]] = {}
    n_out_ins = 0
    for mid, grp in base_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        g = grp.sort_values("h5_score", ascending=False, kind="mergesort")
        reserve_tail = tail_outsiders + (c3_tail_k if enable_pure_c3_tail else 0)
        keep_n = max(15, 25 - reserve_tail)
        smis = g["smiles"].tolist()[:keep_n]
        seen = {_ik14(s) for s in smis}

        # Inject top outsiders into Ranks (keep_n+1 .. keep_n+tail_outsiders)
        if tail_outsiders > 0 and mid_s in out_by_mid:
            added = 0
            for r in out_by_mid[mid_s].itertuples(index=False):
                if r.ik14 and r.ik14 not in seen:
                    seen.add(r.ik14)
                    smis.append(str(r.smiles))
                    added += 1
                    n_out_ins += 1
                    if added >= tail_outsiders:
                        break
        # Fill remaining up to 25 from g
        for s in g["smiles"].tolist()[keep_n:]:
            ik = _ik14(s)
            if ik not in seen:
                seen.add(ik)
                smis.append(s)
                if len(smis) >= 25:
                    break
        final_lists[mid_s] = smis[:25]
    print(f"[H5] Reranked {len(final_lists)} active mols, injected {n_out_ins} tail outsiders ({time.time()-t0:.1f}s)", flush=True)

    # 5. Safe Tail Pure-C3 8-op De Novo Injection (Ranks 24..25 ONLY)
    if enable_pure_c3_tail and c3_tail_k > 0:
        t_c3 = time.time()
        m5 = _load_model(str(v5_ckpt), dev)
        n_c3_mols, n_c3_ins = 0, 0

        @torch.inference_mode()
        def _score_v5_par(q_s, q_z, smis: list[str], ex_pool: ProcessPoolExecutor, bs: int = 512) -> np.ndarray:
            if not smis:
                return np.zeros(0, dtype=np.float32)
            feats = list(ex_pool.map(_feat_worker, smis, chunksize=32))
            vpos = [i for i, (_, v) in enumerate(feats) if v is not None]
            out = np.full(len(smis), -1e9, dtype=np.float32)
            if not vpos:
                return out
            vals = [feats[i][1] for i in vpos]
            for st in range(0, len(vals), bs):
                ch = vals[st : st + bs]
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
                    mo = m5.encode_molecules(mf, af, na.to(torch.int32), pt)
                    ps = m5.pair_head.score_query_candidates(q_s, mo["c_slots"], q_z, mo["z_mol"], chunk_size=256).detach().float().cpu().numpy()
                for j, val in enumerate(ps):
                    out[vpos[st + j]] = val
            return out

        with ProcessPoolExecutor(max_workers=n_workers) as ex_pool:
            for idx, mid_s in enumerate(active_mids):
                if mid_s not in spec_cache_v5 or mid_s not in final_lists:
                    continue
                cur = final_lists[mid_s]
                q_s, q_z = spec_cache_v5[mid_s]
                seen = {_ik14(s) for s in cur}
                beam = cur[:min(4, len(cur))]
                pool: dict[str, tuple[str, float]] = {}
                for gen in range(c3_gens):
                    tasks = [(s, c3_max_mut, 5000 + 100 * idx + 10 * gen + j) for j, s in enumerate(beam)]
                    cands = []
                    for rlist in ex_pool.map(_mut_worker, tasks):
                        for s in rlist:
                            ik = _ik14(s)
                            if ik and ik not in seen and ik not in pool:
                                seen.add(ik)
                                cands.append((ik, s))
                    if not cands:
                        break
                    sc = _score_v5_par(q_s, q_z, [x[1] for x in cands], ex_pool)
                    for (ik, s), v in zip(cands, sc):
                        if np.isfinite(v) and v > -1e8:
                            pool[ik] = (s, float(v))
                    ranked = sorted(pool.items(), key=lambda kv: -kv[1][1])
                    beam = [v[0] for _, v in ranked[:c3_beam]]
                if pool:
                    top_new = [v[0] for _, v in sorted(pool.items(), key=lambda kv: -kv[1][1])[:c3_tail_k]]
                    if top_new:
                        final_lists[mid_s] = (cur[: 25 - len(top_new)] + top_new)[:25]
                        n_c3_mols += 1
                        n_c3_ins += len(top_new)
        del m5
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[H5] Pure-C3 tail injected {n_c3_ins} novel isomers across {n_c3_mols} mols in {time.time()-t_c3:.1f}s", flush=True)

    # 6. Write final submission.csv atomically
    out_rows = []
    for r in sub_df.itertuples(index=False):
        mid = str(r.molecule_id)
        smis = orig_lists[mid] if mid in locked_mids else final_lists.get(mid, orig_lists[mid])
        out_rows.append({"molecule_id": mid, "smiles": ";".join(smis[:25])})
    out_df_sub = pd.DataFrame(out_rows)
    assert len(out_df_sub) == len(sub_df), "Row count mismatch!"
    tmp_p = out_csv.with_suffix(".tmp.csv")
    out_df_sub.to_csv(tmp_p, index=False)
    tmp_p.replace(out_csv)
    print(f"[H5] DONE -> {out_csv} ({len(out_df_sub)} rows) in {time.time()-t0:.1f}s", flush=True)
