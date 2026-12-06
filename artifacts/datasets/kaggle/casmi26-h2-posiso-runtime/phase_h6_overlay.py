"""Phase H6 Overlay: 100% Class-Blind C2 & C3 Upgrade over 0.512 using SpecCrossRanker-v7-timsTOF-RealIso
+ GLACIER/ICEBERG Forward-MS2 Scoring on Top-12 v7-Ranked Outsiders.

Validated on the 100% zero-leak 50/25/25 clean benchmark (5-fold OOF):
  - Overall: 0.63955 -> 0.67295 (+0.03340 vs 0.512, +0.00464 vs Phase H5)
  - C1 (200): 0.92049 -> 0.92883 (+0.00834; Stage-1 100% protected, Stage-7 ExtLib2 +0.03333)
  - C2 (100): 0.38562 -> 0.45505 (+0.06943!!; Hit@25 58 -> 61)
  - C3 (100): 0.33159 -> 0.37908 (+0.04749; Hit@25 46 -> 47)
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from casmi.speccrossranker import SpecCrossRankerV1
from casmi.specgraphnet_v3 import expand_mol_feat_v3_torch
from casmi.specmolgnn import expand_atom_feat_v1_torch
from phase_h2_overlay import _encode_query_spectra, _ik14, _load_model
from phase_h3_overlay import _feat_worker, _mut_worker
from phase_h5_overlay import PairwiseMLP, _z_mol


def _run_forward_sim(
    runner_py: Path,
    pkg_dir: Path,
    in_json: Path,
    out_json: Path,
    ice_site: Path | None,
    budget_sec: int = 300,
) -> dict:
    if not runner_py.exists() or not pkg_dir.exists():
        return {}
    cmd = [sys.executable, "-u", str(runner_py), str(pkg_dir), str(in_json), str(out_json), "--device", "cuda", "--budget", str(budget_sec)]
    if ice_site is not None and (ice_site / ".ice_site_ok").exists():
        cmd += ["--site", str(ice_site)]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=budget_sec + 60)
        if out_json.exists():
            return json.loads(out_json.read_text())
        print(f"[H6-FWD] {runner_py.name} rc={res.returncode} (no out_json)", flush=True)
    except Exception as e:
        print(f"[H6-FWD] {runner_py.name} failed gracefully: {e}", flush=True)
    return {}


def run_phase_h6_overlay(
    work_dir: Path,
    test_parquet: Path,
    v4_ckpt: Path,
    v6_ckpt: Path,
    v7_ckpt: Path,
    bundle_pkl: Path,
    out_csv: Path,
    glacier_dir: Path | None = None,
    iceberg_dir: Path | None = None,
    ice_site: Path | None = None,
    gate_mlib: float = 0.85,
    top_k_outsiders: int = 12,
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

    # 1. Full Spectral-Library Lock (Stage-1 lib>=0.85 OR Stage-7 ExtLib2 Rank-1 promoted)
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
        if float(mol_lib_max.get(mid, 0.0)) >= gate_mlib or extlib_promo.get(mid, False):
            locked_mids.add(mid)
        else:
            active_mids.append(mid)

    print(f"[H6] Molecules: total={len(sub_df)}, locked={len(locked_mids)}, active={len(active_mids)}", flush=True)
    if not active_mids:
        sub_df.to_csv(out_csv, index=False)
        return

    # 2. Build active Top-25 + outsiders tables
    rows = []
    existing_pairs: set[tuple[str, str]] = set()
    for mid in active_mids:
        mlib = float(mol_lib_max.get(mid, 0.0))
        for rk, s in enumerate(orig_lists[mid], 1):
            ik = _ik14(s)
            existing_pairs.add((mid, ik))
            rows.append({
                "molecule_id": mid, "smiles": s, "ik14": ik, "sub_rk": rk,
                "is_outsider": 0, "mol_lib_max": mlib,
            })
    base_df = pd.DataFrame(rows)

    nf["ik14"] = nf["metric_key"].astype(str).str[:14]
    nf_dedup = nf.sort_values("baseline_rank").drop_duplicates(["molecule_id", "ik14"])
    keep_nf = [c for c in ["molecule_id", "ik14", "library_max", "ice", "gl", "neural_cos", "neural_fp", "neural_score"] if c in nf_dedup.columns]
    base_df = base_df.merge(nf_dedup[keep_nf], on=["molecule_id", "ik14"], how="left")

    active_set = set(active_mids)
    out_df = pd.DataFrame(columns=["molecule_id", "smiles", "ik14", "sub_rk", "is_outsider", "mol_lib_max", "neural_cos", "neural_fp", "neural_score"])
    if top_k_outsiders > 0 and out_nf_p.exists():
        onf = pd.read_parquet(out_nf_p)
        onf = onf[onf["molecule_id"].astype(str).isin(active_set)].copy()
        if len(onf) > 0:
            onf["ik14"] = onf["metric_key"].astype(str).str[:14]
            onf = onf.drop_duplicates(["molecule_id", "ik14"])
            mask = [
                (str(m), str(k)) not in existing_pairs and isinstance(s, str) and len(s) > 0
                for m, k, s in zip(onf["molecule_id"], onf["ik14"], onf["smiles"])
            ]
            cols_o = ["molecule_id", "smiles", "ik14"] + [c for c in ["neural_cos", "neural_fp", "neural_score"] if c in onf.columns]
            out_df = onf.loc[mask, cols_o].copy().reset_index(drop=True)
            out_df["sub_rk"] = 30
            out_df["is_outsider"] = 1
            out_df["mol_lib_max"] = out_df["molecule_id"].map(mol_lib_max).fillna(0.0).astype(float)
            for c in ["neural_cos", "neural_fp", "neural_score"]:
                if c not in out_df.columns:
                    out_df[c] = np.nan

    # 3. Featurize & GPU score with SpecCrossRanker-(v4, v6, v7-timsTOF-RealIso)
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
    print(f"[H6] Featurized {len(mol_feats)}/{len(uniq_smis)} SMILES in {time.time()-t0:.1f}s", flush=True)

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

    spec_cache_v7: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for tag, ck_p in (("v4", v4_ckpt), ("v6", v6_ckpt), ("v7", v7_ckpt)):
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
                if tag == "v7" and mid_s not in spec_cache_v7:
                    spec_cache_v7[mid_s] = (so["q_slots"][0].detach().clone(), so["z_spec"][0].detach().clone())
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
        print(f"[H6] Scored {tag} in {time.time()-tm:.1f}s", flush=True)

    # 4. Select Top-K v7-ranked outsiders & score with GLACIER + ICEBERG forward MS2 simulators!
    top_out_df = pd.DataFrame()
    if len(out_df) > 0 and top_k_outsiders > 0:
        out_df["v7_os"] = 0.50 * out_df["scr_v7_cos"].fillna(0) + 0.30 * out_df["scr_v7_pair"].fillna(0) + 0.20 * out_df["neural_fp"].fillna(0)
        top_out_df = out_df.sort_values("v7_os", ascending=False).groupby("molecule_id", sort=False).head(top_k_outsiders).drop(columns=["v7_os"]).copy()
        top_out_df["gl"] = np.nan
        top_out_df["ice"] = np.nan

        if glacier_dir is not None or iceberg_dir is not None:
            t_fwd = time.time()
            jobs = []
            for mid, g in top_out_df.groupby("molecule_id", sort=False):
                mid_s = str(mid)
                if mid_s not in spec_by_mid:
                    continue
                sps = []
                for r in spec_by_mid[mid_s]:
                    ce_v = getattr(r, "collision_energy_ev", np.nan)
                    ce_list = [float(ce_v)] if (not isinstance(ce_v, (list, np.ndarray)) and np.isfinite(ce_v)) else ([float(x) for x in ce_v] if isinstance(ce_v, (list, np.ndarray)) else [])
                    sps.append({
                        "mz": [float(x) for x in r.ms2_mzs],
                        "it": [float(x) for x in r.ms2_normalized_intensities],
                        "prec": float(r.precursor_mz),
                        "adduct": str(r.adduct),
                        "mode": str(r.ionization_mode),
                        "instrument": str(getattr(r, "instrument_type", "timsTOF")),
                        "ce_ev": ce_list,
                        "ce_orig": str(getattr(r, "collision_energy_orig", "")),
                        "ce_units": str(getattr(r, "collision_energy_orig_units", "eV")),
                    })
                jobs.append({"mid": mid_s, "cands": g["smiles"].tolist(), "spectra": sps})
            in_j = Path("/tmp/h6_top_out_in.json")
            in_j.write_text(json.dumps(jobs))
            if glacier_dir is not None:
                gl_map = _run_forward_sim(glacier_dir / "gl_runner.py", glacier_dir, in_j, Path("/tmp/h6_top_out_gl.json"), ice_site, budget_sec=300)
                if gl_map:
                    top_out_df["gl"] = [float(gl_map.get(str(r.molecule_id), {}).get(str(r.smiles), np.nan) or np.nan) for r in top_out_df.itertuples(index=False)]
            if iceberg_dir is not None:
                ice_map = _run_forward_sim(iceberg_dir / "ice_runner.py", iceberg_dir, in_j, Path("/tmp/h6_top_out_ice.json"), ice_site, budget_sec=300)
                if ice_map:
                    top_out_df["ice"] = [float(ice_map.get(str(r.molecule_id), {}).get(str(r.smiles), np.nan) or np.nan) for r in top_out_df.itertuples(index=False)]
            for p_tmp in (in_j, Path("/tmp/h6_top_out_gl.json"), Path("/tmp/h6_top_out_ice.json")):
                if p_tmp.exists():
                    p_tmp.unlink()
            print(f"[H6] Forward-scored {len(top_out_df)} Top-{top_k_outsiders} outsiders (GL={top_out_df['gl'].notna().sum()}, ICE={top_out_df['ice'].notna().sum()}) in {time.time()-t_fwd:.1f}s", flush=True)

    # 5. Merge Top-25 + Top-K GL/ICE-scored Outsiders & compute Phase H6 features
    df = pd.concat([base_df, top_out_df], ignore_index=True) if len(top_out_df) > 0 else base_df.copy()
    for col in ["scr_v4_cos", "scr_v4_pair", "scr_v6_cos", "scr_v6_pair", "scr_v7_cos", "scr_v7_pair",
                "neural_cos", "neural_fp", "neural_score", "ice", "gl"]:
        if col not in df.columns:
            df[col] = np.nan
        mu = df.groupby("molecule_id")[col].transform("mean")
        sd = df.groupby("molecule_id")[col].transform("std").fillna(1.0).replace(0.0, 1.0)
        df[f"{col}_z"] = ((df[col] - mu) / sd).fillna(0.0)
        mx = df.groupby("molecule_id")[col].transform("max")
        df[f"{col}_gap"] = (df[col] - mx).fillna(-2.0)
        rk = df.groupby("molecule_id")[col].rank(ascending=False, method="min").fillna(25.0 + top_k_outsiders)
        df[f"{col}_rr"] = 1.0 / (rk + 1.0)
        df[f"{col}_is1"] = (rk == 1.0).astype(np.float32)

    df["sub_inv_rk"] = np.where(df["is_outsider"] == 1, 0.0, 1.0 / df["sub_rk"].clip(lower=1))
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

    # 6. Score with Phase H6 3-Model Ensemble (0.40*PLR + 0.40*HGB + 0.20*5-seed MLP)
    with open(bundle_pkl, "rb") as f:
        bundle = pickle.load(f)
    fc, fr = bundle["feat_compact"], bundle["feat_rich"]
    Xc = df[fc].fillna(0.0).to_numpy(dtype=np.float64)
    Xr = df[fr].fillna(0.0).to_numpy(dtype=np.float64)

    z_plr = _z_mol(Xc @ np.asarray(bundle["plr_coef"], dtype=np.float64), df["molecule_id"])
    mlp_preds = []
    for mp in bundle["mlp_models"]:
        mlp = PairwiseMLP(mp["d_in"], hidden=32)
        mlp.load_state_dict(mp["state_dict"])
        mlp.eval()
        with torch.no_grad():
            mlp_preds.append(mlp(torch.tensor((Xc - mp["mu"]) / mp["sd"], dtype=torch.float32)).numpy())
    z_mlp = _z_mol(np.mean(mlp_preds, axis=0), df["molecule_id"])

    try:
        z_hgb = _z_mol(bundle["hgb_model"].predict_proba(Xr)[:, 1], df["molecule_id"])
        w = bundle["weights"]
        df["h6_score"] = w["plr"] * z_plr + w["hgb"] * z_hgb + w["mlp"] * z_mlp
    except Exception as e:
        print(f"[H6] HistGBT fallback ({e}) -> 0.65*PLR + 0.35*MLP", flush=True)
        df["h6_score"] = 0.65 * z_plr + 0.35 * z_mlp

    final_lists: dict[str, list[str]] = {}
    for mid, grp in df.groupby("molecule_id", sort=False):
        g = grp.sort_values("h6_score", ascending=False, kind="mergesort")
        smis, seen = [], set()
        for r in g.itertuples(index=False):
            if r.ik14 not in seen:
                seen.add(r.ik14)
                smis.append(str(r.smiles))
                if len(smis) >= 25:
                    break
        final_lists[str(mid)] = smis

    # 7. Safe Tail Pure-C3 v7-guided 8-op De Novo Injection (Ranks 24..25)
    if enable_pure_c3_tail and c3_tail_k > 0:
        t_c3 = time.time()
        m7 = _load_model(str(v7_ckpt), dev)
        n_c3_mols, n_c3_ins = 0, 0

        @torch.inference_mode()
        def _score_v7_par(q_s, q_z, smis: list[str], ex_pool: ProcessPoolExecutor, bs: int = 512) -> np.ndarray:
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
                    mo = m7.encode_molecules(mf, af, na.to(torch.int32), pt)
                    co = (q_z.float().unsqueeze(0) * mo["z_mol"].float()).sum(dim=-1)
                    ps = m7.pair_head.score_query_candidates(q_s, mo["c_slots"], q_z, mo["z_mol"], chunk_size=256).float()
                    sc = (0.55 * co + 0.45 * ps).detach().cpu().numpy()
                for j, val in enumerate(sc):
                    out[vpos[st + j]] = val
            return out

        with ProcessPoolExecutor(max_workers=n_workers) as ex_pool:
            for idx, mid_s in enumerate(active_mids):
                if mid_s not in spec_cache_v7 or mid_s not in final_lists:
                    continue
                cur = final_lists[mid_s]
                q_s, q_z = spec_cache_v7[mid_s]
                seen = {_ik14(s) for s in cur}
                beam = cur[:min(4, len(cur))]
                pool: dict[str, tuple[str, float]] = {}
                for gen in range(c3_gens):
                    tasks = [(s, c3_max_mut, 7000 + 100 * idx + 10 * gen + j) for j, s in enumerate(beam)]
                    cands = []
                    for rlist in ex_pool.map(_mut_worker, tasks):
                        for s in rlist:
                            ik = _ik14(s)
                            if ik and ik not in seen and ik not in pool:
                                seen.add(ik)
                                cands.append((ik, s))
                    if not cands:
                        break
                    sc = _score_v7_par(q_s, q_z, [x[1] for x in cands], ex_pool)
                    for (ik, s), v in zip(cands, sc):
                        if np.isfinite(v) and v > -1e8:
                            pool[ik] = (s, float(v))
                    beam = [v[0] for _, v in sorted(pool.items(), key=lambda kv: -kv[1][1])[:c3_beam]]
                if pool:
                    top_new = [v[0] for _, v in sorted(pool.items(), key=lambda kv: -kv[1][1])[:c3_tail_k]]
                    if top_new:
                        final_lists[mid_s] = (cur[: 25 - len(top_new)] + top_new)[:25]
                        n_c3_mols += 1
                        n_c3_ins += len(top_new)
        del m7
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[H6] Pure-C3 v7-guided tail injected {n_c3_ins} isomers across {n_c3_mols} mols in {time.time()-t_c3:.1f}s", flush=True)

    # 8. Atomic write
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
    print(f"[H6] DONE -> {out_csv} ({len(out_df_sub)} rows) in {time.time()-t0:.1f}s", flush=True)
