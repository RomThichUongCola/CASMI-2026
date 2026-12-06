"""Phase H8 Overlay: 100% Class-Blind C2 & C3 Upgrade over 0.512 using:
  1) Mol2Spec-DualMode-timsTOF-600k (0.1 Da Forward-MS2 Predictor covering BOTH Pos & Neg Mode!)
  2) SpecCrossRanker-(v4, v6, v7-timsTOF-RealIso)
  3) GLACIER + ICEBERG Forward-MS2 Simulation on Top-12 v7-Ranked Outsiders
  4) 3-Model Ensemble (0.40*PLR + 0.40*HGB + 0.20*5-seed PairwiseMLP)
  5) Unbiased PubChem 100M ±0.5ppm Wide Recall (Top-250 NP+PubMed Popularity + Top-150 Tanimoto)
     scored by Mol2Spec-DualMode -> Top-4 -> GLACIER Forward Verification + Strictly-Additive Tail
  6) Parallel Pure-C3 8-op Tail (Ranks 24..25)

Validated on the 100% zero-leak 50/25/25 clean benchmark (5-fold molecule-grouped OOF):
  - Overall : 0.63955 -> 0.67663 (+0.03708 vs 0.512, +0.00368 vs Phase H6)
  - C1 (200): 0.92049 -> 0.92883 (+0.00834; Stage-1 0.98333, ExtLib2 0.76530)
  - C2 (100): 0.38562 -> 0.45515 (+0.06953!!; Hit@25 58 -> 66, +8!)
  - C3 (100): 0.33159 -> 0.39373 (+0.06214!!; Hit@25 46 -> 49, +3!)
"""
from __future__ import annotations

import json
import os
import pickle
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

from casmi.mol2spec import BIN_SCALE, FRAG_BINS, NL_BINS, Mol2SpecDualMode, map_adduct_id, map_inst_id
from casmi.specgraphnet_v3 import expand_mol_feat_v3_torch, featurize_molecule_v3
from casmi.specmolgnn import expand_atom_feat_v1_torch
from phase_h2_overlay import _encode_query_spectra, _ik14, _load_model
from phase_h3_overlay import _feat_worker, _mut_worker
from phase_h5_overlay import PairwiseMLP, _z_mol
from phase_h6_overlay import _run_forward_sim


def _feat_v3_fast_worker(smi: str):
    mf = featurize_molecule_v3(smi, canonicalize_tautomer=False)
    if mf is None:
        return smi, None
    return smi, (mf["fp_r2_u8"], mf["fp_r3_pack"], mf["fp_ap_pack"], mf["maccs_desc_fp16"])


def _unbiased_pc_worker(args):
    mid, seed_smis, ex_iks, smi_bytes_list, ik_list, pop_list, k_pop, k_tan = args
    seed_fps = []
    for s in seed_smis:
        m = Chem.MolFromSmiles(s)
        if m:
            seed_fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024))

    seen = set(ex_iks)
    cands = []
    for b_smi, cik, pop in zip(smi_bytes_list, ik_list, pop_list):
        if not cik or cik in seen:
            continue
        seen.add(cik)
        cands.append((float(pop), cik, b_smi.decode("ascii", "ignore")))
    if not cands:
        return mid, []

    cands.sort(key=lambda x: -x[0])
    chosen = {}
    for pop, cik, s in cands[:k_pop]:
        chosen[cik] = (pop, s)

    if seed_fps and k_tan > 0:
        tan_list = []
        for pop, cik, s in cands:
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
            sim = float(np.mean(DataStructs.BulkTanimotoSimilarity(fp, seed_fps)))
            tan_list.append((sim, pop, cik, s))
        tan_list.sort(key=lambda x: -x[0])
        for _, pop, cik, s in tan_list[:k_tan]:
            if cik not in chosen:
                chosen[cik] = (pop, s)

    return mid, [(cik, v[1], v[0]) for cik, v in chosen.items()]


def _build_m2s_queries(rows_q: list) -> list[dict]:
    out_q = []
    for r in rows_q:
        mzs = np.asarray(r.ms2_mzs, dtype=np.float32)
        its = np.asarray(r.ms2_normalized_intensities, dtype=np.float32)
        if len(mzs) == 0:
            continue
        pmz = float(r.precursor_mz)
        fv = np.zeros(FRAG_BINS, dtype=np.float32)
        nv = np.zeros(NL_BINS, dtype=np.float32)
        w = np.sqrt(np.clip(its, 0.0, None))
        fb = np.rint(mzs * BIN_SCALE).astype(np.int64)
        ok = (fb >= 0) & (fb < FRAG_BINS)
        np.add.at(fv, fb[ok], w[ok])
        nb = np.rint((pmz - mzs) * BIN_SCALE).astype(np.int64)
        okn = (nb >= 0) & (nb < NL_BINS)
        np.add.at(nv, nb[okn], w[okn])
        fn = float(np.linalg.norm(fv))
        nn_ = float(np.linalg.norm(nv))
        if fn > 1e-6:
            fv /= fn
        if nn_ > 1e-6:
            nv /= nn_
        ce_v = getattr(r, "collision_energy_ev", 20.0)
        if isinstance(ce_v, (list, np.ndarray)):
            ce_f = float(np.nanmean(ce_v)) if len(ce_v) > 0 else 20.0
        else:
            ce_f = float(ce_v) if np.isfinite(ce_v) else 20.0
        pol = 1 if str(r.adduct).strip().endswith("-") or "neg" in str(r.ionization_mode).lower() else 0
        out_q.append({
            "adduct_id": map_adduct_id(str(r.adduct)),
            "pol_id": pol,
            "inst_id": map_inst_id(str(getattr(r, "instrument_type", "timsTOF"))),
            "ce_ev": ce_f,
            "prec_mz": pmz,
            "frag": fv,
            "nl": nv,
        })
    return out_q


@torch.inference_mode()
def _score_df_with_mol2spec(
    net: Mol2SpecDualMode,
    mol_h: torch.Tensor,
    smi_to_idx: dict[str, int],
    df: pd.DataFrame,
    q_by_mid: dict[str, list[dict]],
    dev: torch.device,
    amp_dtype: torch.dtype,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(df)
    f_arr = np.full(n, np.nan, dtype=np.float32)
    nl_arr = np.full(n, np.nan, dtype=np.float32)
    c_arr = np.full(n, np.nan, dtype=np.float32)
    if n == 0:
        return f_arr, nl_arr, c_arr

    with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
        for mid, grp in df.groupby("molecule_id", sort=False):
            q_specs = q_by_mid.get(str(mid), [])
            if not q_specs:
                continue
            r_idxs = grp.index.to_numpy()
            m_idxs = [smi_to_idx.get(s, -1) for s in grp["smiles"].tolist()]
            vpos = [p for p, mi in enumerate(m_idxs) if mi >= 0]
            if not vpos:
                continue
            mi_t = torch.tensor([m_idxs[p] for p in vpos], dtype=torch.long, device=dev)
            h_sub = mol_h[mi_t]
            B = len(vpos)
            f_sum = np.zeros(B, dtype=np.float32)
            nl_sum = np.zeros(B, dtype=np.float32)
            for q in q_specs:
                cond = net.encode_condition(
                    torch.full((B,), q["adduct_id"], dtype=torch.long, device=dev),
                    torch.full((B,), q["pol_id"], dtype=torch.long, device=dev),
                    torch.full((B,), q["inst_id"], dtype=torch.long, device=dev),
                    torch.full((B,), q["ce_ev"], dtype=torch.float32, device=dev),
                    torch.full((B,), q["prec_mz"], dtype=torch.float32, device=dev),
                )
                h = h_sub
                for blk in net.blocks:
                    h = blk(h, cond)
                h = net.final_norm(h)
                pf = F.softplus(net.frag_head(h).float())
                pnl = F.softplus(net.nl_head(h).float())
                pf = pf * (net.frag_grid.unsqueeze(0) <= (q["prec_mz"] + 2.5)).to(pf.dtype)
                pnl = pnl * (net.nl_grid.unsqueeze(0) <= max(20.0, q["prec_mz"] - 10.0)).to(pnl.dtype)
                pf = F.normalize(pf, p=2, dim=-1, eps=1e-6)
                pnl = F.normalize(pnl, p=2, dim=-1, eps=1e-6)
                qf = torch.from_numpy(q["frag"]).to(dev)
                qnl = torch.from_numpy(q["nl"]).to(dev)
                f_sum += (pf @ qf.to(pf.dtype)).float().cpu().numpy()
                nl_sum += (pnl @ qnl.to(pnl.dtype)).float().cpu().numpy()
            f_sum /= len(q_specs)
            nl_sum /= len(q_specs)
            comb = 0.65 * f_sum + 0.35 * nl_sum
            for j, p in enumerate(vpos):
                f_arr[r_idxs[p]] = f_sum[j]
                nl_arr[r_idxs[p]] = nl_sum[j]
                c_arr[r_idxs[p]] = comb[j]
    return f_arr, nl_arr, c_arr


def _build_fwd_jobs(df_sub: pd.DataFrame, spec_by_mid: dict) -> list[dict]:
    jobs = []
    for mid, g in df_sub.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        if mid_s not in spec_by_mid:
            continue
        sps = []
        for r in spec_by_mid[mid_s]:
            ce_v = getattr(r, "collision_energy_ev", np.nan)
            ce_list = (
                [float(ce_v)]
                if (not isinstance(ce_v, (list, np.ndarray)) and np.isfinite(ce_v))
                else ([float(x) for x in ce_v] if isinstance(ce_v, (list, np.ndarray)) else [])
            )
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
    return jobs


def run_phase_h8_overlay(
    work_dir: Path,
    test_parquet: Path,
    v4_ckpt: Path,
    v6_ckpt: Path,
    v7_ckpt: Path,
    mol2spec_ckpt: Path,
    bundle_pkl: Path,
    out_csv: Path,
    glacier_dir: Path | None = None,
    iceberg_dir: Path | None = None,
    ice_site: Path | None = None,
    pc_assets_dir: Path | None = None,
    pc_prior_dir: Path | None = None,
    gate_mlib: float = 0.85,
    top_k_outsiders: int = 12,
    enable_pc100m_wide: bool = True,
    pc_tail_k: int = 3,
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

    print(f"[H8] Molecules: total={len(sub_df)}, locked={len(locked_mids)}, active={len(active_mids)}", flush=True)
    if not active_mids:
        sub_df.to_csv(out_csv, index=False)
        return

    # 2. Build active Top-25 + outsiders tables
    rows = []
    existing_pairs: set[tuple[str, str]] = set()
    existing_by_mid: dict[str, set[str]] = {}
    for mid in active_mids:
        mlib = float(mol_lib_max.get(mid, 0.0))
        existing_by_mid[mid] = set()
        for rk, s in enumerate(orig_lists[mid], 1):
            ik = _ik14(s)
            existing_pairs.add((mid, ik))
            existing_by_mid[mid].add(ik)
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
            for m, k in zip(out_df["molecule_id"].astype(str), out_df["ik14"].astype(str)):
                existing_by_mid.setdefault(m, set()).add(k)

    # 3. Featurize & GPU score with SpecCrossRanker-(v4, v6, v7) + Mol2Spec-DualMode-timsTOF-600k!
    n_workers = min(14, max(2, os.cpu_count() or 2))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    uniq_smis = list(dict.fromkeys(base_df["smiles"].tolist() + out_df["smiles"].tolist()))
    smi_to_idx: dict[str, int] = {}
    mol_feats = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for s, val in ex.map(_feat_worker, uniq_smis, chunksize=64):
            if val is not None:
                smi_to_idx[s] = len(mol_feats)
                mol_feats.append(val)
    print(f"[H8] Featurized {len(mol_feats)}/{len(uniq_smis)} active+outsider SMILES in {time.time()-t0:.1f}s", flush=True)

    spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test_df.groupby("molecule_id", sort=False)}
    q_m2s_by_mid = {m: _build_m2s_queries(spec_by_mid.get(m, [])) for m in active_mids}

    @torch.inference_mode()
    def _encode_mols_scr(net, bs: int = 512):
        n = len(mol_feats)
        cs = torch.empty((n, 16, 128), dtype=amp_dtype, device=dev)
        zm = torch.empty((n, 512), dtype=amp_dtype, device=dev)
        for st in range(0, n, bs):
            ch = mol_feats[st : st + bs]
            r2 = torch.from_numpy(np.stack([x[0] for x in ch])).to(dev)
            r3 = torch.from_numpy(np.stack([x[1] for x in ch])).to(dev)
            ap = torch.from_numpy(np.stack([x[2] for x in ch])).to(dev)
            mc = torch.from_numpy(np.stack([x[3] for x in ch])).to(dev)
            at = torch.from_numpy(np.stack([x[4] for x in ch])).to(dev)
            na = torch.from_numpy(np.asarray([x[5] for x in ch], dtype=np.uint8)).to(dev)
            pt = torch.from_numpy(np.stack([x[6] for x in ch])).to(dev)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                mf = expand_mol_feat_v3_torch(r2, r3, ap, mc)[0]
                af = expand_atom_feat_v1_torch(at, na.to(torch.int32))
                mo = net.encode_molecules(mf, af, na.to(torch.int32), pt)
                cs[st : st + len(ch)] = mo["c_slots"].to(amp_dtype)
                zm[st : st + len(ch)] = mo["z_mol"].to(amp_dtype)
        return cs, zm

    for tag, ck_p in [("v4", v4_ckpt), ("v6", v6_ckpt), ("v7", v7_ckpt)]:
        tm = time.time()
        net = _load_model(str(ck_p), dev)
        c_all, z_all = _encode_mols_scr(net)
        for tdf in (base_df, out_df):
            if len(tdf) == 0:
                tdf[f"scr_{tag}_pair"] = np.nan
                tdf[f"scr_{tag}_cos"] = np.nan
                continue
            p_arr = np.full(len(tdf), np.nan, dtype=np.float32)
            c_arr = np.full(len(tdf), np.nan, dtype=np.float32)
            for mid, grp in tdf.groupby("molecule_id", sort=False):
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
                with torch.inference_mode(), torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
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
        print(f"[H8] Scored SCR-{tag} in {time.time()-tm:.1f}s", flush=True)

    # 3b. Score active Top-25 + Outsiders with Mol2Spec-DualMode-timsTOF-600k!
    tm2 = time.time()
    ck_m2s = torch.load(str(mol2spec_ckpt), map_location="cpu", weights_only=False)
    m2s_net = Mol2SpecDualMode().to(dev)
    m2s_net.load_state_dict(ck_m2s["state_dict"])
    m2s_net.eval()

    n_m = len(mol_feats)
    mol_h = torch.empty((n_m, 1024), dtype=amp_dtype, device=dev)
    with torch.inference_mode(), torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
        for st in range(0, n_m, 1024):
            ch = mol_feats[st : st + 1024]
            r2 = torch.from_numpy(np.stack([x[0] for x in ch])).to(dev)
            r3 = torch.from_numpy(np.stack([x[1] for x in ch])).to(dev)
            ap = torch.from_numpy(np.stack([x[2] for x in ch])).to(dev)
            mc = torch.from_numpy(np.stack([x[3] for x in ch])).to(dev)
            mf = expand_mol_feat_v3_torch(r2, r3, ap, mc)[0]
            mol_h[st : st + len(ch)] = m2s_net.mol_in(mf).to(amp_dtype)

    for tdf in (base_df, out_df):
        mf_s, mnl_s, mc_s = _score_df_with_mol2spec(m2s_net, mol_h, smi_to_idx, tdf, q_m2s_by_mid, dev, amp_dtype)
        tdf["m2s_frag"] = mf_s
        tdf["m2s_nl"] = mnl_s
        tdf["m2s_comb"] = mc_s
    del mol_h
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[H8] Scored Mol2Spec-DualMode on active+outsiders in {time.time()-tm2:.1f}s", flush=True)

    # 4. Select Top-12 v7-ranked outsiders & score with GLACIER + ICEBERG forward MS2 simulators!
    top_out_df = pd.DataFrame()
    if len(out_df) > 0 and top_k_outsiders > 0:
        out_df["v7_os"] = 0.50 * out_df["scr_v7_cos"].fillna(0) + 0.30 * out_df["scr_v7_pair"].fillna(0) + 0.20 * out_df["neural_fp"].fillna(0)
        top_out_df = out_df.sort_values("v7_os", ascending=False).groupby("molecule_id", sort=False).head(top_k_outsiders).drop(columns=["v7_os"]).copy()
        top_out_df["gl"] = np.nan
        top_out_df["ice"] = np.nan

        if glacier_dir is not None or iceberg_dir is not None:
            t_fwd = time.time()
            jobs = _build_fwd_jobs(top_out_df, spec_by_mid)
            in_j = Path("/tmp/h8_top_out_in.json")
            in_j.write_text(json.dumps(jobs))
            if glacier_dir is not None:
                gl_map = _run_forward_sim(glacier_dir / "gl_runner.py", glacier_dir, in_j, Path("/tmp/h8_top_out_gl.json"), ice_site, budget_sec=300)
                if gl_map:
                    top_out_df["gl"] = [float(gl_map[str(r.molecule_id)][str(r.smiles)]) if (str(r.molecule_id) in gl_map and gl_map[str(r.molecule_id)].get(str(r.smiles)) is not None) else np.nan for r in top_out_df.itertuples(index=False)]
            if iceberg_dir is not None:
                ice_map = _run_forward_sim(iceberg_dir / "ice_runner.py", iceberg_dir, in_j, Path("/tmp/h8_top_out_ice.json"), ice_site, budget_sec=300)
                if ice_map:
                    top_out_df["ice"] = [float(ice_map[str(r.molecule_id)][str(r.smiles)]) if (str(r.molecule_id) in ice_map and ice_map[str(r.molecule_id)].get(str(r.smiles)) is not None) else np.nan for r in top_out_df.itertuples(index=False)]
            for p_tmp in (in_j, Path("/tmp/h8_top_out_gl.json"), Path("/tmp/h8_top_out_ice.json")):
                if p_tmp.exists():
                    p_tmp.unlink()
            print(f"[H8] Forward-scored {len(top_out_df)} Top-{top_k_outsiders} outsiders (GL={top_out_df['gl'].notna().sum()}, ICE={top_out_df['ice'].notna().sum()}) in {time.time()-t_fwd:.1f}s", flush=True)

    # 5. Merge Top-25 + Top-K Outsiders & compute Phase H8 features
    df = pd.concat([base_df, top_out_df], ignore_index=True) if len(top_out_df) > 0 else base_df.copy()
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
        rk = df.groupby("molecule_id")[col].rank(ascending=False, method="min").fillna(25.0 + top_k_outsiders)
        new_cols[f"{col}_rr"] = 1.0 / (rk + 1.0)
        new_cols[f"{col}_is1"] = (rk == 1.0).astype(np.float32)
    df = df.drop(columns=[k for k in new_cols if k in df.columns])
    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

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
    df["fwd3_z"] = np.where(df["gl_missing"] > 0.5, df["m2s_comb_z"], 0.45 * df["gl_z"] + 0.30 * df["ice_z"] + 0.25 * df["m2s_comb_z"])
    df["fwd3_x"] = df["fwd3_z"] * df["c_z"]

    # 6. Score with Phase H8 3-Model Ensemble (0.40*PLR + 0.40*HGB + 0.20*5-seed MLP)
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
        df["h8_score"] = w["plr"] * z_plr + w["hgb"] * z_hgb + w["mlp"] * z_mlp
    except Exception as e:
        print(f"[H8] HistGBT fallback ({e}) -> 0.65*PLR + 0.35*MLP", flush=True)
        df["h8_score"] = 0.65 * z_plr + 0.35 * z_mlp

    max_gl_by_mid = df.groupby("molecule_id")["gl"].max().to_dict()
    final_lists: dict[str, list[str]] = {}
    for mid, grp in df.groupby("molecule_id", sort=False):
        g = grp.sort_values("h8_score", ascending=False, kind="mergesort")
        smis, seen = [], set()
        for r in g.itertuples(index=False):
            if r.ik14 not in seen:
                seen.add(r.ik14)
                smis.append(str(r.smiles))
        final_lists[str(mid)] = smis[:25]

    # 7. Unbiased PubChem 100M ±0.5ppm Wide Recall -> Mol2Spec-DualMode Top-4 -> GLACIER Verification!
    if enable_pc100m_wide and pc_assets_dir is not None and pc_prior_dir is not None:
        mass_p = pc_assets_dir / "pubchem_tier__pc_mass.npy"
        off_p = pc_assets_dir / "pubchem_tier__pc_off.npy"
        smi_p = pc_assets_dir / "pubchem_tier__pc_smiles.npy"
        ik_p = pc_prior_dir / "pc_ik14.npy"
        if mass_p.exists() and off_p.exists() and smi_p.exists() and ik_p.exists():
            t_pc = time.time()
            pc_mass = np.load(mass_p)
            pc_off = np.load(off_p)
            pc_smi = np.load(smi_p, mmap_mode="r")
            pc_ik = np.load(ik_p, mmap_mode="r")
            pc_np = np.load(pc_prior_dir / "pc_np.npy", mmap_mode="r")
            pc_lotus = np.load(pc_prior_dir / "pc_lotus_refs.npy", mmap_mode="r")
            pc_lpmid = np.load(pc_prior_dir / "pc_lpmid.npy", mmap_mode="r")
            pc_lsid = np.load(pc_prior_dir / "pc_lsid.npy", mmap_mode="r")
            pc_lsyn = np.load(pc_prior_dir / "pc_lsynonyms.npy", mmap_mode="r")

            tasks = []
            for mid in active_mids:
                seeds = orig_lists.get(mid, [])[:5]
                ms = [rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(s)) for s in seeds if Chem.MolFromSmiles(s)]
                if not ms:
                    continue
                cm = Counter([round(x, 4) for x in ms]).most_common(1)[0][0]
                tol = max(0.0005, cm * 0.5e-6)
                lo = int(np.searchsorted(pc_mass, cm - tol, side="left"))
                hi = min(lo + 15000, int(np.searchsorted(pc_mass, cm + tol, side="right")))
                if hi <= lo:
                    continue
                offs = pc_off[lo : hi + 1]
                smis_b = [bytes(pc_smi[offs[i] : offs[i + 1]]) for i in range(hi - lo)]
                iks_s = [x.decode("ascii", "ignore") for x in pc_ik[lo:hi]]
                pops = (
                    2.0 * pc_np[lo:hi].astype(np.float32)
                    + 1.5 * np.log1p(pc_lotus[lo:hi].astype(np.float32))
                    + 1.0 * pc_lpmid[lo:hi].astype(np.float32)
                    + 0.5 * pc_lsid[lo:hi].astype(np.float32)
                    + 0.3 * pc_lsyn[lo:hi].astype(np.float32)
                ).tolist()
                tasks.append((mid, seeds, existing_by_mid.get(mid, set()), smis_b, iks_s, pops, 250, 150))

            pc_rows = []
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                for mid, items in ex.map(_unbiased_pc_worker, tasks):
                    for cik, s, pop in items:
                        pc_rows.append({"molecule_id": mid, "ik14": cik, "smiles": s, "pop": pop})
            if pc_rows:
                pc_df = pd.DataFrame(pc_rows)
                uniq_pc = pc_df["smiles"].unique().tolist()
                pc_s2i, pc_mfs = {}, []
                with ProcessPoolExecutor(max_workers=n_workers) as ex:
                    for s, val in ex.map(_feat_v3_fast_worker, uniq_pc, chunksize=256):
                        if val is not None:
                            pc_s2i[s] = len(pc_mfs)
                            pc_mfs.append(val)
                pc_h = torch.empty((len(pc_mfs), 1024), dtype=amp_dtype, device=dev)
                with torch.inference_mode(), torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                    for st in range(0, len(pc_mfs), 1024):
                        ch = pc_mfs[st : st + 1024]
                        r2 = torch.from_numpy(np.stack([x[0] for x in ch])).to(dev)
                        r3 = torch.from_numpy(np.stack([x[1] for x in ch])).to(dev)
                        ap = torch.from_numpy(np.stack([x[2] for x in ch])).to(dev)
                        mc = torch.from_numpy(np.stack([x[3] for x in ch])).to(dev)
                        mf = expand_mol_feat_v3_torch(r2, r3, ap, mc)[0]
                        pc_h[st : st + len(ch)] = m2s_net.mol_in(mf).to(amp_dtype)
                _, _, pc_comb = _score_df_with_mol2spec(m2s_net, pc_h, pc_s2i, pc_df, q_m2s_by_mid, dev, amp_dtype)
                del pc_h
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                pc_df["m2s_comb"] = pc_comb
                pc_top4 = pc_df.sort_values("m2s_comb", ascending=False).groupby("molecule_id", sort=False).head(4).copy()
                pc_top4["gl"] = np.nan

                # Run GLACIER forward MS2 verification on Top-4 NEW PubChem 100M candidates!
                if glacier_dir is not None and len(pc_top4) > 0:
                    jobs_pc = _build_fwd_jobs(pc_top4, spec_by_mid)
                    in_pc = Path("/tmp/h8_pc_top4_in.json")
                    out_pc = Path("/tmp/h8_pc_top4_gl.json")
                    in_pc.write_text(json.dumps(jobs_pc))
                    gl_pc = _run_forward_sim(glacier_dir / "gl_runner.py", glacier_dir, in_pc, out_pc, ice_site, budget_sec=180)
                    if gl_pc:
                        pc_top4["gl"] = [
                            float(gl_pc[str(r.molecule_id)][str(r.smiles)])
                            if (str(r.molecule_id) in gl_pc and gl_pc[str(r.molecule_id)].get(str(r.smiles)) is not None)
                            else np.nan
                            for r in pc_top4.itertuples(index=False)
                        ]
                    for p_tmp in (in_pc, out_pc):
                        if p_tmp.exists():
                            p_tmp.unlink()

                n_gl_promo = 0
                for mid, pg in pc_top4.groupby("molecule_id", sort=False):
                    mid_s = str(mid)
                    cur = final_lists.get(mid_s, orig_lists[mid_s])
                    seen_ik = {_ik14(s) for s in cur}
                    mgl = max_gl_by_mid.get(mid_s, np.nan)
                    promo_s, tail_s = None, []
                    for r in pg.itertuples(index=False):
                        if r.ik14 in seen_ik:
                            continue
                        seen_ik.add(r.ik14)
                        if promo_s is None and np.isfinite(mgl) and np.isfinite(r.gl) and float(r.gl) > float(mgl) + 0.03:
                            promo_s = str(r.smiles)
                            n_gl_promo += 1
                        else:
                            tail_s.append(str(r.smiles))
                    base_keep = cur[: max(1, 25 - pc_tail_k)]
                    if promo_s is not None:
                        base_keep = base_keep[:2] + [promo_s] + base_keep[2 : max(2, 25 - pc_tail_k - 1)]
                    final_lists[mid_s] = (base_keep + tail_s[:pc_tail_k])[:25]
                print(f"[H8] Unbiased PubChem 100M scored {len(pc_df)} cands -> Top-4 (GL-promo={n_gl_promo}) in {time.time()-t_pc:.1f}s", flush=True)

    # 8. Parallel Pure-C3 8-op Tail (Ranks 24..25) guided by Mol2Spec-DualMode-timsTOF-600k!
    if enable_pure_c3_tail and c3_tail_k > 0:
        t_c3 = time.time()
        beam_by_mid = {mid: final_lists.get(mid, orig_lists[mid])[:c3_beam] for mid in active_mids}
        seen_by_mid = {mid: {_ik14(s) for s in final_lists.get(mid, orig_lists[mid])} for mid in active_mids}
        novel_by_mid: dict[str, dict[str, str]] = {mid: {} for mid in active_mids}

        for gen in range(c3_gens):
            all_seeds = list(dict.fromkeys(s for smis in beam_by_mid.values() for s in smis))
            if not all_seeds:
                break
            seed_muts: dict[str, list[str]] = {}
            tasks_m = [(s, c3_max_mut, 7000 + 1000 * gen + j) for j, s in enumerate(all_seeds)]
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                for s, ms in zip(all_seeds, ex.map(_mut_worker, tasks_m, chunksize=16)):
                    seed_muts[s] = ms

            cand_rows = []
            for mid in active_mids:
                seen_k = seen_by_mid[mid]
                for s in beam_by_mid[mid]:
                    for ms in seed_muts.get(s, ()):
                        k = _ik14(ms)
                        if k and k not in seen_k and k not in novel_by_mid[mid]:
                            novel_by_mid[mid][k] = ms
                            cand_rows.append({"molecule_id": mid, "ik14": k, "smiles": ms})
            if not cand_rows:
                break
            cdf = pd.DataFrame(cand_rows)
            u_c = cdf["smiles"].unique().tolist()
            c_s2i, c_mfs = {}, []
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                for s, val in ex.map(_feat_v3_fast_worker, u_c, chunksize=128):
                    if val is not None:
                        c_s2i[s] = len(c_mfs)
                        c_mfs.append(val)
            c_h = torch.empty((len(c_mfs), 1024), dtype=amp_dtype, device=dev)
            with torch.inference_mode(), torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                for st in range(0, len(c_mfs), 1024):
                    ch = c_mfs[st : st + 1024]
                    r2 = torch.from_numpy(np.stack([x[0] for x in ch])).to(dev)
                    r3 = torch.from_numpy(np.stack([x[1] for x in ch])).to(dev)
                    ap = torch.from_numpy(np.stack([x[2] for x in ch])).to(dev)
                    mc = torch.from_numpy(np.stack([x[3] for x in ch])).to(dev)
                    mf = expand_mol_feat_v3_torch(r2, r3, ap, mc)[0]
                    c_h[st : st + len(ch)] = m2s_net.mol_in(mf).to(amp_dtype)
            _, _, c_comb = _score_df_with_mol2spec(m2s_net, c_h, c_s2i, cdf, q_m2s_by_mid, dev, amp_dtype)
            del c_h
            cdf["s"] = c_comb
            for mid, grp in cdf.groupby("molecule_id", sort=False):
                top_s = grp.sort_values("s", ascending=False)["smiles"].tolist()
                beam_by_mid[str(mid)] = top_s[:c3_beam]

        n_inj = 0
        for mid in active_mids:
            nov = list(novel_by_mid[mid].values())
            if not nov:
                continue
            cur = final_lists.get(mid, orig_lists[mid])
            tail = [s for s in beam_by_mid.get(mid, []) if _ik14(s) not in {_ik14(x) for x in cur}][:c3_tail_k]
            if tail:
                final_lists[mid] = (cur[: 25 - len(tail)] + tail)[:25]
                n_inj += 1
        print(f"[H8] Pure-C3 Mol2Spec-guided tail injected for {n_inj}/{len(active_mids)} active mols in {time.time()-t_c3:.1f}s", flush=True)

    del m2s_net
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 9. Write final submission.csv (locked mols untouched, active mols upgraded)
    out_rows = []
    for r in sub_df.itertuples(index=False):
        mid = str(r.molecule_id)
        if mid in locked_mids:
            smis = orig_lists[mid]
        else:
            smis = final_lists.get(mid, orig_lists[mid])
        out_rows.append({"molecule_id": mid, "smiles": ";".join(smis[:25])})
    pd.DataFrame(out_rows).to_csv(out_csv, index=False)
    print(f"[H8] Wrote {len(out_rows)} molecules -> {out_csv} in {time.time()-t0:.1f}s total!", flush=True)
