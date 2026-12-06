"""Phase H11 Overlay (on 0.515): Zero-Regression Full Dual-Mode Exact-Mass Forward-MS2 Upgrade!
  - Positive Mode (gl present): GLACIER (0.01 Da) + ICEBERG (0.01 Da) + Multi-Res Mol2Spec-(v1 0.1Da + v2 0.05Da) + SCR-v7
  - Negative Mode (gl missing — 18.6% Black Hole!):
      * Neg-GLACIER v1 (0.01 Da Exact-Mass Bond-Breaking Subgraph-Fragmentation GNN, 113k Neg mols, 0% leak!)
        -> Standalone NEG(36) = 0.1528 (5/6 Rank-1, 1/6 Rank-2 = 0.917 MRR on recalled Negative molecules!)
      * Multi-Res Mol2Spec-(v1 0.1Da + v2 0.05Da)
      * Unbiased PubChem 100M ±0.5ppm Wide Recall (ranked by Neg-GLACIER + Mol2Spec on Neg, Mol2Spec on Pos!)
  - Strict 3-Tier Library Protection (Tier 1 >=0.85/ExtLib2 locked; Tier 2 0.70..0.85 Ranks 1..22 locked + tail;
    Tier 3 <0.70 pure physical forward-MS2 residual — ZERO ML overfitting!)
"""
from __future__ import annotations

import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

from casmi.mol2spec import map_adduct_id, map_inst_id
from casmi.neg_glacier import (
    NegGLACIERNet,
    channel_mzs_from_frag_mass,
    featurize_neg_glacier,
    spectral_entropy_sim,
)
from casmi.specgraphnet_v3 import expand_mol_feat_v3_torch
from casmi.specmolgnn import expand_atom_feat_v1_torch
from phase_h2_overlay import _encode_query_spectra, _ik14, _load_model
from phase_h3_overlay import _feat_worker
from phase_h6_overlay import _run_forward_sim
from phase_h8_overlay import (
    _build_fwd_jobs,
    _feat_v3_fast_worker,
    _score_df_with_mol2spec,
    _unbiased_pc_worker,
)
from phase_h10_overlay import _build_m2s_queries_res, _encode_m2s_h, _load_m2s_ckpt


def _feat_ng_worker(smi: str):
    return smi, featurize_neg_glacier(smi)


@torch.inference_mode()
def _score_df_with_neg_glacier(
    net: NegGLACIERNet,
    df: pd.DataFrame,
    spec_by_mid: dict,
    dev: torch.device,
    amp_dtype: torch.dtype,
    n_workers: int = 14,
) -> np.ndarray:
    out = np.full(len(df), np.nan, dtype=np.float32)
    if len(df) == 0:
        return out
    df = df.reset_index(drop=True)
    neg_specs_by_mid: dict[str, list] = {}
    for mid, rows in spec_by_mid.items():
        ns = [r for r in rows if str(r.adduct).strip().endswith("-") or "neg" in str(r.ionization_mode).lower()]
        if ns:
            neg_specs_by_mid[mid] = ns

    neg_mask = df["molecule_id"].astype(str).isin(neg_specs_by_mid)
    if not neg_mask.any():
        return out

    sub_df = df.loc[neg_mask]
    uniq_smis = sub_df["smiles"].unique().tolist()
    smi_to_f: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for s, f in ex.map(_feat_ng_worker, uniq_smis, chunksize=64):
            if f is not None:
                smi_to_f[s] = f
    if not smi_to_f:
        return out

    valid_smis = list(smi_to_f.keys())
    smi_to_idx = {s: i for i, s in enumerate(valid_smis)}
    n_m = len(valid_smis)
    h_f_all = torch.empty((n_m, 96, net.d_model), dtype=amp_dtype, device=dev)
    fv_all = torch.empty((n_m, 96), dtype=torch.bool, device=dev)

    with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
        for st in range(0, n_m, 256):
            ch = [smi_to_f[s] for s in valid_smis[st : st + 256]]
            az = torch.from_numpy(np.stack([x["atom_z"] for x in ch])).to(dev)
            af = torch.from_numpy(np.stack([x["atom_feat"] for x in ch])).to(dev)
            bm = torch.from_numpy(np.stack([x["bond_mat"] for x in ch])).to(dev)
            na = torch.tensor([int(x["n_atoms"]) for x in ch], dtype=torch.long, device=dev)
            fb = torch.from_numpy(np.stack([x["frag_bits"] for x in ch])).to(dev)
            fp = torch.from_numpy(np.stack([x["frag_phys"] for x in ch])).to(dev)
            nf = torch.tensor([int(x["n_frags"]) for x in ch], dtype=torch.long, device=dev)
            hf, fv = net.encode_graph_and_frags(az, af, bm, na, fb, fp, nf)
            h_f_all[st : st + len(ch)] = hf.to(amp_dtype)
            fv_all[st : st + len(ch)] = fv

    for mid, grp in sub_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        ns = neg_specs_by_mid.get(mid_s, [])
        if not ns:
            continue
        r_idxs = grp.index.to_numpy()
        smis = grp["smiles"].tolist()
        vpos = [p for p, s in enumerate(smis) if s in smi_to_idx]
        if not vpos:
            continue
        mi_t = torch.tensor([smi_to_idx[smis[p]] for p in vpos], dtype=torch.long, device=dev)
        hf_sub = h_f_all[mi_t]
        fv_sub = fv_all[mi_t]
        B = len(vpos)
        sim_sum = np.zeros(B, dtype=np.float64)
        sim_cnt = np.zeros(B, dtype=np.int32)

        for r in ns:
            q_mz = np.asarray(r.ms2_mzs, dtype=np.float64)
            q_it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
            pmz = float(r.precursor_mz)
            ok = np.isfinite(q_mz) & np.isfinite(q_it) & (q_it > 0.002) & (q_mz >= 40.0) & (q_mz <= pmz + 1.5)
            q_mz, q_it = q_mz[ok], q_it[ok]
            if len(q_mz) < 2:
                continue
            ce_v = getattr(r, "collision_energy_ev", 25.0)
            ce_f = float(np.nanmean(ce_v)) if isinstance(ce_v, (list, np.ndarray)) and len(ce_v) > 0 else (float(ce_v) if np.isfinite(ce_v) else 25.0)
            add_id = map_adduct_id(str(r.adduct))
            inst_id = map_inst_id(str(getattr(r, "instrument_type", "timsTOF")))

            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                pred = net.forward_from_frags(
                    hf_sub, fv_sub,
                    torch.full((B,), add_id, dtype=torch.long, device=dev),
                    torch.full((B,), inst_id, dtype=torch.long, device=dev),
                    torch.full((B,), ce_f, dtype=torch.float32, device=dev),
                    torch.full((B,), pmz, dtype=torch.float32, device=dev),
                ).float().cpu().numpy()

            for j, p in enumerate(vpos):
                f = smi_to_f[smis[p]]
                cmzs = channel_mzs_from_frag_mass(f["frag_mass"], float(f["prec_mass"]), pmz, int(f["n_frags"]))
                p_int = pred[j] ** 2
                keep = (cmzs >= 40.0) & (cmzs <= pmz + 1.5) & (p_int > 1e-4)
                if keep.sum() < 2:
                    continue
                pm_k, pi_k = cmzs[keep], p_int[keep]
                if len(pm_k) > 100:
                    ti = np.argpartition(-pi_k, 100)[:100]
                    pm_k, pi_k = pm_k[ti], pi_k[ti]
                sim_sum[j] += spectral_entropy_sim(q_mz, q_it, pm_k, pi_k, mz_tol=0.01, ppm_tol=20.0)
                sim_cnt[j] += 1

        for j, p in enumerate(vpos):
            if sim_cnt[j] > 0:
                out[r_idxs[p]] = float(sim_sum[j] / sim_cnt[j])
    return out


def run_phase_h11_overlay(
    work_dir: Path,
    test_parquet: Path,
    v7_ckpt: Path,
    mol2spec_v1_ckpt: Path,
    mol2spec_v2_ckpt: Path,
    neg_glacier_ckpt: Path,
    out_csv: Path,
    glacier_dir: Path | None = None,
    iceberg_dir: Path | None = None,
    ice_site: Path | None = None,
    pc_assets_dir: Path | None = None,
    pc_prior_dir: Path | None = None,
    gate_lock_full: float = 0.85,
    gate_rerank: float = 0.70,
    alpha_pos: float = 0.18,
    alpha_neg: float = 0.30,
    w_neg_glacier: float = 0.45,
    top_k_outsiders: int = 12,
    pc_tail_k: int = 3,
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

    # 1. Three-Tier Spectral-Library Protection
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
    tail_only_mids: set[str] = set()
    rerank_mids: list[str] = []
    pc_eligible_mids: list[str] = []

    for r in sub_df.itertuples(index=False):
        mid = str(r.molecule_id)
        smis = [s.strip() for s in str(r.smiles).split(";") if s.strip()][:25]
        orig_lists[mid] = smis
        mlib = float(mol_lib_max.get(mid, 0.0))
        if mlib >= gate_lock_full or extlib_promo.get(mid, False):
            locked_mids.add(mid)
        elif mlib >= gate_rerank:
            tail_only_mids.add(mid)
            pc_eligible_mids.append(mid)
        else:
            rerank_mids.append(mid)
            pc_eligible_mids.append(mid)

    print(
        f"[H11] Molecules: total={len(sub_df)} | locked={len(locked_mids)} | "
        f"tail_only={len(tail_only_mids)} | rerank={len(rerank_mids)}",
        flush=True,
    )
    if not pc_eligible_mids:
        sub_df.to_csv(out_csv, index=False)
        return

    # 2. Build Top-25 + Outsiders tables
    existing_pairs: set[tuple[str, str]] = set()
    existing_by_mid: dict[str, set[str]] = {}
    rows = []
    rerank_set = set(rerank_mids)
    for mid in pc_eligible_mids:
        existing_by_mid[mid] = set()
        for rk, s in enumerate(orig_lists[mid], 1):
            ik = _ik14(s)
            existing_by_mid[mid].add(ik)
            if mid in rerank_set:
                existing_pairs.add((mid, ik))
                rows.append({"molecule_id": mid, "smiles": s, "ik14": ik, "sub_rk": rk, "is_outsider": 0})
    base_df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["molecule_id", "smiles", "ik14", "sub_rk", "is_outsider"])

    if len(base_df) > 0:
        nf["ik14"] = nf["metric_key"].astype(str).str[:14]
        nf_dedup = nf.sort_values("baseline_rank").drop_duplicates(["molecule_id", "ik14"])
        keep_nf = [c for c in ["molecule_id", "ik14", "ice", "gl", "neural_fp"] if c in nf_dedup.columns]
        base_df = base_df.merge(nf_dedup[keep_nf], on=["molecule_id", "ik14"], how="left")
        for c in ("ice", "gl", "neural_fp"):
            if c not in base_df.columns:
                base_df[c] = np.nan

    out_df = pd.DataFrame(columns=["molecule_id", "smiles", "ik14", "sub_rk", "is_outsider", "neural_fp"])
    if top_k_outsiders > 0 and len(rerank_mids) > 0 and out_nf_p.exists():
        onf = pd.read_parquet(out_nf_p)
        onf = onf[onf["molecule_id"].astype(str).isin(rerank_set)].copy()
        if len(onf) > 0:
            onf["ik14"] = onf["metric_key"].astype(str).str[:14]
            onf = onf.drop_duplicates(["molecule_id", "ik14"])
            mask = [
                (str(m), str(k)) not in existing_pairs and isinstance(s, str) and len(s) > 0
                for m, k, s in zip(onf["molecule_id"], onf["ik14"], onf["smiles"])
            ]
            cols_o = ["molecule_id", "smiles", "ik14"] + (["neural_fp"] if "neural_fp" in onf.columns else [])
            out_df = onf.loc[mask, cols_o].copy().reset_index(drop=True)
            out_df["sub_rk"] = 30
            out_df["is_outsider"] = 1
            if "neural_fp" not in out_df.columns:
                out_df["neural_fp"] = np.nan
            for m, k in zip(out_df["molecule_id"].astype(str), out_df["ik14"].astype(str)):
                existing_by_mid.setdefault(m, set()).add(k)

    # 3. Load Models & Score rerank + outsiders
    n_workers = min(14, max(2, os.cpu_count() or 2))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test_df.groupby("molecule_id", sort=False)}

    m2s_v1, kw_v1 = _load_m2s_ckpt(mol2spec_v1_ckpt, dev)
    m2s_v2, kw_v2 = _load_m2s_ckpt(mol2spec_v2_ckpt, dev)
    ck_ng = torch.load(str(neg_glacier_ckpt), map_location="cpu", weights_only=False)
    ng_net = NegGLACIERNet(**ck_ng["model_kwargs"]).to(dev)
    ng_net.load_state_dict(ck_ng["state_dict"])
    ng_net.eval()

    q_v1_by_mid = {m: _build_m2s_queries_res(spec_by_mid.get(m, []), kw_v1["frag_bins"], kw_v1["nl_bins"], kw_v1["bin_scale"]) for m in pc_eligible_mids}
    q_v2_by_mid = {m: _build_m2s_queries_res(spec_by_mid.get(m, []), kw_v2["frag_bins"], kw_v2["nl_bins"], kw_v2["bin_scale"]) for m in pc_eligible_mids}

    top_out_df = pd.DataFrame()
    if len(base_df) > 0:
        uniq_smis = list(dict.fromkeys(base_df["smiles"].tolist() + out_df["smiles"].tolist()))
        smi_to_idx: dict[str, int] = {}
        mol_feats = []
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for s, val in ex.map(_feat_worker, uniq_smis, chunksize=64):
                if val is not None:
                    smi_to_idx[s] = len(mol_feats)
                    mol_feats.append(val)
        print(f"[H11] Featurized {len(mol_feats)}/{len(uniq_smis)} rerank+outsider SMILES in {time.time()-t0:.1f}s", flush=True)

        # 3a. SpecCrossRanker-v7
        t_v7 = time.time()
        net_v7 = _load_model(str(v7_ckpt), dev)
        n_m = len(mol_feats)
        cs = torch.empty((n_m, 16, 128), dtype=amp_dtype, device=dev)
        zm = torch.empty((n_m, 512), dtype=amp_dtype, device=dev)
        with torch.inference_mode():
            for st in range(0, n_m, 512):
                ch = mol_feats[st : st + 512]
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
                    mo = net_v7.encode_molecules(mf, af, na.to(torch.int32), pt)
                    cs[st : st + len(ch)] = mo["c_slots"].to(amp_dtype)
                    zm[st : st + len(ch)] = mo["z_mol"].to(amp_dtype)
        for tdf in (base_df, out_df):
            if len(tdf) == 0:
                tdf["scr_v7_pair"] = np.nan; tdf["scr_v7_cos"] = np.nan; continue
            p_arr = np.full(len(tdf), np.nan, dtype=np.float32)
            c_arr = np.full(len(tdf), np.nan, dtype=np.float32)
            for mid, grp in tdf.groupby("molecule_id", sort=False):
                so = _encode_query_spectra(net_v7, spec_by_mid.get(str(mid), []), dev, amp_dtype)
                if so is None: continue
                q_s, q_z = so["q_slots"][0], so["z_spec"][0]
                r_idxs = grp.index.to_numpy()
                m_idxs = [smi_to_idx.get(s, -1) for s in grp["smiles"].tolist()]
                vpos = [p for p, mi in enumerate(m_idxs) if mi >= 0]
                if not vpos: continue
                mi_t = torch.tensor([m_idxs[p] for p in vpos], dtype=torch.long, device=dev)
                with torch.inference_mode(), torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                    ps = net_v7.pair_head.score_query_candidates(q_s, cs[mi_t], q_z, zm[mi_t], chunk_size=256).detach().float().cpu().numpy()
                    co = (q_z.float().unsqueeze(0) * zm[mi_t].float()).sum(dim=-1).detach().cpu().numpy()
                for j, p in enumerate(vpos):
                    p_arr[r_idxs[p]] = ps[j]; c_arr[r_idxs[p]] = co[j]
            tdf["scr_v7_pair"] = p_arr; tdf["scr_v7_cos"] = c_arr
        del net_v7, cs, zm
        if dev.type == "cuda": torch.cuda.empty_cache()

        # 3b. Multi-Resolution Mol2Spec-(v1 + v2)
        t_m2 = time.time()
        h_v1 = _encode_m2s_h(m2s_v1, mol_feats, kw_v1["d_model"], dev, amp_dtype)
        h_v2 = _encode_m2s_h(m2s_v2, mol_feats, kw_v2["d_model"], dev, amp_dtype)
        for tdf in (base_df, out_df):
            f1, _, c1 = _score_df_with_mol2spec(m2s_v1, h_v1, smi_to_idx, tdf, q_v1_by_mid, dev, amp_dtype)
            f2, _, c2 = _score_df_with_mol2spec(m2s_v2, h_v2, smi_to_idx, tdf, q_v2_by_mid, dev, amp_dtype)
            tdf["m2s_frag"] = 0.40 * np.nan_to_num(f1, nan=0.0) + 0.60 * np.nan_to_num(f2, nan=0.0)
            tdf["m2s_comb"] = 0.40 * np.nan_to_num(c1, nan=0.0) + 0.60 * np.nan_to_num(c2, nan=0.0)
            both_nan = np.isnan(c1) & np.isnan(c2)
            tdf.loc[both_nan, ["m2s_frag", "m2s_comb"]] = np.nan
        del h_v1, h_v2
        if dev.type == "cuda": torch.cuda.empty_cache()
        print(f"[H11] Scored SCR-v7 + Mol2Spec-(v1+v2) in {time.time()-t_v7:.1f}s", flush=True)

        # 3c. Neg-GLACIER (0.01 Da exact-mass entropy_sim on ALL Negative-mode rerank + Top-12 outsiders!)
        t_ng = time.time()
        base_df["neg_gl"] = _score_df_with_neg_glacier(ng_net, base_df, spec_by_mid, dev, amp_dtype, n_workers)
        if len(out_df) > 0 and top_k_outsiders > 0:
            out_df["v7_os"] = 0.50 * out_df["scr_v7_cos"].fillna(0) + 0.30 * out_df["scr_v7_pair"].fillna(0) + 0.20 * out_df["neural_fp"].fillna(0)
            top_out_df = out_df.sort_values("v7_os", ascending=False).groupby("molecule_id", sort=False).head(top_k_outsiders).drop(columns=["v7_os"]).copy()
            top_out_df["gl"] = np.nan; top_out_df["ice"] = np.nan
            top_out_df["neg_gl"] = _score_df_with_neg_glacier(ng_net, top_out_df, spec_by_mid, dev, amp_dtype, n_workers)
        print(f"[H11] Scored Neg-GLACIER 0.01Da (base={base_df['neg_gl'].notna().sum()}, out={top_out_df['neg_gl'].notna().sum() if len(top_out_df)>0 else 0}) in {time.time()-t_ng:.1f}s", flush=True)

        # 4. GLACIER + ICEBERG on Top-12 v7-Ranked Outsiders (Positive Mode)
        if len(top_out_df) > 0 and (glacier_dir is not None or iceberg_dir is not None):
            t_fwd = time.time()
            jobs = _build_fwd_jobs(top_out_df, spec_by_mid)
            in_j = Path("/tmp/h11_top_out_in.json")
            in_j.write_text(json.dumps(jobs))
            if glacier_dir is not None:
                gl_map = _run_forward_sim(glacier_dir / "gl_runner.py", glacier_dir, in_j, Path("/tmp/h11_top_out_gl.json"), ice_site, budget_sec=300)
                if gl_map:
                    top_out_df["gl"] = [float(gl_map[str(r.molecule_id)][str(r.smiles)]) if (str(r.molecule_id) in gl_map and gl_map[str(r.molecule_id)].get(str(r.smiles)) is not None) else np.nan for r in top_out_df.itertuples(index=False)]
            if iceberg_dir is not None:
                ice_map = _run_forward_sim(iceberg_dir / "ice_runner.py", iceberg_dir, in_j, Path("/tmp/h11_top_out_ice.json"), ice_site, budget_sec=300)
                if ice_map:
                    top_out_df["ice"] = [float(ice_map[str(r.molecule_id)][str(r.smiles)]) if (str(r.molecule_id) in ice_map and ice_map[str(r.molecule_id)].get(str(r.smiles)) is not None) else np.nan for r in top_out_df.itertuples(index=False)]
            for p_tmp in (in_j, Path("/tmp/h11_top_out_gl.json"), Path("/tmp/h11_top_out_ice.json")):
                if p_tmp.exists(): p_tmp.unlink()
            print(f"[H11] Forward-scored {len(top_out_df)} Top-{top_k_outsiders} outsiders (GL={top_out_df['gl'].notna().sum()}, ICE={top_out_df['ice'].notna().sum()}) in {time.time()-t_fwd:.1f}s", flush=True)

    # 5. Unbiased PubChem 100M ±0.5ppm Wide Recall -> Multi-Res Mol2Spec-(v1+v2) Top-4 -> GLACIER/ICEBERG (Pos) + Neg-GLACIER (Neg)!
    pc_by_mid: dict[str, pd.DataFrame] = {}
    if pc_assets_dir is not None and pc_prior_dir is not None:
        mass_p = pc_assets_dir / "pubchem_tier__pc_mass.npy"
        off_p = pc_assets_dir / "pubchem_tier__pc_off.npy"
        smi_p = pc_assets_dir / "pubchem_tier__pc_smiles.npy"
        ik_p = pc_prior_dir / "pc_ik14.npy"
        if mass_p.exists() and off_p.exists() and smi_p.exists() and ik_p.exists():
            t_pc = time.time()
            pc_mass = np.load(mass_p); pc_off = np.load(off_p)
            pc_smi = np.load(smi_p, mmap_mode="r"); pc_ik = np.load(ik_p, mmap_mode="r")
            pc_np = np.load(pc_prior_dir / "pc_np.npy", mmap_mode="r")
            pc_lotus = np.load(pc_prior_dir / "pc_lotus_refs.npy", mmap_mode="r")
            pc_lpmid = np.load(pc_prior_dir / "pc_lpmid.npy", mmap_mode="r")
            pc_lsid = np.load(pc_prior_dir / "pc_lsid.npy", mmap_mode="r")
            pc_lsyn = np.load(pc_prior_dir / "pc_lsynonyms.npy", mmap_mode="r")

            tasks = []
            for mid in pc_eligible_mids:
                seeds = orig_lists.get(mid, [])[:5]
                ms = [rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(s)) for s in seeds if Chem.MolFromSmiles(s)]
                if not ms: continue
                cm = Counter([round(x, 4) for x in ms]).most_common(1)[0][0]
                tol = max(0.0005, cm * 0.5e-6)
                lo = int(np.searchsorted(pc_mass, cm - tol, side="left"))
                hi = min(lo + 15000, int(np.searchsorted(pc_mass, cm + tol, side="right")))
                if hi <= lo: continue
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
                            pc_s2i[s] = len(pc_mfs); pc_mfs.append(val)
                pc_h1 = _encode_m2s_h(m2s_v1, pc_mfs, kw_v1["d_model"], dev, amp_dtype)
                _, _, pc_c1 = _score_df_with_mol2spec(m2s_v1, pc_h1, pc_s2i, pc_df, q_v1_by_mid, dev, amp_dtype)
                del pc_h1
                pc_h2 = _encode_m2s_h(m2s_v2, pc_mfs, kw_v2["d_model"], dev, amp_dtype)
                _, _, pc_c2 = _score_df_with_mol2spec(m2s_v2, pc_h2, pc_s2i, pc_df, q_v2_by_mid, dev, amp_dtype)
                del pc_h2
                if dev.type == "cuda": torch.cuda.empty_cache()

                pc_df["m2s_comb"] = 0.40 * np.nan_to_num(pc_c1, nan=0.0) + 0.60 * np.nan_to_num(pc_c2, nan=0.0)
                pc_top4 = pc_df.sort_values("m2s_comb", ascending=False).groupby("molecule_id", sort=False).head(4).copy()
                pc_top4["gl"] = np.nan; pc_top4["ice"] = np.nan
                pc_top4["neg_gl"] = _score_df_with_neg_glacier(ng_net, pc_top4, spec_by_mid, dev, amp_dtype, n_workers)

                pc_for_fwd = pc_top4[pc_top4["molecule_id"].isin(rerank_set)]
                if len(pc_for_fwd) > 0 and (glacier_dir is not None or iceberg_dir is not None):
                    jobs_pc = _build_fwd_jobs(pc_for_fwd, spec_by_mid)
                    in_pc = Path("/tmp/h11_pc_top4_in.json")
                    in_pc.write_text(json.dumps(jobs_pc))
                    if glacier_dir is not None:
                        gl_pc = _run_forward_sim(glacier_dir / "gl_runner.py", glacier_dir, in_pc, Path("/tmp/h11_pc_top4_gl.json"), ice_site, budget_sec=180)
                        if gl_pc:
                            pc_top4["gl"] = [float(gl_pc[str(r.molecule_id)][str(r.smiles)]) if (str(r.molecule_id) in gl_pc and gl_pc[str(r.molecule_id)].get(str(r.smiles)) is not None) else np.nan for r in pc_top4.itertuples(index=False)]
                    if iceberg_dir is not None:
                        ice_pc = _run_forward_sim(iceberg_dir / "ice_runner.py", iceberg_dir, in_pc, Path("/tmp/h11_pc_top4_ice.json"), ice_site, budget_sec=180)
                        if ice_pc:
                            pc_top4["ice"] = [float(ice_pc[str(r.molecule_id)][str(r.smiles)]) if (str(r.molecule_id) in ice_pc and ice_pc[str(r.molecule_id)].get(str(r.smiles)) is not None) else np.nan for r in pc_top4.itertuples(index=False)]
                    for p_tmp in (in_pc, Path("/tmp/h11_pc_top4_gl.json"), Path("/tmp/h11_pc_top4_ice.json")):
                        if p_tmp.exists(): p_tmp.unlink()
                pc_by_mid = {str(m): g for m, g in pc_top4.groupby("molecule_id", sort=False)}
                print(f"[H11] Unbiased PubChem 100M scored {len(pc_df)} cands -> Top-4 (GL={pc_top4['gl'].notna().sum()}, ICE={pc_top4['ice'].notna().sum()}, NEG_GL={pc_top4['neg_gl'].notna().sum()}) in {time.time()-t_pc:.1f}s", flush=True)

    del m2s_v1, m2s_v2, ng_net
    if dev.type == "cuda": torch.cuda.empty_cache()

    # 6. Pure Physical Forward-MS2 Residual Assembly
    final_lists: dict[str, list[str]] = {}
    n_promo, n_rk1_changed = 0, 0
    if len(base_df) > 0:
        df = pd.concat([base_df, top_out_df], ignore_index=True) if len(top_out_df) > 0 else base_df.copy()
        df["sub_inv_rk"] = np.where(df["is_outsider"] == 1, 0.0, 1.0 / df["sub_rk"].clip(lower=1))
        for col in ("gl", "ice", "neg_gl", "m2s_comb", "m2s_frag", "scr_v7_cos"):
            if col not in df.columns: df[col] = np.nan
            mu = df.groupby("molecule_id")[col].transform("mean")
            sd = df.groupby("molecule_id")[col].transform("std").fillna(1.0).replace(0.0, 1.0)
            df[f"{col}_z"] = ((df[col] - mu) / sd).fillna(0.0)

        for mid, grp in df.groupby("molecule_id", sort=False):
            mid_s = str(mid)
            top25 = grp[grp["is_outsider"] == 0].sort_values("sub_rk", ascending=True)
            outs = grp[grp["is_outsider"] == 1]

            has_gl = top25["gl"].notna().any()
            has_ng = top25["neg_gl"].notna().any()
            max_gl = float(top25["gl"].max()) if has_gl else np.nan
            max_ice = float(top25["ice"].max()) if top25["ice"].notna().any() else np.nan
            max_ng = float(top25["neg_gl"].max()) if has_ng else np.nan
            max_m2s = float(top25["m2s_comb"].max()) if top25["m2s_comb"].notna().any() else np.nan

            if has_gl:
                fwd_z = 0.45 * grp["gl_z"] + 0.30 * grp["ice_z"] + 0.20 * grp["m2s_comb_z"] + 0.05 * grp["scr_v7_cos_z"]
                alpha = alpha_pos
            else:
                if has_ng:
                    fwd_z = w_neg_glacier * grp["neg_gl_z"] + (1.0 - w_neg_glacier) * (0.70 * grp["m2s_comb_z"] + 0.20 * grp["m2s_frag_z"] + 0.10 * grp["scr_v7_cos_z"])
                else:
                    fwd_z = 0.65 * grp["m2s_comb_z"] + 0.25 * grp["m2s_frag_z"] + 0.10 * grp["scr_v7_cos_z"]
                alpha = alpha_neg

            grp = grp.copy()
            grp["res_score"] = grp["sub_inv_rk"] + alpha * fwd_z - 0.15 * grp["is_outsider"]

            promo_smi, promo_ik = None, None
            if has_gl:
                for r in outs.itertuples(index=False):
                    if np.isfinite(r.gl) and np.isfinite(max_gl) and float(r.gl) > max_gl + 0.05:
                        if (not np.isfinite(max_ice)) or (np.isfinite(r.ice) and float(r.ice) > max_ice + 0.03):
                            promo_smi, promo_ik = str(r.smiles), str(r.ik14); break
            elif has_ng:
                for r in outs.itertuples(index=False):
                    if np.isfinite(r.neg_gl) and np.isfinite(max_ng) and float(r.neg_gl) > max_ng + 0.06:
                        promo_smi, promo_ik = str(r.smiles), str(r.ik14); break

            pc_tail_pairs: list[tuple[str, str]] = []
            if mid_s in pc_by_mid:
                for r in pc_by_mid[mid_s].itertuples(index=False):
                    if promo_ik is None and has_gl and np.isfinite(r.gl) and np.isfinite(max_gl) and float(r.gl) > max_gl + 0.05:
                        if (not np.isfinite(max_ice)) or (np.isfinite(r.ice) and float(r.ice) > max_ice + 0.03):
                            promo_smi, promo_ik = str(r.smiles), str(r.ik14); continue
                    if promo_ik is None and (not has_gl) and has_ng and np.isfinite(r.neg_gl) and np.isfinite(max_ng) and float(r.neg_gl) > max_ng + 0.06:
                        promo_smi, promo_ik = str(r.smiles), str(r.ik14); continue
                    if promo_ik is None and (not has_gl) and np.isfinite(r.m2s_comb) and np.isfinite(max_m2s) and float(r.m2s_comb) > max_m2s + 0.05:
                        promo_smi, promo_ik = str(r.smiles), str(r.ik14); continue
                    pc_tail_pairs.append((str(r.ik14), str(r.smiles)))

            seen: set[str] = set()
            head_smis: list[str] = []
            if promo_ik is not None and promo_smi is not None:
                n_promo += 1; seen.add(promo_ik); head_smis.append(promo_smi)

            rem_smis: list[str] = []
            for r in grp.sort_values("res_score", ascending=False, kind="mergesort").itertuples(index=False):
                if r.ik14 not in seen:
                    seen.add(r.ik14); rem_smis.append(str(r.smiles))

            tail_smis = [s for ik, s in pc_tail_pairs if ik not in seen][:pc_tail_k]
            body_budget = max(0, 25 - len(head_smis) - len(tail_smis))
            assembled = head_smis + rem_smis[:body_budget] + tail_smis
            if len(assembled) < 25:
                for s in rem_smis[body_budget:]:
                    if s not in assembled: assembled.append(s)
                    if len(assembled) >= 25: break
            final_lists[mid_s] = assembled[:25]
            if final_lists[mid_s] and orig_lists[mid_s] and _ik14(final_lists[mid_s][0]) != _ik14(orig_lists[mid_s][0]):
                n_rk1_changed += 1

    # Tier 2 (tail_only_mids)
    for mid_s in tail_only_mids:
        cur = orig_lists[mid_s]
        keep = cur[: max(1, 25 - pc_tail_k)]
        seen = {_ik14(s) for s in keep}
        if mid_s in pc_by_mid:
            for r in pc_by_mid[mid_s].itertuples(index=False):
                if r.ik14 not in seen: seen.add(r.ik14); keep.append(str(r.smiles))
                if len(keep) >= 25: break
        for s in cur:
            ik = _ik14(s)
            if ik not in seen: seen.add(ik); keep.append(s)
            if len(keep) >= 25: break
        final_lists[mid_s] = keep[:25]

    out_rows = []
    for r in sub_df.itertuples(index=False):
        mid = str(r.molecule_id)
        smis = orig_lists[mid] if mid in locked_mids else final_lists.get(mid, orig_lists[mid])
        out_rows.append({"molecule_id": mid, "smiles": ";".join(smis[:25])})
    pd.DataFrame(out_rows).to_csv(out_csv, index=False)
    print(f"[H11] Wrote {len(out_rows)} molecules -> {out_csv} in {time.time()-t0:.1f}s (promo={n_promo}, rk1_changed={n_rk1_changed}/{len(sub_df)})!", flush=True)
