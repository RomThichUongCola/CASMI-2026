"""Phase H3 Overlay: Union >25 + PubChemLite Wide Mass-Window Recall (±15 ppm, 385k structures)
+ SpecCrossRanker-(v4-PosIso + v5-PosIso-25k)
+ Zero-Leak Scale-Invariant 5-Fold Pairwise+Pointwise Linear Ensemble (strict OOF 0.39726, C2=0.33050, C3=0.33731, gate mlib<0.65)
+ Fast 4-Worker Parallel Pure-C3 8-Op De Novo Tail Injection.
"""

from __future__ import annotations

import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

from casmi.speccrossranker import SpecCrossRankerV1
from casmi.specgraphnet_v3 import (
    MAX_PEAKS,
    META_DIM,
    expand_mol_feat_v3_torch,
    expand_peaks_v3_torch,
    featurize_molecule_v3,
    featurize_spectrum_v3,
)
from casmi.specmolgnn import expand_atom_feat_v1_torch, featurize_graph_v1

from phase_h2_overlay import (
    ADDUCT_DELTAS,
    _can,
    _encode_query_spectra,
    _ik14,
    _load_model,
    _mol_info,
    _mutate_8op,
)


def _feat_worker(s: str):
    mf = featurize_molecule_v3(s, canonicalize_tautomer=False)
    gf = featurize_graph_v1(s, canonicalize_tautomer=False)
    if mf is None or gf is None:
        return s, None
    return s, (
        mf["fp_r2_u8"], mf["fp_r3_pack"], mf["fp_ap_pack"], mf["maccs_desc_fp16"],
        gf["atom_u8"], np.uint8(gf["n_atoms"]), gf["pair_triu_u8"],
    )


def _mut_worker(args_t: tuple[str, int]) -> list[str]:
    return _mutate_8op(args_t[0], max_out=args_t[1])


def run_phase_h3_overlay(
    work_dir: Path,
    test_parquet: Path,
    pclite_dir: Path,
    v4_ckpt: Path,
    v5_ckpt: Path,
    weights_json: Path,
    out_csv: Path | None = None,
    pclite_ppm: float = 15.0,
    pclite_max_per_mol: int = 400,
    pclite_keep_top: int = 25,
    enable_pure_c3_tail: bool = True,
    c3_gens: int = 2,
    c3_beam: int = 12,
    c3_max_mut: int = 20,
    c3_tail_start: int = 18,
) -> Path:
    t0 = time.time()
    work_dir = Path(work_dir)
    base_sub_p = work_dir / "submission.csv"
    if not base_sub_p.exists():
        raise FileNotFoundError(f"Base submission.csv not found at {base_sub_p}")
    out_csv = Path(out_csv) if out_csv is not None else base_sub_p

    base_sub = pd.read_csv(base_sub_p)
    mol_ids = base_sub["molecule_id"].astype(str).tolist()
    base_map = {str(r.molecule_id): [s.strip() for s in str(r.smiles).split(";") if s.strip()] for r in base_sub.itertuples(index=False)}

    w_cfg = json.loads(Path(weights_json).read_text())
    feat_names: list[str] = w_cfg["features"]
    gate_mlib: float = float(w_cfg.get("gate_mlib", 0.65))
    w_pair_blend: float = float(w_cfg.get("w_pair_blend", 0.65))
    w_lr_blend: float = float(w_cfg.get("w_lr_blend", 0.35))
    fold_models: list[dict] = w_cfg["fold_models"]

    # 1. Load stage CSVs, evidence parquet, VT lists
    csv_files = sorted(work_dir.glob("submission*.csv"))
    stage_names = [p.stem for p in csv_files]
    stage_ranks: dict[str, dict[str, dict[str, int]]] = {mid: {} for mid in mol_ids}
    for p, st_name in zip(csv_files, stage_names):
        df_s = pd.read_csv(p)
        for r in df_s.itertuples(index=False):
            mid = str(r.molecule_id)
            if mid not in stage_ranks:
                continue
            for rk, s in enumerate(str(r.smiles).split(";"), 1):
                s = s.strip()
                if s:
                    stage_ranks[mid].setdefault(s, {})[st_name] = rk

    ev_by_smi, ev_by_key, mol_lib_max = {}, {}, {}
    ev_p = work_dir / "frozen_candidate_evidence.parquet"
    if ev_p.exists():
        ev_df = pd.read_parquet(ev_p)
        for r in ev_df.itertuples(index=False):
            mid = str(r.molecule_id)
            lm = float(r.library_max) if pd.notna(r.library_max) else 0.0
            mol_lib_max[mid] = max(mol_lib_max.get(mid, 0.0), lm)
            rec = {
                "ev_proxy_gl": float(r.proxy_gl) if pd.notna(r.proxy_gl) else np.nan,
                "ev_ice": float(r.ice) if pd.notna(r.ice) else np.nan,
                "ev_gl": float(r.gl) if pd.notna(r.gl) else np.nan,
                "ev_main_rk": float(r.main_rank) if pd.notna(r.main_rank) else 999.0,
                "ev_prefus_rk": float(r.prefusion_rank) if pd.notna(r.prefusion_rank) else 999.0,
                "ev_eng2_rk": float(r.engine2_rank) if pd.notna(r.engine2_rank) else 999.0,
                "ev_pc_rk": float(r.pubchem_rank) if pd.notna(r.pubchem_rank) else 999.0,
                "ev_base_rk": float(r.baseline_rank) if pd.notna(r.baseline_rank) else 999.0,
            }
            ev_by_smi[(mid, str(r.smiles).strip())] = rec
            mk = str(r.metric_key)[:14] if pd.notna(r.metric_key) else ""
            if mk:
                ev_by_key[(mid, mk)] = rec

    vt_by_smi = {}
    vt_p = work_dir / "vt_lists.json"
    if vt_p.exists():
        vt = json.loads(vt_p.read_text())
        for mid, obj in vt.items():
            if mid not in stage_ranks:
                continue
            for i, s in enumerate(obj.get("smiles", [])):
                s = str(s).strip()
                if not s:
                    continue
                stage_ranks[mid].setdefault(s, {})
                rec = {"vt_rk": float(i + 1)}
                for fld in ("fz", "prior", "pc"):
                    arr = obj.get(fld, [])
                    rec[f"vt_{fld}"] = float(arr[i]) if (isinstance(arr, list) and i < len(arr) and arr[i] is not None) else np.nan
                vt_by_smi[(mid, s)] = rec

    active_mids = [mid for mid in mol_ids if mol_lib_max.get(mid, 0.0) < gate_mlib]
    print(f"[H3] Total mols={len(mol_ids)} | C1-protected (mlib>={gate_mlib})={len(mol_ids)-len(active_mids)} | Active C2/C3={len(active_mids)}", flush=True)
    if not active_mids:
        if out_csv != base_sub_p:
            base_sub.to_csv(out_csv, index=False)
        return out_csv

    # 2. Build Union >25 table for active_mids
    rows = []
    mol_cache = {}
    existing_iks_by_mid: dict[str, set[str]] = {}
    for mid in active_mids:
        by_ik = {}
        for s, st_d in stage_ranks[mid].items():
            if s not in mol_cache:
                mol_cache[s] = _mol_info(s)
            ik, fm, sc, fp = mol_cache[s]
            if not ik:
                continue
            cur_rk = st_d.get("submission", 999)
            if ik not in by_ik:
                by_ik[ik] = (s, dict(st_d))
            else:
                prev_s, prev_d = by_ik[ik]
                merged = dict(prev_d)
                for k_st, v_rk in st_d.items():
                    if k_st not in merged or v_rk < merged[k_st]:
                        merged[k_st] = v_rk
                best_s = s if cur_rk < prev_d.get("submission", 999) else prev_s
                by_ik[ik] = (best_s, merged)

        existing_iks_by_mid[mid] = set(by_ik.keys())
        for ik, (s, st_d) in by_ik.items():
            ev_r = ev_by_smi.get((mid, s)) or ev_by_key.get((mid, ik)) or {}
            vt_r = vt_by_smi.get((mid, s), {})
            rrf_all = sum(1.0 / (10.0 + rk) for rk in st_d.values())
            sub_rk = float(st_d.get("submission", 999))
            rows.append({
                "molecule_id": mid,
                "smiles": s,
                "inchikey14": ik,
                "sub_rk": sub_rk,
                "sub_rr": 1.0 / (sub_rk + 2.0) if sub_rk < 999 else 0.0,
                "rrf_all": rrf_all,
                "ev_proxy_gl": ev_r.get("ev_proxy_gl", np.nan),
                "ev_ice": ev_r.get("ev_ice", np.nan),
                "ev_gl": ev_r.get("ev_gl", np.nan),
                "ev_main_rr": 1.0 / (ev_r.get("ev_main_rk", 999.0) + 2.0) if ev_r.get("ev_main_rk", 999.0) < 999 else 0.0,
                "ev_prefus_rr": 1.0 / (ev_r.get("ev_prefus_rk", 999.0) + 2.0) if ev_r.get("ev_prefus_rk", 999.0) < 999 else 0.0,
                "ev_eng2_rr": 1.0 / (ev_r.get("ev_eng2_rk", 999.0) + 2.0) if ev_r.get("ev_eng2_rk", 999.0) < 999 else 0.0,
                "ev_pc_rr": 1.0 / (ev_r.get("ev_pc_rk", 999.0) + 2.0) if ev_r.get("ev_pc_rk", 999.0) < 999 else 0.0,
                "ev_base_rr": 1.0 / (ev_r.get("ev_base_rk", 999.0) + 2.0) if ev_r.get("ev_base_rk", 999.0) < 999 else 0.0,
                "vt_rr": 1.0 / (vt_r.get("vt_rk", 999.0) + 2.0) if vt_r.get("vt_rk", 999.0) < 999 else 0.0,
                "vt_fz": vt_r.get("vt_fz", np.nan),
                "vt_prior": vt_r.get("vt_prior", np.nan),
                "vt_pc": vt_r.get("vt_pc", np.nan),
                "from_pclite_new": 0.0,
            })

    df_union = pd.DataFrame(rows)
    test_df = pd.read_parquet(test_parquet)
    spec_by_mid = {}
    for r in test_df.itertuples(index=False):
        spec_by_mid.setdefault(str(r.molecule_id), []).append(r)

    # 3. PubChemLite Wide Mass-Window Recall (±15 ppm) for active_mids!
    pc_new_rows = []
    pc_mass_p = Path(pclite_dir) / "pubchemlite_mass.npy"
    pc_meta_p = Path(pclite_dir) / "pubchemlite_meta.pkl"
    if pc_mass_p.exists() and pc_meta_p.exists():
        pc_mass = np.load(pc_mass_p)
        pc_meta = pickle.load(open(pc_meta_p, "rb"))
        pc_keys, pc_smis = pc_meta["keys"], pc_meta["smiles"]
        for mid in active_mids:
            ex_ik = existing_iks_by_mid.get(mid, set())
            nms = []
            for r in spec_by_mid.get(mid, []):
                add = str(r.adduct)
                if add in ADDUCT_DELTAS:
                    nm = float(r.precursor_mz) - ADDUCT_DELTAS[add]
                    if not any(abs(nm - x) < 0.005 for x in nms):
                        nms.append(nm)
            seen_new = set()
            for nm in nms[:3]:
                tol = max(0.005, nm * pclite_ppm * 1e-6)
                lo = int(np.searchsorted(pc_mass, nm - tol, side="left"))
                hi = int(np.searchsorted(pc_mass, nm + tol, side="right"))
                for idx in range(lo, min(hi, lo + pclite_max_per_mol)):
                    ik = str(pc_keys[idx])[:14]
                    if not ik or ik in ex_ik or ik in seen_new:
                        continue
                    seen_new.add(ik)
                    pc_new_rows.append((mid, str(pc_smis[idx]), ik))
        print(f"[H3] PubChemLite ±{pclite_ppm}ppm found {len(pc_new_rows)} NEW candidates ({time.time()-t0:.1f}s)", flush=True)

    # 4. Score BOTH union + new PubChemLite candidates with v4 & v5 in ONE batched GPU pass!
    n_workers = min(8, max(2, os.cpu_count() or 2))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    all_smis_set = set(df_union["smiles"].tolist())
    for _, s, _ in pc_new_rows:
        all_smis_set.add(s)
    uniq_smis = list(all_smis_set)

    smi_to_idx = {}
    mol_feats = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for s, val in ex.map(_feat_worker, uniq_smis, chunksize=64):
            if val is not None:
                smi_to_idx[s] = len(mol_feats)
                mol_feats.append(val)
    print(f"[H3] Featurized {len(mol_feats)}/{len(uniq_smis)} unique SMILES ({n_workers}w) in {time.time()-t0:.1f}s", flush=True)

    @torch.inference_mode()
    def _encode_mols(net: SpecCrossRankerV1, bs: int = 256):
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

    # Combine union + pc_new temporarily for scoring, then prune pc_new to top-K per mol
    pc_df = pd.DataFrame(pc_new_rows, columns=["molecule_id", "smiles", "inchikey14"]) if pc_new_rows else pd.DataFrame(columns=["molecule_id", "smiles", "inchikey14"])
    spec_cache_v5 = {}

    for tag, ck_p in (("v4", v4_ckpt), ("v5", v5_ckpt)):
        t_m = time.time()
        net = _load_model(str(ck_p), dev)
        c_all, z_all = _encode_mols(net)

        for target_df in (df_union, pc_df):
            if len(target_df) == 0:
                continue
            p_arr = np.full(len(target_df), np.nan, dtype=np.float32)
            c_arr = np.full(len(target_df), np.nan, dtype=np.float32)
            for mid, grp in target_df.groupby("molecule_id", sort=False):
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
            target_df[f"scr_{tag}_pair"] = p_arr
            target_df[f"scr_{tag}_cos"] = c_arr

        del net, c_all, z_all
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[H3] Scored {tag} in {time.time()-t_m:.1f}s", flush=True)

    # Keep Top-K NEW PubChemLite candidates per molecule by v4_cos + 0.5*v5_pair
    if len(pc_df) > 0:
        pc_df["sort_key"] = pc_df["scr_v4_cos"].fillna(-9.0) + 0.5 * pc_df["scr_v5_pair"].fillna(-9.0)
        pc_kept = pc_df.sort_values(["molecule_id", "sort_key"], ascending=[True, False]).groupby("molecule_id", sort=False).head(pclite_keep_top).drop(columns=["sort_key"]).copy()
        pc_kept["sub_rk"] = 999.0
        for c in ("sub_rr", "rrf_all", "ev_main_rr", "ev_prefus_rr", "ev_eng2_rr", "ev_pc_rr", "ev_base_rr", "vt_rr"):
            pc_kept[c] = 0.0
        for c in ("ev_proxy_gl", "ev_ice", "ev_gl", "vt_fz", "vt_prior", "vt_pc"):
            pc_kept[c] = np.nan
        pc_kept["from_pclite_new"] = 1.0
        df = pd.concat([df_union, pc_kept], ignore_index=True)
    else:
        df = df_union

    # 5. Compute tan_w_v4 + scale-invariant H3 features
    tan_w_v4 = np.zeros(len(df), dtype=np.float32)
    for mid, grp in df.groupby("molecule_id", sort=False):
        idxs = grp.index.to_numpy()
        smis = grp["smiles"].tolist()
        fps = []
        for s in smis:
            if s not in mol_cache:
                mol_cache[s] = _mol_info(s)
            fps.append(mol_cache[s][3])
        v4p = grp["scr_v4_pair"].to_numpy(dtype=np.float64)
        mu = np.nanmean(v4p) if np.any(np.isfinite(v4p)) else 0.0
        sd = (np.nanstd(v4p) + 1e-5) if np.any(np.isfinite(v4p)) else 1.0
        v4z = np.where(np.isfinite(v4p), (v4p - mu) / sd, -3.0)
        w4 = np.exp(np.clip(v4z - v4z.max(), -10.0, 0.0))
        w4 /= w4.sum() + 1e-9
        for i in range(len(idxs)):
            if fps[i] is None:
                continue
            sims = np.array([DataStructs.TanimotoSimilarity(fps[i], f) if f is not None else 0.0 for f in fps], dtype=np.float64)
            sims[i] = 0.0
            tan_w_v4[idxs[i]] = float(np.dot(sims, w4))
    df["tan_w_v4"] = tan_w_v4

    for col, tag in (
        ("scr_v5_pair", "v5p"), ("scr_v5_cos", "v5c"),
        ("scr_v4_pair", "v4p"), ("scr_v4_cos", "v4c"),
        ("ev_ice", "ice"), ("ev_gl", "gl"), ("ev_proxy_gl", "pgl"),
        ("vt_fz", "vt"), ("vt_pc", "vtpc"), ("vt_prior", "vtpr"),
        ("rrf_all", "rrf"), ("tan_w_v4", "tan4"),
    ):
        grp = df.groupby("molecule_id")[col]
        mu = grp.transform("mean")
        sd = grp.transform("std").fillna(1.0).clip(lower=1e-5)
        mx = grp.transform("max")
        df[f"{col}_mz"] = (df[col] - mu) / sd
        df[f"{col}_mgap"] = df[col] - mx
        rk = grp.rank(ascending=False, method="min").fillna(999.0)
        df[f"rr_{tag}"] = 1.0 / (rk + 2.0)
        ex = np.exp(np.clip(df[f"{col}_mz"].fillna(-3.0) * 1.5, -10.0, 10.0))
        df[f"prob_{tag}"] = ex / ex.groupby(df["molecule_id"]).transform("sum").clip(lower=1e-9)

    df["scr_v45_pair_mz"] = 0.5 * df["scr_v4_pair_mz"] + 0.5 * df["scr_v5_pair_mz"]
    df["scr_v45_cos_mz"] = 0.5 * df["scr_v4_cos_mz"] + 0.5 * df["scr_v5_cos_mz"]
    df["has_ev_ice"] = df["ev_ice"].notna().astype(np.float32)
    df["has_vt"] = (df["vt_rr"] > 0).astype(np.float32)
    df["pclite_x_v4cos"] = df["from_pclite_new"] * df["scr_v4_cos_mz"].fillna(-2.0)
    df["pclite_x_v5pair"] = df["from_pclite_new"] * df["scr_v5_pair_mz"].fillna(-2.0)
    df["pclite_x_v45cos"] = df["from_pclite_new"] * df["scr_v45_cos_mz"].fillna(-2.0)
    for zc in ("ev_ice_mz", "ev_gl_mz", "ev_proxy_gl_mz", "vt_pc_mz", "vt_fz_mz"):
        if zc in df.columns:
            df[zc] = df[zc].fillna(-1.0 * df["from_pclite_new"])

    # 6. Score with 5-fold averaged H3 linear ensemble
    X = df[feat_names].to_numpy(dtype=np.float64)
    sc_pair = np.zeros(len(df), dtype=np.float64)
    sc_lr = np.zeros(len(df), dtype=np.float64)
    for fm in fold_models:
        med = np.asarray(fm["med"], dtype=np.float64)
        mean = np.asarray(fm["mean"], dtype=np.float64)
        scale = np.asarray(fm["scale"], dtype=np.float64)
        Xi = np.where(np.isfinite(X), X, med)
        Xs = np.clip((Xi - mean) / np.where(scale > 1e-9, scale, 1.0), -5.0, 5.0)
        sc_pair += Xs @ np.asarray(fm["w_pair"], dtype=np.float64)
        sc_lr += Xs @ np.asarray(fm["w_lr"], dtype=np.float64) + float(fm["b_lr"])
    sc_pair /= len(fold_models)
    sc_lr /= len(fold_models)

    df["h3_pair"] = sc_pair
    df["h3_lr"] = sc_lr
    for k in ("h3_pair", "h3_lr"):
        g = df.groupby("molecule_id")[k]
        df[f"{k}_z"] = (df[k] - g.transform("mean")) / g.transform("std").fillna(1.0).clip(lower=1e-5)
    df["h3_score"] = w_pair_blend * df["h3_pair_z"] + w_lr_blend * df["h3_lr_z"]

    final_map: dict[str, list[str]] = {mid: list(base_map[mid][:25]) for mid in mol_ids}
    active_ranked: dict[str, list[str]] = {}
    active_v5_ref: dict[str, float] = {}
    for mid, grp in df.groupby("molecule_id", sort=False):
        gs = grp.sort_values("h3_score", ascending=False, kind="mergesort")
        active_ranked[str(mid)] = gs["smiles"].tolist()[:25]
        v5_vals = gs["scr_v5_pair"].to_numpy(dtype=np.float64)
        ref_idx = min(len(v5_vals) - 1, max(0, c3_tail_start - 1))
        active_v5_ref[str(mid)] = float(v5_vals[ref_idx]) if np.isfinite(v5_vals[ref_idx]) else -999.0

    # 7. Fast Parallel Pure-C3 8-Op De Novo Tail Injection
    if enable_pure_c3_tail and len(active_mids) > 0:
        t_c3 = time.time()
        m5 = _load_model(str(v5_ckpt), dev)
        feat_cache_c3: dict = {}
        n_inj_m, n_inj_c = 0, 0

        @torch.inference_mode()
        def _score_v5_par(q_s, q_z, smis: list[str], ex_pool: ProcessPoolExecutor, bs: int = 256) -> np.ndarray:
            missing = [s for s in smis if s not in feat_cache_c3]
            if missing:
                for s, val in ex_pool.map(_feat_worker, missing, chunksize=32):
                    feat_cache_c3[s] = val
            sc_out = np.full(len(smis), -1e9, dtype=np.float32)
            v_idx, fl = [], []
            for i, s in enumerate(smis):
                if feat_cache_c3.get(s) is not None:
                    v_idx.append(i)
                    fl.append(feat_cache_c3[s])
            if not v_idx:
                return sc_out
            for st in range(0, len(v_idx), bs):
                ch = fl[st : st + bs]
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
                for j, vi in enumerate(v_idx[st : st + bs]):
                    sc_out[vi] = ps[j]
            return sc_out

        with ProcessPoolExecutor(max_workers=n_workers) as ex_pool:
            for mid in active_mids:
                if mid not in spec_cache_v5 or mid not in active_ranked:
                    continue
                q_s, q_z = spec_cache_v5[mid]
                top_ret = active_ranked[mid]
                ret_iks = {_ik14(s) for s in top_ret}
                pool = {}
                for s in top_ret[:c3_beam]:
                    cs = _can(s)
                    if cs:
                        pool[cs] = cs
                frontier = list(pool.keys())[:c3_beam]
                for _ in range(c3_gens):
                    for ml in ex_pool.map(_mut_worker, [(p, c3_max_mut) for p in frontier]):
                        for mut in ml:
                            if mut not in pool:
                                pool[mut] = mut
                    all_p = list(pool.keys())
                    sc_p = _score_v5_par(q_s, q_z, all_p, ex_pool)
                    frontier = [all_p[i] for i in np.argsort(-sc_p)[:c3_beam]]

                all_p = list(pool.keys())
                sc_p = _score_v5_par(q_s, q_z, all_p, ex_pool)
                ord_i = np.argsort(-sc_p)
                ref_thr = active_v5_ref.get(mid, -999.0)
                novel_picks = []
                seen_new_iks = set(ret_iks)
                for idx in ord_i:
                    if sc_p[idx] <= ref_thr:
                        break
                    s_cand = all_p[idx]
                    ik_c = _ik14(s_cand)
                    if not ik_c or ik_c in seen_new_iks:
                        continue
                    seen_new_iks.add(ik_c)
                    novel_picks.append(s_cand)
                    if len(novel_picks) >= (25 - c3_tail_start):
                        break
                if novel_picks:
                    keep_n = 25 - len(novel_picks)
                    active_ranked[mid] = (top_ret[:keep_n] + novel_picks)[:25]
                    n_inj_m += 1
                    n_inj_c += len(novel_picks)

        del m5
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[H3] Parallel Pure-C3 tail injection done in {time.time()-t_c3:.1f}s | mols={n_inj_m}/{len(active_mids)}, novel={n_inj_c}", flush=True)

    # 8. Write final submission.csv
    out_rows = []
    for mid in mol_ids:
        cands = active_ranked.get(mid, final_map[mid])
        seen = set(cands)
        for s in base_map[mid]:
            if len(cands) >= 25:
                break
            if s not in seen:
                cands.append(s)
                seen.add(s)
        out_rows.append({"molecule_id": mid, "smiles": ";".join(cands[:25])})

    out_df = pd.DataFrame(out_rows)
    assert len(out_df) == len(base_sub), f"Row count mismatch: {len(out_df)} vs {len(base_sub)}"
    out_df.to_csv(out_csv, index=False)
    print(f"[H3] Wrote {out_csv} ({len(out_df)} rows) cleanly in {time.time()-t0:.1f}s!", flush=True)
    return out_csv
