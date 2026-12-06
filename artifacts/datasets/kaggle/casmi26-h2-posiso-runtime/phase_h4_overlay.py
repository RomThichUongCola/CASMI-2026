"""Phase H4 Overlay: 100% Class-Blind, Strictly Additive Zero-Regression Upgrade over 0.512.

Key safeguards (learned directly from Phase H2 LB 0.433 diagnosis):
  1. Full Spectral-Library Lock: never touch any molecule where
     - Stage-1 `library_max >= 0.65`, OR
     - Stage-7 `ExtLib2` promoted Rank 1 (`submission_pre_apex_extlib.csv[0] != submission_pre_aprior.csv[0]`).
  2. Hard Rank 1..3 Lock of 0.512: NEVER demote 0.512's timsTOF-calibrated Top-3 on any molecule!
  3. High-Precision PubChemLite ±15ppm Wide Recall Insertion (Ranks 4..5):
     Insert up to 2 NEW PubChemLite structures ONLY when `v4_cos >= max(Top-3 v4_cos) - 0.02`.
  4. Conservative Tail Refinement (Ranks 4..20): `0.60 * sub_rr_z + 0.25 * v4_cos_z + 0.15 * v5_pair_z`
     (respects 0.512 timsTOF ranking while gently lifting clear neural winners).
  5. Safe Parallel Pure-C3 8-Op De Novo Tail Injection (Ranks 21..25):
     Inject up to 5 novel exact-formula isomers ONLY when `v5_pair` beats Rank 15.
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
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

from casmi.speccrossranker import SpecCrossRankerV1
from casmi.specgraphnet_v3 import expand_mol_feat_v3_torch
from casmi.specmolgnn import expand_atom_feat_v1_torch

from phase_h2_overlay import (
    ADDUCT_DELTAS,
    _can,
    _encode_query_spectra,
    _ik14,
    _load_model,
    _mutate_8op,
)
from phase_h3_overlay import _feat_worker, _mut_worker


def run_phase_h4_overlay(
    work_dir: Path,
    test_parquet: Path,
    pclite_dir: Path,
    v4_ckpt: Path,
    v5_ckpt: Path,
    out_csv: Path | None = None,
    gate_mlib: float = 0.65,
    lock_top_k: int = 3,
    pclite_ppm: float = 15.0,
    pclite_max_per_mol: int = 400,
    pclite_insert_k: int = 2,
    pclite_cos_margin: float = 0.02,
    enable_pure_c3_tail: bool = True,
    c3_gens: int = 2,
    c3_beam: int = 12,
    c3_max_mut: int = 20,
    c3_tail_start: int = 20,
) -> Path:
    t0 = time.time()
    work_dir = Path(work_dir)
    base_sub_p = work_dir / "submission.csv"
    if not base_sub_p.exists():
        raise FileNotFoundError(f"Base submission.csv not found at {base_sub_p}")
    out_csv = Path(out_csv) if out_csv is not None else base_sub_p

    base_sub = pd.read_csv(base_sub_p)
    mol_ids = base_sub["molecule_id"].astype(str).tolist()
    base_map = {str(r.molecule_id): [s.strip() for s in str(r.smiles).split(";") if s.strip()][:25] for r in base_sub.itertuples(index=False)}

    # 1. Stage-1 library_max lock + Stage-7 ExtLib2 lock (100% class-blind!)
    mol_lib_max: dict[str, float] = {}
    ev_p = work_dir / "frozen_candidate_evidence.parquet"
    if ev_p.exists():
        ev_df = pd.read_parquet(ev_p, columns=["molecule_id", "library_max"])
        for mid, lm in ev_df.groupby("molecule_id", sort=False)["library_max"].max().items():
            mol_lib_max[str(mid)] = float(lm) if pd.notna(lm) else 0.0

    extlib_locked: set[str] = set()
    pre_ext_p = work_dir / "submission_pre_apex_extlib.csv"
    post_ext_p = work_dir / "submission_pre_aprior.csv"
    if pre_ext_p.exists() and post_ext_p.exists():
        m_pre = {str(r.molecule_id): str(r.smiles).split(";")[0].strip() for r in pd.read_csv(pre_ext_p).itertuples(index=False)}
        m_post = {str(r.molecule_id): str(r.smiles).split(";")[0].strip() for r in pd.read_csv(post_ext_p).itertuples(index=False)}
        for mid in mol_ids:
            if m_pre.get(mid, "") != m_post.get(mid, ""):
                extlib_locked.add(mid)

    active_mids = [mid for mid in mol_ids if mol_lib_max.get(mid, 0.0) < gate_mlib and mid not in extlib_locked]
    print(
        f"[H4] Total={len(mol_ids)} | Stage1-locked={sum(mol_lib_max.get(m,0)>=gate_mlib for m in mol_ids)} "
        f"| ExtLib2-locked={len(extlib_locked)} | Active={len(active_mids)} (Rank 1..{lock_top_k} HARD-LOCKED)",
        flush=True,
    )
    if not active_mids:
        if out_csv != base_sub_p:
            base_sub.to_csv(out_csv, index=False)
        return out_csv

    # 2. Collect base Top-25 + NEW PubChemLite ±15ppm candidates for active_mids
    test_df = pd.read_parquet(test_parquet)
    spec_by_mid: dict[str, list] = {}
    for r in test_df.itertuples(index=False):
        spec_by_mid.setdefault(str(r.molecule_id), []).append(r)

    base_rows = []
    existing_iks_by_mid: dict[str, set[str]] = {}
    for mid in active_mids:
        iks_m = set()
        for rk, s in enumerate(base_map[mid], 1):
            ik = _ik14(s)
            if ik:
                iks_m.add(ik)
            base_rows.append((mid, s, ik, rk))
        existing_iks_by_mid[mid] = iks_m
    base_df = pd.DataFrame(base_rows, columns=["molecule_id", "smiles", "inchikey14", "sub_rk"])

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
    pc_df = pd.DataFrame(pc_new_rows, columns=["molecule_id", "smiles", "inchikey14"]) if pc_new_rows else pd.DataFrame(columns=["molecule_id", "smiles", "inchikey14"])
    print(f"[H4] Candidates: base={len(base_df)}, new_pclite={len(pc_df)} ({time.time()-t0:.1f}s)", flush=True)

    # 3. Featurize & GPU score with v4-PosIso + v5-PosIso-25k
    n_workers = min(8, max(2, os.cpu_count() or 2))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    uniq_smis = list(set(base_df["smiles"].tolist()) | set(pc_df["smiles"].tolist()))
    smi_to_idx = {}
    mol_feats = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for s, val in ex.map(_feat_worker, uniq_smis, chunksize=64):
            if val is not None:
                smi_to_idx[s] = len(mol_feats)
                mol_feats.append(val)
    print(f"[H4] Featurized {len(mol_feats)}/{len(uniq_smis)} unique SMILES in {time.time()-t0:.1f}s", flush=True)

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

    spec_cache_v5 = {}
    for tag, ck_p in (("v4", v4_ckpt), ("v5", v5_ckpt)):
        t_m = time.time()
        net = _load_model(str(ck_p), dev)
        c_all, z_all = _encode_mols(net)
        for target_df in (base_df, pc_df):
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
        print(f"[H4] Scored {tag} in {time.time()-t_m:.1f}s", flush=True)

    # 4. Build Rank 1..3 locked + high-precision PubChemLite inserts (Ranks 4..5) + conservative tail refinement
    pc_by_mid = {str(m): g for m, g in pc_df.groupby("molecule_id", sort=False)} if len(pc_df) > 0 else {}
    active_ranked: dict[str, list[str]] = {}
    active_v5_ref: dict[str, float] = {}
    n_pc_mols, n_pc_cands = 0, 0

    for mid, grp in base_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        grp = grp.sort_values("sub_rk", ascending=True, kind="mergesort")
        locked = grp["smiles"].tolist()[:lock_top_k]
        locked_iks = {_ik14(s) for s in locked}
        top_ret_cos = float(grp["scr_v4_cos"].iloc[:lock_top_k].max()) if grp["scr_v4_cos"].iloc[:lock_top_k].notna().any() else np.nan

        # High-precision PubChemLite insertion right after lock_top_k
        inserts = []
        if pclite_insert_k > 0 and mid_s in pc_by_mid and np.isfinite(top_ret_cos):
            gp = pc_by_mid[mid_s].copy()
            gp["sk"] = gp["scr_v4_cos"].fillna(-9.0) + 0.5 * gp["scr_v5_pair"].fillna(-9.0)
            gp = gp.sort_values("sk", ascending=False)
            seen_i = set(locked_iks)
            for x in gp.itertuples(index=False):
                if not np.isfinite(x.scr_v4_cos) or float(x.scr_v4_cos) < top_ret_cos - pclite_cos_margin:
                    continue
                ik = str(x.inchikey14)[:14]
                if ik and ik not in seen_i:
                    inserts.append(str(x.smiles))
                    seen_i.add(ik)
                    if len(inserts) >= pclite_insert_k:
                        break
        if inserts:
            n_pc_mols += 1
            n_pc_cands += len(inserts)

        # Conservative refinement of remaining 0.512 tail (Ranks lock_top_k+1 .. 25)
        tail = grp.iloc[lock_top_k:].copy()
        if len(tail) > 1:
            rr = 1.0 / (tail["sub_rk"].to_numpy(dtype=np.float64) + 2.0)
            v4c = tail["scr_v4_cos"].fillna(tail["scr_v4_cos"].mean() if tail["scr_v4_cos"].notna().any() else 0.0).to_numpy(dtype=np.float64)
            v5p = tail["scr_v5_pair"].fillna(tail["scr_v5_pair"].mean() if tail["scr_v5_pair"].notna().any() else 0.0).to_numpy(dtype=np.float64)
            z = lambda a: (a - np.mean(a)) / (np.std(a) + 1e-6)
            tail["blend"] = 0.60 * z(rr) + 0.25 * z(v4c) + 0.15 * z(v5p)
            tail = tail.sort_values("blend", ascending=False, kind="mergesort")

        seen_all = {_ik14(s) for s in (locked + inserts)}
        tail_smis = [str(s) for s in tail["smiles"].tolist() if _ik14(str(s)) not in seen_all]
        merged = (locked + inserts + tail_smis)[:25]
        active_ranked[mid_s] = merged

        # Reference v5_pair at rank 15 for Pure-C3 tail gate
        v5_vals = grp["scr_v5_pair"].to_numpy(dtype=np.float64)
        r15 = min(len(v5_vals) - 1, 14)
        active_v5_ref[mid_s] = float(v5_vals[r15]) if np.isfinite(v5_vals[r15]) else -999.0

    print(f"[H4] PubChemLite inserts: {n_pc_cands} cands across {n_pc_mols}/{len(active_mids)} active mols", flush=True)

    # 5. Safe Parallel Pure-C3 8-Op De Novo Tail Injection (Ranks c3_tail_start+1 .. 25 ONLY if beats Rank 15!)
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
        print(f"[H4] Parallel Pure-C3 tail injection done in {time.time()-t_c3:.1f}s | mols={n_inj_m}/{len(active_mids)}, novel={n_inj_c}", flush=True)

    # 6. Write final submission.csv
    out_rows = []
    for mid in mol_ids:
        cands = active_ranked.get(mid, list(base_map[mid]))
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
    print(f"[H4] Wrote {out_csv} ({len(out_df)} rows) cleanly in {time.time()-t0:.1f}s!", flush=True)
    return out_csv
