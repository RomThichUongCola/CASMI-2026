"""Evaluate Neg-GLACIER (0.01 Da / 20 ppm Exact-Mass Spectral Entropy Similarity)
on Clean 50/25/25 Negative Mode molecules (standalone + Phase H11 combined with Mol2Spec-v1/v2)!
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/workspace/c2c3_dev/runtime")
sys.path.insert(0, "/workspace/c2c3_dev")
from casmi.mol2spec import map_adduct_id, map_inst_id
from casmi.neg_glacier import (
    NegGLACIERNet,
    channel_mzs_from_frag_mass,
    featurize_neg_glacier,
    spectral_entropy_sim,
)
from bench_phase_h9_zero_reg import _eval_lists

VAL_DIR = Path("/kaggle/input/casmi26-offline-pipeline-val")
WORK_DIR = Path("/workspace/c2c3_dev")


def _feat_ng_w(smi: str):
    return smi, featurize_neg_glacier(smi)


@torch.inference_mode()
def score_neg_glacier(net: NegGLACIERNet, df: pd.DataFrame, spec_by_mid: dict, dev: torch.device, n_workers: int = 14) -> np.ndarray:
    """Compute exact 0.01 Da / 20 ppm Spectral Entropy Similarity for all Negative-mode spectra of each molecule."""
    out = np.full(len(df), np.nan, dtype=np.float32)
    # Identify rows belonging to molecules that have at least 1 Negative-mode spectrum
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
        for s, f in ex.map(_feat_ng_w, uniq_smis, chunksize=64):
            if f is not None:
                smi_to_f[s] = f

    # Batch-encode molecule graphs + subgraphs ONCE!
    valid_smis = list(smi_to_f.keys())
    smi_to_idx = {s: i for i, s in enumerate(valid_smis)}
    n_m = len(valid_smis)
    h_f_all = torch.empty((n_m, 96, net.d_model), dtype=torch.bfloat16, device=dev)
    fv_all = torch.empty((n_m, 96), dtype=torch.bool, device=dev)

    with torch.autocast("cuda", dtype=torch.bfloat16):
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
            h_f_all[st : st + len(ch)] = hf.to(torch.bfloat16)
            fv_all[st : st + len(ch)] = fv

    # Score per molecule across all its Negative-mode spectra using exact 0.01 Da / 20 ppm entropy_sim!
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

            with torch.autocast("cuda", dtype=torch.bfloat16):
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
                p_int = pred[j] ** 2  # convert sqrt-intensity back to linear intensity
                keep = (cmzs >= 40.0) & (cmzs <= pmz + 1.5) & (p_int > 1e-4)
                if keep.sum() < 2:
                    continue
                pm_k, pi_k = cmzs[keep], p_int[keep]
                if len(pm_k) > 100:
                    ti = np.argpartition(-pi_k, 100)[:100]
                    pm_k, pi_k = pm_k[ti], pi_k[ti]
                s_val = spectral_entropy_sim(q_mz, q_it, pm_k, pi_k, mz_tol=0.01, ppm_tol=20.0)
                sim_sum[j] += s_val
                sim_cnt[j] += 1

        for j, p in enumerate(vpos):
            if sim_cnt[j] > 0:
                out[r_idxs[p]] = float(sim_sum[j] / sim_cnt[j])
    return out


def main():
    t0 = time.time()
    gt = pd.read_parquet(VAL_DIR / "ground_truth.parquet")
    test_df = pd.read_parquet(VAL_DIR / "test.parquet")
    gt_map = dict(zip(gt["molecule_id"], gt["inchikey14"]))
    cls_map = dict(zip(gt["molecule_id"], gt["class_label"]))
    subc_map = dict(zip(gt["molecule_id"], gt["subclass"]))
    neg_mids = {str(m) for m, g in test_df.groupby("molecule_id") if all(str(a).endswith("-") for a in g["adduct"].tolist())}
    spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test_df.groupby("molecule_id", sort=False)}

    u = pd.read_parquet(WORK_DIR / "clean502525_union_features.parquet")
    pc_u = pd.read_parquet(WORK_DIR / "clean502525_pc100m_unbiased.parquet")

    dev = torch.device("cuda")
    ck = torch.load(WORK_DIR / "ckpts/neg_glacier_v1/neg_glacier_v1_ema.pt", map_location="cpu", weights_only=False)
    net = NegGLACIERNet(**ck["model_kwargs"]).to(dev)
    net.load_state_dict(ck["state_dict"])
    net.eval()

    u["neg_gl"] = score_neg_glacier(net, u, spec_by_mid, dev)
    pc_u["neg_gl"] = score_neg_glacier(net, pc_u, spec_by_mid, dev)
    print(f"[Neg-GLACIER] Scored union (non-NaN={u['neg_gl'].notna().sum()}) + PC100M (non-NaN={pc_u['neg_gl'].notna().sum()}) in {time.time()-t0:.1f}s!", flush=True)

    u.to_parquet(WORK_DIR / "clean502525_union_features.parquet", index=False)
    pc_u.to_parquet(WORK_DIR / "clean502525_pc100m_unbiased.parquet", index=False)

    # Standalone on the 36 purely-Negative C2+C3 molecules!
    u_top25 = u[u["sub_inv_rk"] > 0].copy()
    u_top25["neg_ens"] = 0.50 * u_top25["neg_gl"].fillna(0) + 0.50 * u_top25["m2s_v12_comb"].fillna(0)
    print("--- STANDALONE NEGATIVE-MODE C2+C3 (36 MOLS) ---", flush=True)
    for col in ("sub_inv_rk", "m2s_comb", "m2s_v2_comb", "neg_gl", "neg_ens"):
        lists = {str(m): g.sort_values(col, ascending=False)["ik14"].tolist()[:25] for m, g in u_top25.groupby("molecule_id", sort=False)}
        res, hits = _eval_lists(lists, gt_map, cls_map, subc_map, neg_mids)
        print(f"  {col:<14}: NEG(36)={res['NEG']:.4f} (H={hits['NEG']}) | C2={res['C2']:.5f} | C3={res['C3']:.5f}", flush=True)

    # Evaluate Phase H11 (Phase H10 + Neg-GLACIER 0.01 Da on Negative Mode!)
    gl_out = json.loads((WORK_DIR / "outsider_top12_gl_out.json").read_text())
    ice_out = json.loads((WORK_DIR / "outsider_top12_ice_out.json").read_text())
    gl_v = u["gl"].to_numpy(dtype=np.float64, copy=True)
    ice_v = u["ice"].to_numpy(dtype=np.float64, copy=True)
    for i, (m, s) in enumerate(zip(u["molecule_id"].tolist(), u["smiles"].tolist())):
        if np.isnan(gl_v[i]) and m in gl_out and gl_out[m].get(s) is not None: gl_v[i] = float(gl_out[m][s])
        if np.isnan(ice_v[i]) and m in ice_out and ice_out[m].get(s) is not None: ice_v[i] = float(ice_out[m][s])
    u["gl"] = gl_v; u["ice"] = ice_v; u["is_outsider"] = (u["sub_inv_rk"] == 0).astype(np.float32)
    u["v7_os"] = 0.50 * u["scr_v7_cos"].fillna(0) + 0.30 * u["scr_v7_pair"].fillna(0) + 0.20 * u["neural_fp"].fillna(0)
    df = pd.concat([u[u["is_outsider"] == 0], u[u["is_outsider"] == 1].sort_values("v7_os", ascending=False).groupby("molecule_id", sort=False).head(12)], ignore_index=True)

    for col in ("gl", "ice", "neg_gl", "m2s_v12_comb", "m2s_v12_frag", "scr_v7_cos"):
        mu = df.groupby("molecule_id")[col].transform("mean")
        sd = df.groupby("molecule_id")[col].transform("std").fillna(1.0).replace(0.0, 1.0)
        df[f"{col}_z"] = ((df[col] - mu) / sd).fillna(0.0)

    pc_gl = json.loads((WORK_DIR / "pc100m_top8_gl_out.json").read_text())
    pc_ice = json.loads((WORK_DIR / "pc100m_top8_ice_out.json").read_text())
    pc_u["gl"] = [float(pc_gl[m][s]) if (m in pc_gl and pc_gl[m].get(s) is not None) else np.nan for m, s in zip(pc_u["molecule_id"], pc_u["smiles"])]
    pc_u["ice"] = [float(pc_ice[m][s]) if (m in pc_ice and pc_ice[m].get(s) is not None) else np.nan for m, s in zip(pc_u["molecule_id"], pc_u["smiles"])]
    pc_top4 = pc_u.sort_values("m2s_v12_comb", ascending=False).groupby("molecule_id", sort=False).head(4)
    pc_by_mid = {str(m): g for m, g in pc_top4.groupby("molecule_id", sort=False)}
    base_lists = {str(m): g.sort_values("sub_rk")["ik14"].tolist()[:25] for m, g in u_top25.groupby("molecule_id", sort=False)}
    rb, _ = _eval_lists(base_lists, gt_map, cls_map, subc_map, neg_mids)

    print("--- PHASE H11 (H10 + Neg-GLACIER 0.01 Da) vs H10 ---", flush=True)
    for tag, w_ng, a_neg in [
        ("H10  (no Neg-GLACIER)", 0.00, 0.30),
        ("H11a (w_ng=0.40, a=0.30)", 0.40, 0.30),
        ("H11b (w_ng=0.50, a=0.35)", 0.50, 0.35),
        ("H11c (w_ng=0.60, a=0.40)", 0.60, 0.40),
    ]:
        out_lists = {}
        for mid, grp in df.groupby("molecule_id", sort=False):
            ms = str(mid); mlib = float(grp["mol_lib_max"].iloc[0]); ep = int(grp["extlib_promo"].iloc[0])
            top25 = grp[grp["is_outsider"] == 0].sort_values("sub_rk")
            if mlib >= 0.85 or ep == 1:
                out_lists[ms] = top25["ik14"].tolist()[:25]; continue
            if mlib >= 0.70:
                iks = top25["ik14"].tolist()[:22]; seen = set(iks)
                if ms in pc_by_mid:
                    for r in pc_by_mid[ms].itertuples(index=False):
                        if r.ik14 not in seen: seen.add(r.ik14); iks.append(r.ik14)
                        if len(iks) >= 25: break
                out_lists[ms] = iks[:25]; continue
            has_gl = top25["gl"].notna().any()
            has_ng = top25["neg_gl"].notna().any()
            max_gl = float(top25["gl"].max()) if has_gl else np.nan
            max_ice = float(top25["ice"].max()) if top25["ice"].notna().any() else np.nan
            max_m2s = float(top25["m2s_v12_comb"].max()) if top25["m2s_v12_comb"].notna().any() else np.nan
            if has_gl:
                fwd_z = 0.45*grp["gl_z"] + 0.30*grp["ice_z"] + 0.20*grp["m2s_v12_comb_z"] + 0.05*grp["scr_v7_cos_z"]
                alpha = 0.18
            else:
                if has_ng and w_ng > 0:
                    fwd_z = w_ng * grp["neg_gl_z"] + (1.0 - w_ng) * (0.70*grp["m2s_v12_comb_z"] + 0.20*grp["m2s_v12_frag_z"] + 0.10*grp["scr_v7_cos_z"])
                else:
                    fwd_z = 0.65*grp["m2s_v12_comb_z"] + 0.25*grp["m2s_v12_frag_z"] + 0.10*grp["scr_v7_cos_z"]
                alpha = a_neg
            grp = grp.copy(); grp["res"] = grp["sub_inv_rk"] + alpha * fwd_z - 0.15 * grp["is_outsider"]
            promo = None; pc_t = []
            if ms in pc_by_mid:
                for r in pc_by_mid[ms].itertuples(index=False):
                    if promo is None and has_gl and np.isfinite(r.gl) and np.isfinite(max_gl) and float(r.gl) > max_gl + 0.05 and ((not np.isfinite(max_ice)) or (np.isfinite(r.ice) and float(r.ice) > max_ice + 0.03)):
                        promo = r.ik14; continue
                    if promo is None and (not has_gl) and np.isfinite(r.m2s_v12_comb) and np.isfinite(max_m2s) and float(r.m2s_v12_comb) > max_m2s + 0.05:
                        promo = r.ik14; continue
                    pc_t.append(r.ik14)
            seen = {promo} if promo else set()
            rem = [r.ik14 for r in grp.sort_values("res", ascending=False, kind="mergesort").itertuples(index=False) if r.ik14 not in seen]
            head = [promo] if promo else []
            out_lists[ms] = (head + rem[:max(0, 25 - len(head) - 3)] + pc_t[:3])[:25]
        res, hits = _eval_lists(out_lists, gt_map, cls_map, subc_map, neg_mids)
        print(f"  [{tag:<25}] ALL={res['ALL']:.5f} ({res['ALL']-rb['ALL']:+.5f}) | C1={res['C1']:.5f} | C2={res['C2']:.5f}(H={hits['C2']}) | C3={res['C3']:.5f}(H={hits['C3']}) | POS={res['POS']:.4f} | NEG={res['NEG']:.4f}(H={hits['NEG']})", flush=True)


if __name__ == "__main__":
    main()
