"""Score ALL Clean 50/25/25 candidates (Union Top-25+Outsiders + Unbiased PubChem 100M)
with Mol2Spec-DualMode-v2-HiRes (0.05 Da, 6L, 1.13M) and benchmark:
  1) Standalone v1 vs v2 vs (v1+v2) on ALL 400, C2, C3, C23_POS, C23_NEG(36)
  2) Unbiased PubChem 100M Top-4/8/12 GT recovery: v1 vs v2 vs (v1+v2)
  3) Zero-Regression Phase H10 (v1+v2) vs Phase H9 (v1) on Clean 50/25/25!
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
import torch.nn.functional as F
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/workspace/c2c3_dev/runtime")
sys.path.insert(0, "/workspace/c2c3_dev")
from casmi.mol2spec import Mol2SpecDualMode, map_adduct_id, map_inst_id
from casmi.specgraphnet_v3 import expand_mol_feat_v3_torch, featurize_molecule_v3
from bench_phase_h9_zero_reg import _eval_lists

VAL_DIR = Path("/kaggle/input/casmi26-offline-pipeline-val")
WORK_DIR = Path("/workspace/c2c3_dev")


def _feat_v3_w(smi: str):
    mf = featurize_molecule_v3(smi, canonicalize_tautomer=False)
    if mf is None:
        return smi, None
    return smi, (mf["fp_r2_u8"], mf["fp_r3_pack"], mf["fp_ap_pack"], mf["maccs_desc_fp16"])


def _build_q_v2(rows_q, frag_bins: int, nl_bins: int, bin_scale: float):
    out_q = []
    for r in rows_q:
        mzs = np.asarray(r.ms2_mzs, dtype=np.float32)
        its = np.asarray(r.ms2_normalized_intensities, dtype=np.float32)
        if len(mzs) == 0:
            continue
        pmz = float(r.precursor_mz)
        fv = np.zeros(frag_bins, dtype=np.float32)
        nv = np.zeros(nl_bins, dtype=np.float32)
        w = np.sqrt(np.clip(its, 0.0, None))
        fb = np.rint(mzs * bin_scale).astype(np.int64)
        ok = (fb >= 0) & (fb < frag_bins)
        np.add.at(fv, fb[ok], w[ok])
        nb = np.rint((pmz - mzs) * bin_scale).astype(np.int64)
        okn = (nb >= 0) & (nb < nl_bins)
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
def _score_v2(net, mol_h, smi_to_idx, df, q_by_mid, dev):
    n = len(df)
    f_arr = np.full(n, np.nan, dtype=np.float32)
    nl_arr = np.full(n, np.nan, dtype=np.float32)
    c_arr = np.full(n, np.nan, dtype=np.float32)
    with torch.autocast("cuda", dtype=torch.bfloat16):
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


def main():
    t0 = time.time()
    gt = pd.read_parquet(VAL_DIR / "ground_truth.parquet")
    test_df = pd.read_parquet(VAL_DIR / "test.parquet")
    gt_map = dict(zip(gt["molecule_id"], gt["inchikey14"]))
    cls_map = dict(zip(gt["molecule_id"], gt["class_label"]))
    subc_map = dict(zip(gt["molecule_id"], gt["subclass"]))
    neg_mids = {str(m) for m, g in test_df.groupby("molecule_id") if all(str(a).endswith("-") for a in g["adduct"].tolist())}

    u = pd.read_parquet(WORK_DIR / "clean502525_union_features.parquet")
    pc_u = pd.read_parquet(WORK_DIR / "clean502525_pc100m_unbiased.parquet")

    uniq_smis = list(dict.fromkeys(u["smiles"].tolist() + pc_u["smiles"].tolist()))
    smi_to_idx, mfs = {}, []
    with ProcessPoolExecutor(max_workers=14) as ex:
        for s, val in ex.map(_feat_v3_w, uniq_smis, chunksize=256):
            if val is not None:
                smi_to_idx[s] = len(mfs)
                mfs.append(val)
    print(f"[v2-eval] Featurized {len(mfs)}/{len(uniq_smis)} unique SMILES in {time.time()-t0:.1f}s", flush=True)

    dev = torch.device("cuda")
    ck = torch.load(WORK_DIR / "ckpts/mol2spec_v2/mol2spec_dualmode_v2_hires_ema.pt", map_location="cpu", weights_only=False)
    mkw = ck["model_kwargs"]
    net = Mol2SpecDualMode(**mkw).to(dev)
    net.load_state_dict(ck["state_dict"])
    net.eval()

    n_m = len(mfs)
    mol_h = torch.empty((n_m, mkw["d_model"]), dtype=torch.bfloat16, device=dev)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for st in range(0, n_m, 1024):
            ch = mfs[st : st + 1024]
            r2 = torch.from_numpy(np.stack([x[0] for x in ch])).to(dev)
            r3 = torch.from_numpy(np.stack([x[1] for x in ch])).to(dev)
            ap = torch.from_numpy(np.stack([x[2] for x in ch])).to(dev)
            mc = torch.from_numpy(np.stack([x[3] for x in ch])).to(dev)
            mf = expand_mol_feat_v3_torch(r2, r3, ap, mc)[0]
            mol_h[st : st + len(ch)] = net.mol_in(mf).to(torch.bfloat16)

    spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test_df.groupby("molecule_id", sort=False)}
    q_by_mid = {m: _build_q_v2(rows, mkw["frag_bins"], mkw["nl_bins"], mkw["bin_scale"]) for m, rows in spec_by_mid.items()}

    t1 = time.time()
    u["m2s_v2_frag"], u["m2s_v2_nl"], u["m2s_v2_comb"] = _score_v2(net, mol_h, smi_to_idx, u, q_by_mid, dev)
    pc_u["m2s_v2_frag"], pc_u["m2s_v2_nl"], pc_u["m2s_v2_comb"] = _score_v2(net, mol_h, smi_to_idx, pc_u, q_by_mid, dev)
    print(f"[v2-eval] Scored ALL {len(u)+len(pc_u)} candidates with Mol2Spec-v2 (0.05 Da) in {time.time()-t1:.1f}s!!", flush=True)

    u["m2s_v12_comb"] = 0.40 * u["m2s_comb"].fillna(0) + 0.60 * u["m2s_v2_comb"].fillna(0)
    u["m2s_v12_frag"] = 0.40 * u["m2s_frag"].fillna(0) + 0.60 * u["m2s_v2_frag"].fillna(0)
    pc_u["m2s_v12_comb"] = 0.40 * pc_u["m2s_comb"].fillna(0) + 0.60 * pc_u["m2s_v2_comb"].fillna(0)

    u.to_parquet(WORK_DIR / "clean502525_union_features.parquet", index=False)
    pc_u.to_parquet(WORK_DIR / "clean502525_pc100m_unbiased.parquet", index=False)

    # 1. Standalone Zero-Shot on Top-25
    u_top25 = u[u["sub_inv_rk"] > 0].copy()
    print("--- STANDALONE ZERO-SHOT (ALL 400 + NEG_ONLY 36) ---", flush=True)
    for col in ("m2s_comb", "m2s_v2_frag", "m2s_v2_nl", "m2s_v2_comb", "m2s_v12_comb"):
        lists = {str(m): g.sort_values(col, ascending=False)["ik14"].tolist()[:25] for m, g in u_top25.groupby("molecule_id", sort=False)}
        res, hits = _eval_lists(lists, gt_map, cls_map, subc_map, neg_mids)
        print(f"  {col:<14}: ALL={res['ALL']:.5f} | C2={res['C2']:.5f} | C3={res['C3']:.5f} | POS={res['POS']:.4f} | NEG(36)={res['NEG']:.4f}", flush=True)

    # 2. Unbiased PubChem 100M Recovery
    print("--- UNBIASED PUBCHEM 100M TOP-K RECOVERY ---", flush=True)
    for col in ("m2s_comb", "m2s_v2_comb", "m2s_v12_comb"):
        for k in (4, 8, 12):
            tk = pc_u.sort_values(col, ascending=False).groupby("molecule_id", sort=False).head(k)
            print(f"  [{col:<12}] Top-{k:<2}: {tk['is_gt'].sum():2d} GT ({tk.groupby('class_label')['is_gt'].sum().to_dict()}) | NEG={tk.loc[tk['is_neg']==1, 'is_gt'].sum()}", flush=True)

    # 3. Zero-Regression Phase H10 (v1+v2) vs Phase H9 (v1)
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

    for col in ("gl", "ice", "m2s_comb", "m2s_frag", "m2s_v2_comb", "m2s_v2_frag", "m2s_v12_comb", "m2s_v12_frag", "scr_v7_cos"):
        mu = df.groupby("molecule_id")[col].transform("mean")
        sd = df.groupby("molecule_id")[col].transform("std").fillna(1.0).replace(0.0, 1.0)
        df[f"{col}_z"] = ((df[col] - mu) / sd).fillna(0.0)

    pc_gl = json.loads((WORK_DIR / "pc100m_top8_gl_out.json").read_text())
    pc_ice = json.loads((WORK_DIR / "pc100m_top8_ice_out.json").read_text())
    pc_u["gl"] = [float(pc_gl[m][s]) if (m in pc_gl and pc_gl[m].get(s) is not None) else np.nan for m, s in zip(pc_u["molecule_id"], pc_u["smiles"])]
    pc_u["ice"] = [float(pc_ice[m][s]) if (m in pc_ice and pc_ice[m].get(s) is not None) else np.nan for m, s in zip(pc_u["molecule_id"], pc_u["smiles"])]

    base_lists = {str(m): g.sort_values("sub_rk")["ik14"].tolist()[:25] for m, g in u_top25.groupby("molecule_id", sort=False)}
    rb, _ = _eval_lists(base_lists, gt_map, cls_map, subc_map, neg_mids)

    print("--- PHASE H10 (v2 / v1+v2) vs PHASE H9 (v1) ZERO-REGRESSION ---", flush=True)
    for tag, c_col, f_col, pc_col in [
        ("H9  (v1 only)", "m2s_comb", "m2s_frag", "m2s_comb"),
        ("H10a (v2 0.05Da only)", "m2s_v2_comb", "m2s_v2_frag", "m2s_v2_comb"),
        ("H10b (v1+v2 ensemble)", "m2s_v12_comb", "m2s_v12_frag", "m2s_v12_comb"),
    ]:
        pc_top4 = pc_u.sort_values(pc_col, ascending=False).groupby("molecule_id", sort=False).head(4)
        pc_by_mid = {str(m): g for m, g in pc_top4.groupby("molecule_id", sort=False)}
        out_lists = {}; rk1 = {"C1": 0, "C2": 0, "C3": 0}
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
            max_gl = float(top25["gl"].max()) if has_gl else np.nan
            max_ice = float(top25["ice"].max()) if top25["ice"].notna().any() else np.nan
            max_m2s = float(top25[c_col].max()) if top25[c_col].notna().any() else np.nan
            fwd_z = (0.45*grp["gl_z"] + 0.30*grp["ice_z"] + 0.20*grp[f"{c_col}_z"] + 0.05*grp["scr_v7_cos_z"]) if has_gl else (0.65*grp[f"{c_col}_z"] + 0.25*grp[f"{f_col}_z"] + 0.10*grp["scr_v7_cos_z"])
            grp = grp.copy(); grp["res"] = grp["sub_inv_rk"] + (0.18 if has_gl else 0.30) * fwd_z - 0.15 * grp["is_outsider"]
            promo = None; pc_t = []
            if ms in pc_by_mid:
                for r in pc_by_mid[ms].itertuples(index=False):
                    if promo is None and has_gl and np.isfinite(r.gl) and np.isfinite(max_gl) and float(r.gl) > max_gl + 0.05 and ((not np.isfinite(max_ice)) or (np.isfinite(r.ice) and float(r.ice) > max_ice + 0.03)):
                        promo = r.ik14; continue
                    if promo is None and (not has_gl) and np.isfinite(getattr(r, pc_col)) and np.isfinite(max_m2s) and float(getattr(r, pc_col)) > max_m2s + 0.05:
                        promo = r.ik14; continue
                    pc_t.append(r.ik14)
            seen = {promo} if promo else set()
            rem = [r.ik14 for r in grp.sort_values("res", ascending=False, kind="mergesort").itertuples(index=False) if r.ik14 not in seen]
            head = [promo] if promo else []
            out_lists[ms] = (head + rem[:max(0, 25 - len(head) - 3)] + pc_t[:3])[:25]
            if out_lists[ms][0] != base_lists[ms][0]: rk1[cls_map[ms]] += 1
        res, hits = _eval_lists(out_lists, gt_map, cls_map, subc_map, neg_mids)
        print(f"  [{tag:<22}] ALL={res['ALL']:.5f} ({res['ALL']-rb['ALL']:+.5f}) | C1={res['C1']:.5f} | C2={res['C2']:.5f}(H={hits['C2']}) | C3={res['C3']:.5f}(H={hits['C3']}) | POS={res['POS']:.4f} | NEG={res['NEG']:.4f}(H={hits['NEG']}) | rk1={rk1}", flush=True)


if __name__ == "__main__":
    main()
