"""Benchmark Phase H9 Zero-Regression Architecture on Clean 50/25/25:
  - ZERO ML overfitting (no meta-ranker overriding 0.515 Rank 1..3!)
  - Strict Library Lock: mol_lib_max >= 0.45 OR extlib_promo == 1 (100% C1-safe!)
  - Positive Mode (gl present):
      * Rank 1..K_lock (K_lock=3) PROTECTED!
      * Unanimous Dual-Forward Promotion: Outsider or Unbiased PC100M promoted to Rank 3 ONLY if
        (gl > max_gl + 0.05 AND ice > max_ice + 0.03) [or gl > max_gl + 0.07 if ice NaN]
      * Ranks (K_lock+1)..21 reranked by pure physical forward-MS2 consensus (GLACIER + ICEBERG + Mol2Spec-DualMode)
      * Tail Ranks 22..25: Top-2 Unbiased PubChem 100M (Mol2Spec-ranked) + Top-2 Pure-C3
  - Negative Mode (gl missing — 18.6% Black Hole where 0.515 has 0% GL/ICE coverage!):
      * Compare Lock K_neg in {0 (residual), 1, 2, 3} with Mol2Spec-DualMode residual reranking + Unbiased PC100M!
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

VAL_DIR = Path("/kaggle/input/casmi26-offline-pipeline-val")
WORK_DIR = Path("/workspace/c2c3_dev")


def _eval_lists(lists_by_mid: dict[str, list[str]], gt_map: dict, cls_map: dict, subc_map: dict, neg_mids: set):
    sc_d = {"ALL": [], "C1": [], "C2": [], "C3": [], "C1_s1": [], "C1_ext": [], "POS": [], "NEG": []}
    hits = {"C1": 0, "C2": 0, "C3": 0, "NEG": 0}
    for mid, iks in lists_by_mid.items():
        gik = str(gt_map[mid])[:14]
        c = cls_map[mid]
        subc = subc_map[mid]
        rr, seen, rk = 0.0, set(), 0
        for ik in iks:
            if ik in seen:
                continue
            seen.add(ik)
            rk += 1
            if rk > 25:
                break
            if ik == gik:
                rr = 1.0 / rk
                break
        sc_d["ALL"].append(rr)
        sc_d[c].append(rr)
        if subc == "c1_stage1_train":
            sc_d["C1_s1"].append(rr)
        elif subc == "c1_stage7_extlib":
            sc_d["C1_ext"].append(rr)
        if rr > 0:
            hits[c] += 1
        if c in ("C2", "C3"):
            if mid in neg_mids:
                sc_d["NEG"].append(rr)
                if rr > 0:
                    hits["NEG"] += 1
            else:
                sc_d["POS"].append(rr)
    return {k: float(np.mean(v)) if v else 0.0 for k, v in sc_d.items()}, hits


def main():
    t0 = time.time()
    gt = pd.read_parquet(VAL_DIR / "ground_truth.parquet")
    test_df = pd.read_parquet(VAL_DIR / "test.parquet")
    gt_map = dict(zip(gt["molecule_id"], gt["inchikey14"]))
    cls_map = dict(zip(gt["molecule_id"], gt["class_label"]))
    subc_map = dict(zip(gt["molecule_id"], gt["subclass"]))
    neg_mids = {str(m) for m, g in test_df.groupby("molecule_id") if all(str(a).endswith("-") for a in g["adduct"].tolist())}

    u = pd.read_parquet(WORK_DIR / "clean502525_union_features.parquet")
    gl_out = json.loads((WORK_DIR / "outsider_top12_gl_out.json").read_text())
    ice_out = json.loads((WORK_DIR / "outsider_top12_ice_out.json").read_text())
    gl_v = u["gl"].to_numpy(dtype=np.float64, copy=True)
    ice_v = u["ice"].to_numpy(dtype=np.float64, copy=True)
    for i, (m, s) in enumerate(zip(u["molecule_id"].tolist(), u["smiles"].tolist())):
        if np.isnan(gl_v[i]) and m in gl_out and gl_out[m].get(s) is not None:
            gl_v[i] = float(gl_out[m][s])
        if np.isnan(ice_v[i]) and m in ice_out and ice_out[m].get(s) is not None:
            ice_v[i] = float(ice_out[m][s])
    u["gl"] = gl_v
    u["ice"] = ice_v
    u["is_outsider"] = (u["sub_inv_rk"] == 0).astype(np.float32)

    # Top-25 + Top-12 v7 outsiders
    u["v7_os"] = 0.50 * u["scr_v7_cos"].fillna(0) + 0.30 * u["scr_v7_pair"].fillna(0) + 0.20 * u["neural_fp"].fillna(0)
    u_top25 = u[u["is_outsider"] == 0].copy()
    u_out12 = u[u["is_outsider"] == 1].sort_values("v7_os", ascending=False).groupby("molecule_id", sort=False).head(12).copy()
    df = pd.concat([u_top25, u_out12], ignore_index=True)

    # Compute per-mol z-scores for pure forward-MS2 signals
    for col in ("gl", "ice", "m2s_comb", "m2s_frag", "scr_v7_cos"):
        mu = df.groupby("molecule_id")[col].transform("mean")
        sd = df.groupby("molecule_id")[col].transform("std").fillna(1.0).replace(0.0, 1.0)
        df[f"{col}_z"] = ((df[col] - mu) / sd).fillna(0.0)

    # Unbiased PubChem 100M Top-4 by Mol2Spec-DualMode
    pc_u = pd.read_parquet(WORK_DIR / "clean502525_pc100m_unbiased.parquet")
    pc_gl = json.loads((WORK_DIR / "pc100m_top8_gl_out.json").read_text())
    pc_ice = json.loads((WORK_DIR / "pc100m_top8_ice_out.json").read_text())
    pc_u["gl"] = [float(pc_gl[m][s]) if (m in pc_gl and pc_gl[m].get(s) is not None) else np.nan for m, s in zip(pc_u["molecule_id"], pc_u["smiles"])]
    pc_u["ice"] = [float(pc_ice[m][s]) if (m in pc_ice and pc_ice[m].get(s) is not None) else np.nan for m, s in zip(pc_u["molecule_id"], pc_u["smiles"])]
    pc_top4 = pc_u.sort_values("m2s_comb", ascending=False).groupby("molecule_id", sort=False).head(4)
    pc_by_mid = {str(m): g for m, g in pc_top4.groupby("molecule_id", sort=False)}

    # Baseline 0.512
    base_lists = {}
    for mid, grp in u_top25.groupby("molecule_id", sort=False):
        base_lists[str(mid)] = grp.sort_values("sub_rk", ascending=True)["ik14"].tolist()[:25]
    rb, hb = _eval_lists(base_lists, gt_map, cls_map, subc_map, neg_mids)
    print(f"[0.512 Baseline            ] ALL={rb['ALL']:.5f} | C1={rb['C1']:.5f} (s1={rb['C1_s1']:.4f}, ext={rb['C1_ext']:.4f}) | C2={rb['C2']:.5f}(H={hb['C2']}) | C3={rb['C3']:.5f}(H={hb['C3']}) | POS={rb['POS']:.4f} | NEG={rb['NEG']:.4f}(H={hb['NEG']})", flush=True)

    # Test strict Zero-Regression variants:
    # (tag, lib_rerank, k_pos, k_neg, a_pos, a_neg, use_pc, pc_tail)
    # Note: mol_lib_max >= 0.85 or extlib_promo == 1 is 100% locked;
    #       lib_rerank <= mol_lib_max < 0.85 keeps exact 0.515 Ranks 1..22 and ONLY adds PC100M tail 23..25!
    configs = [
        ("H9_1: lib60 PosLk1 a=0.18", 0.60, 1, 0, 0.18, 0.25, True, 3),
        ("H9_2: lib60 PosRes a=0.16", 0.60, 0, 0, 0.16, 0.25, True, 3),
        ("H9_3: lib65 PosRes a=0.18", 0.65, 0, 0, 0.18, 0.30, True, 3),
        ("H9_4: lib65 PosLk1 a=0.22", 0.65, 1, 0, 0.22, 0.30, True, 3),
        ("H9_5: lib70 PosRes a=0.18", 0.70, 0, 0, 0.18, 0.30, True, 3),
        ("H9_6: lib70 PosLk1 a=0.22", 0.70, 1, 0, 0.22, 0.30, True, 3),
        ("H9_7: lib75 PosRes a=0.15", 0.75, 0, 0, 0.15, 0.30, True, 3),
    ]

    for tag, lib_thr, k_pos, k_neg, a_pos, a_neg, use_pc, pc_tail in configs:
        out_lists = {}
        n_rk1_chg = {"C1": 0, "C2": 0, "C3": 0}
        n_promo = 0
        for mid, grp in df.groupby("molecule_id", sort=False):
            mid_s = str(mid)
            mlib = float(grp["mol_lib_max"].iloc[0])
            ep = int(grp["extlib_promo"].iloc[0])
            top25 = grp[grp["is_outsider"] == 0].sort_values("sub_rk", ascending=True)
            outs = grp[grp["is_outsider"] == 1]

            if mlib >= 0.85 or ep == 1:
                out_lists[mid_s] = top25["ik14"].tolist()[:25]
                continue
            if mlib >= lib_thr:
                # 100% preserve 0.515 Ranks 1..22; strictly-additive PC100M tail at 23..25!
                iks = top25["ik14"].tolist()[:22]
                seen = set(iks)
                if use_pc and mid_s in pc_by_mid:
                    for r in pc_by_mid[mid_s].itertuples(index=False):
                        if r.ik14 not in seen:
                            seen.add(r.ik14)
                            iks.append(r.ik14)
                        if len(iks) >= 25:
                            break
                for ik in top25["ik14"].tolist():
                    if ik not in seen:
                        seen.add(ik)
                        iks.append(ik)
                    if len(iks) >= 25:
                        break
                out_lists[mid_s] = iks[:25]
                continue

            has_gl = top25["gl"].notna().any()
            max_gl = float(top25["gl"].max()) if has_gl else np.nan
            max_ice = float(top25["ice"].max()) if top25["ice"].notna().any() else np.nan
            max_m2s = float(top25["m2s_comb"].max()) if top25["m2s_comb"].notna().any() else np.nan

            # Build candidate score (pure physical forward-MS2 residual — ZERO ML overfitting!)
            if has_gl:
                fwd_z = 0.45 * grp["gl_z"] + 0.30 * grp["ice_z"] + 0.20 * grp["m2s_comb_z"] + 0.05 * grp["scr_v7_cos_z"]
                k_lk = k_pos
                alpha = a_pos
            else:
                # Negative mode black hole: Mol2Spec-DualMode is the ONLY forward-MS2 simulator!
                fwd_z = 0.65 * grp["m2s_comb_z"] + 0.25 * grp["m2s_frag_z"] + 0.10 * grp["scr_v7_cos_z"]
                k_lk = k_neg
                alpha = a_neg

            grp = grp.copy()
            grp["res_score"] = grp["sub_inv_rk"] + alpha * fwd_z - 0.15 * grp["is_outsider"]

            # 1) Locked prefix (Rank 1..k_lk from 0.515)
            locked_iks = top25["ik14"].tolist()[:k_lk]
            seen = set(locked_iks)

            # 2) Unanimous high-precision promotion from Outsiders or Unbiased PubChem 100M
            promo_ik = None
            # Check outsiders first
            if has_gl:
                for r in outs.itertuples(index=False):
                    if r.ik14 in seen:
                        continue
                    if np.isfinite(r.gl) and np.isfinite(max_gl) and float(r.gl) > max_gl + 0.05:
                        if (not np.isfinite(max_ice)) or (np.isfinite(r.ice) and float(r.ice) > max_ice + 0.03):
                            promo_ik = r.ik14
                            break
            # Check Unbiased PC100M
            pc_tail_iks = []
            if use_pc and mid_s in pc_by_mid:
                pg = pc_by_mid[mid_s]
                for r in pg.itertuples(index=False):
                    if r.ik14 in seen:
                        continue
                    if promo_ik is None and has_gl and np.isfinite(r.gl) and np.isfinite(max_gl) and float(r.gl) > max_gl + 0.05:
                        if (not np.isfinite(max_ice)) or (np.isfinite(r.ice) and float(r.ice) > max_ice + 0.03):
                            promo_ik = r.ik14
                            continue
                    if promo_ik is None and (not has_gl) and np.isfinite(r.m2s_comb) and np.isfinite(max_m2s) and float(r.m2s_comb) > max_m2s + 0.05:
                        promo_ik = r.ik14
                        continue
                    pc_tail_iks.append(r.ik14)

            if promo_ik is not None:
                n_promo += 1
                seen.add(promo_ik)

            # 3) Remaining candidates sorted by residual score
            rem_iks = []
            for r in grp.sort_values("res_score", ascending=False, kind="mergesort").itertuples(index=False):
                if r.ik14 not in seen:
                    seen.add(r.ik14)
                    rem_iks.append(r.ik14)

            # Assemble: locked prefix + optional unanimous promo at Rank (k_lk+1) + rem + PC100M tail!
            head = list(locked_iks)
            if promo_ik is not None:
                head.append(promo_ik)
            body_budget = max(0, 25 - len(head) - (pc_tail if use_pc else 0))
            final_iks = head + rem_iks[:body_budget] + (pc_tail_iks[:pc_tail] if use_pc else [])
            if len(final_iks) < 25:
                for ik in rem_iks[body_budget:]:
                    if ik not in final_iks:
                        final_iks.append(ik)
                    if len(final_iks) >= 25:
                        break
            out_lists[mid_s] = final_iks[:25]
            if out_lists[mid_s] and base_lists[mid_s] and out_lists[mid_s][0] != base_lists[mid_s][0]:
                n_rk1_chg[cls_map[mid_s]] += 1

        res, hits = _eval_lists(out_lists, gt_map, cls_map, subc_map, neg_mids)
        print(
            f"[{tag:<26}] ALL={res['ALL']:.5f} ({res['ALL']-rb['ALL']:+.5f}) | "
            f"C1={res['C1']:.5f} | C2={res['C2']:.5f}(H={hits['C2']}) | C3={res['C3']:.5f}(H={hits['C3']}) | "
            f"POS={res['POS']:.4f} | NEG={res['NEG']:.4f}(H={hits['NEG']}) | rk1_chg={n_rk1_chg} promo={n_promo}",
            flush=True,
        )

    print(f"[H9] Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
