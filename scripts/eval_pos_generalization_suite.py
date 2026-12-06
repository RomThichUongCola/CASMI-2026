"""5-Tier Zero-Leak Generalization Benchmark for Pos-GLACIER (Positive Mode = 81.4% of CASMI-2026):
  - Evaluates single Pos-GLACIER checkpoints OR weighted ensembles on the 327 unseen Clean-Val Positive
    timsTOF molecules (using their EXACT 0.515 Top-25 candidates from clean502525_cand_features.parquet,
    so we measure BOTH standalone MRR/Hit@1 AND direct head-to-head vs 0.515 Base Rank 1..3!).
  - Tier 1: Overall Clean-Val Positive MRR@25, Hit@1, Hit@3, Hit@5 (vs 0.515 Base!)
  - Tier 2: Adduct Stratification ([M+H]+, [M+NH4]+, [M+Na]+, [M+K]+, [M-H2O+H]+)
  - Tier 3: Subclass Stratification (Class 1 vs Class 2 vs Class 3!)
  - Tier 4: Direct Surgical Simulation vs 0.515 Base (Margin-Gated Rank-1 Swap + Alpha Sweep!)
  - Tier 5: Margin Calibration (Δs < 0.03, 0.03-0.06, 0.06-0.10, >= 0.10 -> empirical Hit@1!)
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/workspace/c2c3_dev")
sys.path.insert(0, "/workspace/c2c3_dev/runtime")

from casmi.mol2spec import map_adduct_id, map_inst_id
from casmi.pos_glacier import (
    NegGLACIERNet,
    channel_mzs_pos_from_frag_mass,
    featurize_neg_glacier,
    spectral_entropy_sim,
)


def _feat_worker(smi: str):
    return smi, featurize_neg_glacier(smi)


def build_or_load_cache(cache_path: Path, n_workers: int = 12) -> dict:
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    gt = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/ground_truth.parquet")
    cf = pd.read_parquet("/workspace/c2c3_dev/clean502525_cand_features.parquet")
    test_df = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/test.parquet")

    cf["mid"] = cf["molecule_id"].astype(str)
    cf["ik"] = cf["ik14"].astype(str).str[:14]
    gt["mid"] = gt["molecule_id"].astype(str)
    gt["ik"] = gt["inchikey14"].astype(str).str[:14]
    gt_map = {r.mid: (r.ik, str(r.subclass)) for r in gt.itertuples(index=False)}

    pos_test = test_df[
        test_df["ionization_mode"].astype(str).str.lower().str.contains("pos")
        | test_df["adduct"].astype(str).str.endswith("+")
    ].copy()
    pos_test["mid"] = pos_test["molecule_id"].astype(str)
    spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in pos_test.groupby("mid", sort=False)}

    queries = []
    all_smis = set()
    for mid, sps in spec_by_mid.items():
        if mid not in gt_map:
            continue
        true_ik, subclass = gt_map[mid]
        sub = cf[cf["mid"] == mid].sort_values("sub_rk").head(25)
        cands = []
        has_gt = False
        for cr in sub.itertuples(index=False):
            smi = str(getattr(cr, "smiles", "") or "")
            ik = str(cr.ik)[:14]
            if not smi or smi == "nan":
                continue
            is_gt = (ik == true_ik)
            if is_gt:
                has_gt = True
            cands.append((smi, ik, int(cr.sub_rk), is_gt))
            all_smis.add(smi)
        if not has_gt or len(cands) < 2:
            continue
        sp_list = []
        for sp in sps:
            mzs = np.asarray(sp.ms2_mzs, dtype=np.float32)
            ints = np.asarray(sp.ms2_normalized_intensities, dtype=np.float32)
            if len(mzs) == 0:
                continue
            sp_list.append({
                "mzs": mzs,
                "ints": ints,
                "pmz": float(sp.precursor_mz),
                "adduct": str(sp.adduct),
                "inst": str(getattr(sp, "instrument_type", "timsTOF")),
                "ce": float(getattr(sp, "collision_energy_ev", 25.0) or 25.0),
            })
        if sp_list:
            queries.append({
                "mid": mid,
                "true_ik": true_ik,
                "subclass": subclass,
                "adduct_primary": sp_list[0]["adduct"],
                "specs": sp_list,
                "cands": cands,
            })

    print(f"[pos-bench] Featurizing {len(all_smis):,} unique candidate SMILES for {len(queries)} Positive queries...", flush=True)
    smi_to_feat = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for s, f in ex.map(_feat_worker, list(all_smis), chunksize=64):
            if f is not None:
                smi_to_feat[s] = f

    data = {"queries": queries, "smi_to_feat": smi_to_feat}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, cache_path)
    print(f"[pos-bench] Built cache ({len(queries)} queries, {len(smi_to_feat):,} mols) in {time.time()-t0:.1f}s -> {cache_path}", flush=True)
    return data


@torch.inference_mode()
def score_model(ckpt_path: Path, data: dict, dev: torch.device) -> dict[str, np.ndarray]:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    mk = dict(ck["model_kwargs"])
    mk["dropout"] = 0.0
    net = NegGLACIERNet(**mk).to(dev)
    net.load_state_dict(ck["state_dict"], strict=True)
    net.eval()
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    smi_to_feat = data["smi_to_feat"]
    valid_smis = list(smi_to_feat.keys())
    smi_to_idx = {s: i for i, s in enumerate(valid_smis)}

    # Pre-encode all unique candidate molecules once!
    enc_hf, enc_fv = [], []
    bs = 128
    for i0 in range(0, len(valid_smis), bs):
        batch_f = [smi_to_feat[s] for s in valid_smis[i0 : i0 + bs]]
        az = torch.from_numpy(np.stack([f["atom_z"] for f in batch_f])).to(dev)
        af = torch.from_numpy(np.stack([f["atom_feat"] for f in batch_f])).to(dev)
        bm = torch.from_numpy(np.stack([f["bond_mat"] for f in batch_f])).to(dev)
        na = torch.tensor([f["n_atoms"] for f in batch_f], dtype=torch.long, device=dev)
        fb = torch.from_numpy(np.stack([f["frag_bits"] for f in batch_f])).to(dev)
        fp = torch.from_numpy(np.stack([f["frag_phys"] for f in batch_f])).to(dev)
        nf = torch.tensor([f["n_frags"] for f in batch_f], dtype=torch.long, device=dev)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
            h_f, f_v = net.encode_graph_and_frags(az, af, bm, na, fb, fp, nf)
        enc_hf.append(h_f.float().cpu())
        enc_fv.append(f_v.cpu())
    all_hf = torch.cat(enc_hf, dim=0)
    all_fv = torch.cat(enc_fv, dim=0)

    # Score every (query, cand) pair by mean exact Spectral Entropy Similarity across query's spectra
    scores_by_mid: dict[str, np.ndarray] = {}
    for q in data["queries"]:
        cands = q["cands"]
        n_c = len(cands)
        c_scores = np.zeros(n_c, dtype=np.float32)
        c_cnt = np.zeros(n_c, dtype=np.float32)
        valid_c = [(ci, smi_to_idx[s], smi_to_feat[s]) for ci, (s, _, _, _) in enumerate(cands) if s in smi_to_idx]
        if not valid_c:
            scores_by_mid[q["mid"]] = c_scores
            continue
        idxs = [x[1] for x in valid_c]
        hf_b = all_hf[idxs].to(dev)
        fv_b = all_fv[idxs].to(dev)
        M = len(valid_c)

        for sp in q["specs"]:
            add_t = torch.full((M,), map_adduct_id(sp["adduct"]), dtype=torch.long, device=dev)
            inst_t = torch.full((M,), map_inst_id(sp["inst"]), dtype=torch.long, device=dev)
            ce_t = torch.full((M,), float(sp["ce"]), dtype=torch.float32, device=dev)
            pmz_t = torch.full((M,), float(sp["pmz"]), dtype=torch.float32, device=dev)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                pred_int = net.forward_from_frags(hf_b, fv_b, add_t, inst_t, ce_t, pmz_t).float().cpu().numpy()

            qmz, qint, qpmz, qadd = sp["mzs"], sp["ints"], sp["pmz"], sp["adduct"]
            for k_i, (ci, _, feat) in enumerate(valid_c):
                p_mz = channel_mzs_pos_from_frag_mass(
                    feat["frag_mass"], float(feat["prec_mass"]), qpmz, int(feat["n_frags"]), adduct=qadd
                )
                p_in = pred_int[k_i]
                ok = (p_mz > 35.0) & (p_in > 1e-4)
                sim = spectral_entropy_sim(qmz, qint, p_mz[ok], p_in[ok]) if ok.any() else 0.0
                c_scores[ci] += sim
                c_cnt[ci] += 1.0
        scores_by_mid[q["mid"]] = np.where(c_cnt > 0, c_scores / np.maximum(c_cnt, 1.0), 0.0)
    return scores_by_mid


def report_5_tiers(scores_by_mid: dict[str, np.ndarray], data: dict, label: str = "Pos-GLACIER"):
    queries = data["queries"]
    mrr_pg, h1_pg, h3_pg = [], [], []
    mrr_base, h1_base, h3_base = [], [], []
    by_add: dict[str, list] = {}
    by_cls: dict[str, list] = {}
    margins = []

    for q in queries:
        mid = q["mid"]
        sc = scores_by_mid[mid]
        cands = q["cands"]
        gt_idx = next(i for i, c in enumerate(cands) if c[3])
        # Base rank (already sorted by sub_rk)
        rk_b = gt_idx + 1
        mrr_base.append(1.0 / rk_b); h1_base.append(int(rk_b == 1)); h3_base.append(int(rk_b <= 3))

        # Pos-GLACIER standalone rank
        order = np.argsort(-sc)
        rk_p = int(np.where(order == gt_idx)[0][0]) + 1
        mrr_pg.append(1.0 / rk_p); h1_pg.append(int(rk_p == 1)); h3_pg.append(int(rk_p <= 3))

        by_add.setdefault(q["adduct_primary"], []).append((1.0 / rk_p, int(rk_p == 1), 1.0 / rk_b, int(rk_b == 1)))
        cls_k = "C1" if "c1" in q["subclass"] else ("C2" if "c2" in q["subclass"] else "C3")
        by_cls.setdefault(cls_k, []).append((1.0 / rk_p, int(rk_p == 1), 1.0 / rk_b, int(rk_b == 1)))

        if len(order) >= 2:
            ds = float(sc[order[0]] - sc[order[1]])
            margins.append((ds, int(order[0] == gt_idx)))

    print(f"\n==================== 5-TIER POSITIVE BENCHMARK [{label}] (N={len(queries)} unseen timsTOF mols) ====================", flush=True)
    print(f"  TIER 1 (Standalone vs 0.515 Base):", flush=True)
    print(f"    Pos-GLACIER: MRR={np.mean(mrr_pg):.4f} | H@1={100*np.mean(h1_pg):5.1f}% | H@3={100*np.mean(h3_pg):5.1f}%", flush=True)
    print(f"    0.515 Base : MRR={np.mean(mrr_base):.4f} | H@1={100*np.mean(h1_base):5.1f}% | H@3={100*np.mean(h3_base):5.1f}%", flush=True)

    print("  TIER 2 (Adduct Breakdown):", flush=True)
    for add, rows in sorted(by_add.items(), key=lambda x: -len(x[1])):
        arr = np.array(rows)
        print(f"    {add:12s} (n={len(rows):3d}): PG MRR={arr[:,0].mean():.4f} (H@1 {100*arr[:,1].mean():4.1f}%) | Base MRR={arr[:,2].mean():.4f} (H@1 {100*arr[:,3].mean():4.1f}%)", flush=True)

    print("  TIER 3 (Class Breakdown):", flush=True)
    for ck in ["C1", "C2", "C3"]:
        if ck in by_cls:
            arr = np.array(by_cls[ck])
            print(f"    {ck} (n={len(arr):3d}): PG MRR={arr[:,0].mean():.4f} (H@1 {100*arr[:,1].mean():4.1f}%) | Base MRR={arr[:,2].mean():.4f} (H@1 {100*arr[:,3].mean():4.1f}%)", flush=True)

    print("  TIER 4 (Surgical Blend: sub_inv_rk + alpha * z(PG) with Margin Gate on Rank-1):", flush=True)
    for alpha in [0.10, 0.20, 0.35, 0.50]:
        for mg in [0.00, 0.05, 0.10]:
            mrr_s, h1_s, n_sw = [], [], 0
            for q in queries:
                sc = scores_by_mid[q["mid"]]
                cands = q["cands"]
                gt_idx = next(i for i, c in enumerate(cands) if c[3])
                inv_rk = np.array([1.0 / max(c[2], 1) for c in cands], dtype=np.float32)
                sd = float(np.std(sc))
                z = (sc - float(np.mean(sc))) / (sd if sd > 1e-6 else 1.0)
                comb = inv_rk + alpha * z
                ord_c = np.argsort(-comb)
                if ord_c[0] != 0 and (float(sc[ord_c[0]]) - float(sc[0])) < mg:
                    # Keep base Rank 1 locked, rerank 2..25
                    rest = [i for i in ord_c if i != 0]
                    ord_c = np.array([0] + rest)
                if ord_c[0] != 0:
                    n_sw += 1
                rk = int(np.where(ord_c == gt_idx)[0][0]) + 1
                mrr_s.append(1.0 / rk); h1_s.append(int(rk == 1))
            d_mrr = np.mean(mrr_s) - np.mean(mrr_base)
            d_h1 = 100 * (np.mean(h1_s) - np.mean(h1_base))
            print(f"    alpha={alpha:.2f}, margin={mg:.2f}: MRR={np.mean(mrr_s):.4f} ({d_mrr:+.4f}) | H@1={100*np.mean(h1_s):5.1f}% ({d_h1:+4.1f}%) | rk1_swaps={n_sw:3d}", flush=True)

    print("  TIER 5 (Margin Calibration):", flush=True)
    for lo, hi, nm in [(0.0, 0.03, "<0.03"), (0.03, 0.06, "0.03-0.06"), (0.06, 0.10, "0.06-0.10"), (0.10, 9.0, ">=0.10")]:
        sub = [h for ds, h in margins if lo <= ds < hi]
        if sub:
            print(f"    Margin {nm:10s} (n={len(sub):3d}): Empirical H@1 = {100*np.mean(sub):5.1f}%", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--cache", default="/workspace/c2c3_dev/pos_gen_bench_cache.pt")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = build_or_load_cache(Path(args.cache))
    ws = args.weights if args.weights else [1.0 / len(args.ckpts)] * len(args.ckpts)
    ws = [w / sum(ws) for w in ws]

    ens_scores = None
    for cp, w in zip(args.ckpts, ws):
        sc_map = score_model(Path(cp), data, dev)
        if len(args.ckpts) == 1:
            report_5_tiers(sc_map, data, label=Path(cp).name)
            return
        if ens_scores is None:
            ens_scores = {m: w * v for m, v in sc_map.items()}
        else:
            for m, v in sc_map.items():
                ens_scores[m] = ens_scores[m] + w * v
    report_5_tiers(ens_scores, data, label=f"Ensemble({len(args.ckpts)})")


if __name__ == "__main__":
    main()
