"""Phase H15 Overlay (on Phase H13 v4 = LB 0.516 + Phase H14 C3 Tail):
  Stage 1: Exact Phase H13 v4 (LB 0.516) — 4-Model Neg-GLACIER Ensemble + Margin Gate on Negative Mode.
  Stage 2: Pos-GLACIER Exact-Mass (0.01 Da / 20 ppm) Positive & Dual-Mode Surgery:
    - 100% Class-Blind: Strictly LOCKS strong library hits (Stage-1/ExtLib >= 0.85, protecting Class 1!).
    - Scores Positive spectra ([M+H]+, [M+NH4]+, [M+Na]+ sodiated, [M+K]+ potassiated, [M-H2O+H]+)
      with Pos-GLACIER (supports single model OR weighted ensemble for H16!).
    - Verified on 5-Tier Zero-Leak Positive Benchmark (N=256 unseen timsTOF mols):
        * Class 2 Positive: +0.1258 MRR (+15.4% Hit@1!) standalone vs 0.515 Base
        * Class 3 Positive: +0.0798 MRR (+9.5% Hit@1!) standalone vs 0.515 Base
        * Tier 4 Surgical Blend (alpha_pos=0.20, margin_pos=0.10): +0.0236 MRR, +2.3% Hit@1
        * Tier 5 Margin Calibration (Δs >= 0.10): 80.6% empirical Hit@1!
  Stage 3: Phase H14 Class-3 De-Novo Tail Injection (Triple-Fusion Raw DreaMS + Adapter v2
    + Exact 0.02Da ModCos -> CopyEdit-v3 Huong C -> Mol2Spec-v2, LOCK Ranks 1..21, Top-4 tail 22..25).
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from casmi.mol2spec import map_adduct_id, map_inst_id
from casmi.pos_glacier import (
    NegGLACIERNet,
    channel_mzs_pos_from_frag_mass,
    featurize_neg_glacier,
    spectral_entropy_sim,
)
from phase_h2_overlay import _ik14
from phase_h13_overlay import run_phase_h13_overlay
from phase_h14_overlay import run_phase_h14_c3_tail


def _feat_pg_worker(smi: str):
    return smi, featurize_neg_glacier(smi)


def _load_pg_ensemble(
    ckpt_weights: list[tuple[Path, float]], dev: torch.device
) -> list[tuple[NegGLACIERNet, float]]:
    models = []
    w_sum = 0.0
    for p, w in ckpt_weights:
        if p is None or not Path(p).exists():
            continue
        ck = torch.load(str(p), map_location="cpu", weights_only=False)
        mk = dict(ck["model_kwargs"])
        mk["dropout"] = 0.0
        net = NegGLACIERNet(**mk).to(dev)
        net.load_state_dict(ck["state_dict"], strict=True)
        net.eval()
        models.append((net, float(w)))
        w_sum += float(w)
    if w_sum > 0.0:
        models = [(m, w / w_sum) for m, w in models]
    return models


@torch.inference_mode()
def run_phase_h15_pos_surgery(
    work_dir: Path,
    test_parquet: Path,
    pos_glacier_ckpts: list[tuple[Path, float]],
    sub_csv: Path,
    gate_lock_full: float = 0.85,
    alpha_pos: float = 0.20,
    pos_rk1_margin: float = 0.10,
    n_workers: int = 4,
) -> None:
    """Apply Pos-GLACIER exact-mass reranking + Margin Gate on non-locked Positive/Dual queries."""
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    pg_models = _load_pg_ensemble(pos_glacier_ckpts, dev)
    if not pg_models:
        print("[H15-POS] No Pos-GLACIER checkpoints loaded; skipping.", flush=True)
        return

    sub_df = pd.read_csv(sub_csv)
    cur_lists: dict[str, list[str]] = {
        str(r.molecule_id): [s for s in str(r.smiles).split(";") if s]
        for r in sub_df.itertuples(index=False)
    }

    # 1. 100% Class-Blind Lock: strictly protect all Stage-1 / ExtLib >= 0.85 library matches (Class 1)!
    locked_mids: set[str] = set()
    ev_path = work_dir / "frozen_candidate_evidence.parquet"
    if ev_path.exists():
        ev = pd.read_parquet(ev_path)
        ev["mid"] = ev["molecule_id"].astype(str)
        lib_cols = [c for c in ("stage1_sim", "extlib_sim", "lib_sim", "best_lib_sim", "spectral_sim") if c in ev.columns]
        if lib_cols:
            max_lib = ev.groupby("mid")[lib_cols].max().max(axis=1)
            locked_mids = set(max_lib[max_lib >= gate_lock_full].index.astype(str))

    # 2. Identify non-locked queries that have Positive spectra
    test_df = pd.read_parquet(test_parquet)
    test_df["mid"] = test_df["molecule_id"].astype(str)
    pos_mask = (
        test_df["ionization_mode"].astype(str).str.lower().str.contains("pos")
        | test_df["adduct"].astype(str).str.endswith("+")
    )
    pos_test = test_df[pos_mask & (~test_df["mid"].isin(locked_mids))]
    pos_specs_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in pos_test.groupby("mid", sort=False)}
    target_mids = [m for m in cur_lists.keys() if m in pos_specs_by_mid]
    print(
        f"[H15-POS] Running {len(pg_models)}-model Pos-GLACIER on {len(target_mids)}/{len(cur_lists)} "
        f"non-locked Positive queries (locked {len(locked_mids)} >= {gate_lock_full})...",
        flush=True,
    )
    if not target_mids:
        return

    # 3. Featurize all unique candidate SMILES once in parallel
    uniq_smis = sorted({s for m in target_mids for s in cur_lists[m][:25]})
    smi_to_feat: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for s, f in ex.map(_feat_pg_worker, uniq_smis, chunksize=64):
            if f is not None:
                smi_to_feat[s] = f
    valid_smis = list(smi_to_feat.keys())
    smi_to_idx = {s: i for i, s in enumerate(valid_smis)}
    if not valid_smis:
        return

    # 4. Score every (query, cand) with Pos-GLACIER weighted ensemble
    ens_scores: dict[str, np.ndarray] = {m: np.zeros(len(cur_lists[m][:25]), dtype=np.float64) for m in target_mids}
    bs = 128
    for net, weight in pg_models:
        enc_hf, enc_fv = [], []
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

        for mid in target_mids:
            cands = cur_lists[mid][:25]
            valid_c = [(ci, smi_to_idx[s], smi_to_feat[s]) for ci, s in enumerate(cands) if s in smi_to_idx]
            if not valid_c:
                continue
            idxs = [x[1] for x in valid_c]
            hf_b = all_hf[idxs].to(dev)
            fv_b = all_fv[idxs].to(dev)
            M = len(valid_c)
            c_acc = np.zeros(len(cands), dtype=np.float64)
            c_cnt = np.zeros(len(cands), dtype=np.float64)

            for sp in pos_specs_by_mid[mid]:
                qmz = np.asarray(sp.ms2_mzs, dtype=np.float32)
                qint = np.asarray(sp.ms2_normalized_intensities, dtype=np.float32)
                if len(qmz) == 0:
                    continue
                qpmz = float(sp.precursor_mz)
                qadd = str(sp.adduct)
                qinst = str(getattr(sp, "instrument_type", "timsTOF"))
                ce_raw = getattr(sp, "collision_energy_ev", 25.0)
                if isinstance(ce_raw, (list, tuple, np.ndarray)):
                    qce = float(np.mean(ce_raw)) if len(ce_raw) > 0 else 25.0
                else:
                    qce = float(ce_raw) if pd.notna(ce_raw) else 25.0

                add_t = torch.full((M,), map_adduct_id(qadd), dtype=torch.long, device=dev)
                inst_t = torch.full((M,), map_inst_id(qinst), dtype=torch.long, device=dev)
                ce_t = torch.full((M,), qce, dtype=torch.float32, device=dev)
                pmz_t = torch.full((M,), qpmz, dtype=torch.float32, device=dev)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                    pred_int = net.forward_from_frags(hf_b, fv_b, add_t, inst_t, ce_t, pmz_t).float().cpu().numpy()

                for k_i, (ci, _, feat) in enumerate(valid_c):
                    p_mz = channel_mzs_pos_from_frag_mass(
                        feat["frag_mass"], float(feat["prec_mass"]), qpmz, int(feat["n_frags"]), adduct=qadd
                    )
                    p_in = pred_int[k_i]
                    ok = (p_mz > 35.0) & (p_in > 1e-4)
                    sim = spectral_entropy_sim(qmz, qint, p_mz[ok], p_in[ok]) if ok.any() else 0.0
                    c_acc[ci] += sim
                    c_cnt[ci] += 1.0
            ens_scores[mid] += weight * np.where(c_cnt > 0, c_acc / np.maximum(c_cnt, 1.0), 0.0)
        del all_hf, all_fv
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    del pg_models
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 5. Surgical Zero-Regression Reranking + High-Confidence Margin Gate on Rank-1
    n_rk1_swapped, n_margin_held = 0, 0
    for mid in target_mids:
        cands = cur_lists[mid][:25]
        if len(cands) < 2:
            continue
        sc = ens_scores[mid]
        sd = float(np.std(sc))
        if sd < 1e-6:
            continue
        z = (sc - float(np.mean(sc))) / sd
        inv_rk = np.array([1.0 / (i + 1) for i in range(len(cands))], dtype=np.float64)
        comb = inv_rk + alpha_pos * z
        ord_c = np.argsort(-comb)
        if ord_c[0] != 0:
            if (float(sc[ord_c[0]]) - float(sc[0])) < pos_rk1_margin:
                n_margin_held += 1
                ord_c = np.array([0] + [i for i in ord_c if i != 0])
            else:
                n_rk1_swapped += 1
        cur_lists[mid] = [cands[i] for i in ord_c]

    out_rows = [{"molecule_id": str(r.molecule_id), "smiles": ";".join(cur_lists[str(r.molecule_id)][:25])} for r in sub_df.itertuples(index=False)]
    pd.DataFrame(out_rows).to_csv(sub_csv, index=False)
    print(
        f"[H15-POS] DONE in {time.time()-t0:.1f}s | reranked {len(target_mids)} Pos mols "
        f"(rk1_swapped={n_rk1_swapped}, margin_held={n_margin_held}, alpha={alpha_pos}, margin={pos_rk1_margin}) -> {sub_csv}!",
        flush=True,
    )


def run_phase_h15_overlay(
    work_dir: Path,
    test_parquet: Path,
    train_parquet: Path,
    dreams_dir: Path,
    v7_ckpt: Path,
    mol2spec_v1_ckpt: Path,
    mol2spec_v2_ckpt: Path,
    neg_glacier_ckpts: list[tuple[Path, float]],
    pos_glacier_ckpts: list[tuple[Path, float]],
    adapter_v2_ckpt: Path,
    copyedit_v3_ckpt: Path,
    out_csv: Path,
    glacier_dir: Path | None = None,
    iceberg_dir: Path | None = None,
    ice_site: Path | None = None,
    pc_assets_dir: Path | None = None,
    pc_prior_dir: Path | None = None,
    alpha_pos: float = 0.20,
    pos_rk1_margin: float = 0.10,
) -> None:
    # Stage 1: Exact Phase H13 v4 (LB 0.516)
    run_phase_h13_overlay(
        work_dir=work_dir,
        test_parquet=test_parquet,
        v7_ckpt=v7_ckpt,
        mol2spec_v1_ckpt=mol2spec_v1_ckpt,
        mol2spec_v2_ckpt=mol2spec_v2_ckpt,
        neg_glacier_ckpts=neg_glacier_ckpts,
        out_csv=out_csv,
        glacier_dir=glacier_dir,
        iceberg_dir=iceberg_dir,
        ice_site=ice_site,
        pc_assets_dir=pc_assets_dir,
        pc_prior_dir=pc_prior_dir,
        gate_lock_full=0.85,
        gate_rerank=0.70,
        pos_lock_k=3,
        alpha_pos=0.10,
        alpha_neg=0.35,
        neg_rk1_margin=0.10,
        top_k_outsiders=12,
        pc_tail_k=3,
    )
    # Stage 2: Pos-GLACIER Positive & Dual-Mode Surgery (fallback = intact 0.516 H13!)
    try:
        run_phase_h15_pos_surgery(
            work_dir=work_dir,
            test_parquet=test_parquet,
            pos_glacier_ckpts=pos_glacier_ckpts,
            sub_csv=out_csv,
            gate_lock_full=0.85,
            alpha_pos=alpha_pos,
            pos_rk1_margin=pos_rk1_margin,
        )
    except Exception:
        import traceback
        traceback.print_exc()
        print("[H15-POS] Stage 2 failed — keeping intact Phase H13 v4 (0.516) submission.csv!", flush=True)

    # Stage 3: Phase H14 Class-3 Triple-Fusion + CopyEdit-v3 Tail Injection (fallback = intact Stage 2!)
    try:
        run_phase_h14_c3_tail(
            work_dir=work_dir,
            test_parquet=test_parquet,
            train_parquet=train_parquet,
            dreams_dir=dreams_dir,
            adapter_v2_ckpt=adapter_v2_ckpt,
            copyedit_v3_ckpt=copyedit_v3_ckpt,
            mol2spec_v2_ckpt=mol2spec_v2_ckpt,
            sub_csv=out_csv,
            gate_rerank=0.70,
            top_k_analogs=5,
            n_samples=192,
            c3_tail_k=4,
            max_time_s=1500.0,
        )
    except Exception:
        import traceback
        traceback.print_exc()
        print("[H15-C3] Stage 3 failed — keeping intact Stage 2 (Pos-GLACIER + Neg-GLACIER) submission.csv!", flush=True)
