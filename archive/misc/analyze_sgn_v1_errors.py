"""Comprehensive leak-free Fold-0 Class-2 error analysis & ablation study for SpecGraphNet-v1."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from casmi.chem import neutral_mass as calc_neutral_mass
from casmi.specgraphnet import (
    MAX_PEAKS,
    MAX_SPECTRA,
    META_DIM,
    SpecGraphNet,
    expand_mol_feat_torch,
    expand_peaks_torch,
    featurize_molecule_compact,
    featurize_spectrum_compact,
)


def _parse_ce(val: Any) -> float:
    if val is None:
        return -1.0
    if isinstance(val, (int, float, np.floating, np.integer)):
        v = float(val)
        return v if np.isfinite(v) and v > 0 else -1.0
    arr = np.asarray(val, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr) & (arr > 0)]
    return float(np.mean(arr)) if len(arr) > 0 else -1.0


def _eval_scores(win_scores: list[np.ndarray], true_pos: list[int], indices: list[int] | None = None) -> dict[str, float]:
    idx_list = list(range(len(win_scores))) if indices is None else indices
    n_q = max(1, len(idx_list))
    mrr25 = top1 = rec25 = cov = 0.0
    for qi in idx_list:
        tp = true_pos[qi]
        sc = win_scores[qi]
        if tp < 0 or len(sc) == 0:
            continue
        cov += 1.0
        rank = int(np.sum(sc > sc[tp])) + 1
        if rank == 1:
            top1 += 1.0
        if rank <= 25:
            rec25 += 1.0
            mrr25 += 1.0 / rank
    return {
        "n": len(idx_list),
        "cov": round(cov / n_q, 4),
        "mrr25": round(mrr25 / n_q, 4),
        "top1": round(top1 / n_q, 4),
        "rec25": round(rec25 / n_q, 4),
    }


def _coord_search_mrr(qf: list[np.ndarray], tp_l: list[int], folds: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    n_q = len(qf)
    oof = [np.zeros(len(f), dtype=np.float32) for f in qf]
    fw = []
    grid = [0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 1.0, 1.5, 2.0, 3.0]
    for f_id in range(5):
        tr_idx = [i for i in range(n_q) if folds[i] != f_id and tp_l[i] >= 0 and len(qf[i]) > 1]
        va_idx = [i for i in range(n_q) if folds[i] == f_id]
        w = np.array([1.0, 0.5, 0.1, 0.4, 0.4, 0.2], dtype=np.float32)
        best_m = _eval_scores([f @ w for f in qf], tp_l, tr_idx)["mrr25"]
        for _ in range(3):
            for d in range(6):
                for val in grid:
                    cand_w = w.copy()
                    cand_w[d] = val
                    m = _eval_scores([f @ cand_w for f in qf], tp_l, tr_idx)["mrr25"]
                    if m > best_m:
                        best_m = m
                        w = cand_w
        fw.append(w)
        for qi in va_idx:
            if len(qf[qi]) > 0:
                oof[qi] = qf[qi] @ w
    return oof, np.mean(fw, axis=0)


def _encode_query_chunks(model: SpecGraphNet, chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_q = chunks[0][0].shape[0]
    z_sum = np.zeros((n_q, 512), dtype=np.float32)
    fp_sum = np.zeros((n_q, 4096), dtype=np.float32)
    el_sum = np.zeros((n_q, 11), dtype=np.float32)
    eb_sum = np.zeros((n_q, 6), dtype=np.float32)
    counts = np.zeros(n_q, dtype=np.float32)
    with torch.no_grad():
        for q_mz_it, q_meta, q_add, q_plen, q_svalid in chunks:
            valid_q = q_svalid.any(axis=1)
            idx = np.flatnonzero(valid_q)
            if len(idx) == 0:
                continue
            for st in range(0, len(idx), 32):
                sl = idx[st : st + 32]
                t_p = expand_peaks_torch(
                    torch.from_numpy(q_mz_it[sl]),
                    torch.from_numpy(q_meta[sl]),
                    torch.from_numpy(q_plen[sl]),
                )
                out = model.encode_spectra(
                    t_p,
                    torch.from_numpy(q_meta[sl]),
                    torch.from_numpy(q_add[sl]),
                    torch.from_numpy(q_plen[sl]),
                    torch.from_numpy(q_svalid[sl]),
                )
                z_sum[sl] += out["z_spec"].numpy()
                fp_sum[sl] += torch.sigmoid(out["fp_logits"]).numpy()
                el_sum[sl] += out["elem_pred"].numpy()
                eb_sum[sl] += torch.sigmoid(out["elem_bin_logits"]).numpy()
                counts[sl] += 1.0
    counts = np.maximum(counts, 1.0)[:, None]
    z_avg = z_sum / counts
    norms = np.linalg.norm(z_avg, axis=1, keepdims=True)
    z_avg = z_avg / np.maximum(norms, 1e-8)
    return z_avg, fp_sum / counts, el_sum / counts, eb_sum / counts


def _build_rich_features(
    win_loc: list[np.ndarray],
    true_pos: list[int],
    query_masses: np.ndarray,
    z_spec: np.ndarray,
    fp_prob: np.ndarray,
    elem_p: np.ndarray,
    elem_b: np.ndarray,
    c_z: np.ndarray,
    c_fp_pack: np.ndarray,
    c_et: np.ndarray,
    c_eb: np.ndarray,
    c_mass: np.ndarray,
    c_npcore: np.ndarray,
    c_nsrc: np.ndarray,
    c_coco: np.ndarray,
    c_lotus: np.ndarray,
    c_chebi: np.ndarray,
    c_pubchem: np.ndarray,
    c_coco_ann: np.ndarray,
    c_formula: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    feat_names = [
        "cos_sim", "fp_soft_tan", "elem_score",
        "z_cos", "cos_minus_max", "z_fp", "fp_minus_max", "z_elem", "elem_minus_max", "rank_pct_cos",
        "is_np_core", "log1p_nsrc_notrain", "in_coconut", "in_lotus", "in_chebi_lmsd", "in_pubchemlite", "coco_ann_lvl",
        "neg_abs_ppm_div10", "ppm_minus_min", "log1p_win_size",
        "fgrp_mean_cos", "fgrp_max_cos", "cos_minus_fgrp_max", "fgrp_mean_elem", "fgrp_max_nsrc", "log1p_fgrp_size",
    ]
    n_q = len(win_loc)
    qf6_list: list[np.ndarray] = []
    rich_list: list[np.ndarray] = []
    for qi in range(n_q):
        loc = win_loc[qi]
        m = len(loc)
        if m == 0:
            qf6_list.append(np.zeros((0, 6), dtype=np.float32))
            rich_list.append(np.zeros((0, len(feat_names)), dtype=np.float32))
            continue
        s_cos = (c_z[loc].astype(np.float32) @ z_spec[qi]).astype(np.float32)
        w_fp_bin = np.unpackbits(c_fp_pack[loc], axis=-1).astype(np.float32)
        iw = w_fp_bin @ fp_prob[qi]
        s_fp = (iw / (w_fp_bin.sum(axis=1) + fp_prob[qi].sum() - iw + 1e-6)).astype(np.float32)
        s_el = (-np.mean(np.abs(c_et[loc] - elem_p[qi]), axis=1) - 0.5 * np.mean(np.abs(c_eb[loc] - elem_b[qi]), axis=1)).astype(np.float32)
        abs_ppm = (np.abs(c_mass[loc] - query_masses[qi]) / query_masses[qi] * 1e6).astype(np.float32)
        neg_ppm = -abs_ppm / 10.0

        qf6_list.append(np.stack([s_cos, s_fp, s_el, c_npcore[loc], c_nsrc[loc], neg_ppm], axis=1).astype(np.float32))

        def _z(x: np.ndarray) -> np.ndarray:
            std = float(np.std(x))
            return ((x - float(np.mean(x))) / (std if std > 1e-6 else 1.0)).astype(np.float32)

        order_cos = np.argsort(np.argsort(s_cos))
        rank_pct_cos = (order_cos / max(1, m - 1)).astype(np.float32) if m > 1 else np.ones(1, dtype=np.float32)
        ppm_minus_min = (abs_ppm - float(np.min(abs_ppm))).astype(np.float32)
        log_win = np.full(m, np.log1p(m), dtype=np.float32)

        forms = c_formula[loc]
        _, inv, counts = np.unique(forms, return_inverse=True, return_counts=True)
        n_f = len(counts)
        f_mean_cos = np.bincount(inv, weights=s_cos, minlength=n_f) / counts
        f_mean_el = np.bincount(inv, weights=s_el, minlength=n_f) / counts
        f_max_cos = np.full(n_f, -1e9, dtype=np.float32)
        f_max_nsrc = np.full(n_f, -1e9, dtype=np.float32)
        np.maximum.at(f_max_cos, inv, s_cos)
        np.maximum.at(f_max_nsrc, inv, c_nsrc[loc])

        rich = np.stack([
            s_cos, s_fp, s_el,
            _z(s_cos), s_cos - float(np.max(s_cos)),
            _z(s_fp), s_fp - float(np.max(s_fp)),
            _z(s_el), s_el - float(np.max(s_el)),
            rank_pct_cos,
            c_npcore[loc], c_nsrc[loc], c_coco[loc], c_lotus[loc], c_chebi[loc], c_pubchem[loc], c_coco_ann[loc],
            neg_ppm, ppm_minus_min, log_win,
            f_mean_cos[inv].astype(np.float32), f_max_cos[inv].astype(np.float32),
            (s_cos - f_max_cos[inv]).astype(np.float32), f_mean_el[inv].astype(np.float32),
            f_max_nsrc[inv].astype(np.float32), np.log1p(counts[inv]).astype(np.float32),
        ], axis=1).astype(np.float32)
        rich_list.append(rich)
    return qf6_list, rich_list, feat_names


def _eval_lgb_and_ridge(
    rich_list: list[np.ndarray],
    qf6_oof: list[np.ndarray],
    tp_l: list[int],
    folds: np.ndarray,
    feat_names: list[str],
) -> tuple[dict[str, Any], list[np.ndarray], list[np.ndarray]]:
    n_q = len(rich_list)
    lgb_oof = [np.zeros(len(r), dtype=np.float32) for r in rich_list]
    ridge_oof = [np.zeros(len(r), dtype=np.float32) for r in rich_list]
    blend_oof = [np.zeros(len(r), dtype=np.float32) for r in rich_list]
    gain_acc = np.zeros(len(feat_names), dtype=np.float64)

    for f_id in range(5):
        tr_idx = [i for i in range(n_q) if folds[i] != f_id and tp_l[i] >= 0 and len(rich_list[i]) > 1]
        va_idx = [i for i in range(n_q) if folds[i] == f_id]
        X_tr = np.concatenate([rich_list[i] for i in tr_idx], axis=0)
        y_tr_list = []
        grp_tr = []
        for i in tr_idx:
            y_i = np.zeros(len(rich_list[i]), dtype=np.int32)
            y_i[tp_l[i]] = 1
            y_tr_list.append(y_i)
            grp_tr.append(len(rich_list[i]))
        y_tr = np.concatenate(y_tr_list, axis=0)

        dtrain = lgb.Dataset(X_tr, label=y_tr, group=grp_tr)
        booster = lgb.train(
            {
                "objective": "lambdarank",
                "learning_rate": 0.05,
                "num_leaves": 7,
                "max_depth": 3,
                "min_data_in_leaf": 40,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "feature_fraction": 0.8,
                "seed": 42 + f_id,
                "verbose": -1,
            },
            dtrain,
            num_boost_round=80,
        )
        gain_acc += booster.feature_importance(importance_type="gain") / 5.0

        # Ridge regression on centered query features (rank-friendly linear baseline)
        X_mean = X_tr.mean(axis=0, keepdims=True)
        X_std = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
        Xn = (X_tr - X_mean) / X_std
        reg = 100.0 * np.eye(Xn.shape[1], dtype=np.float64)
        w_ridge = np.linalg.solve(Xn.T @ Xn + reg, Xn.T @ y_tr.astype(np.float64))

        for qi in va_idx:
            if len(rich_list[qi]) == 0:
                continue
            sc_lgb = booster.predict(rich_list[qi]).astype(np.float32)
            sc_rdg = (((rich_list[qi] - X_mean) / X_std) @ w_ridge).astype(np.float32)
            lgb_oof[qi] = sc_lgb
            ridge_oof[qi] = sc_rdg
            s1 = (sc_lgb - sc_lgb.mean()) / max(float(sc_lgb.std()), 1e-6)
            s2 = (qf6_oof[qi] - qf6_oof[qi].mean()) / max(float(qf6_oof[qi].std()), 1e-6)
            blend_oof[qi] = (0.5 * s1 + 0.5 * s2).astype(np.float32)

    top_imp = sorted(zip(feat_names, gain_acc.tolist()), key=lambda x: -x[1])[:12]
    res = {
        "lgb_ranker_cv": _eval_scores(lgb_oof, tp_l),
        "ridge_rich_cv": _eval_scores(ridge_oof, tp_l),
        "blend_50_50_cv": _eval_scores(blend_oof, tp_l),
        "top_lgb_gain": [[k, round(v, 2)] for k, v in top_imp],
    }
    return res, lgb_oof, blend_oof


def main() -> None:
    t0 = time.time()
    out_dir = Path("artifacts/specgraphnet_v1")
    ckpt_path = out_dir / "specgraphnet_v1_fold0.pt"
    bench_dir = Path("artifacts/np_benchmark")
    sp_path = Path("artifacts/np_superpool/np_superpool_v1.parquet")
    cache_npz = out_dir / "fold0_analysis_cache.npz"
    cache_meta = out_dir / "fold0_cand_meta.parquet"

    mols_df = pd.read_parquet(bench_dir / "np_class2_strict_mols.parquet")
    mols_df = mols_df.loc[mols_df["fold_identity"] == 0].reset_index(drop=True)
    spec_meta = pd.read_parquet(
        bench_dir / "np_class2_strict_spectra.parquet",
        columns=["scorer_key", "ionization_mode", "adduct", "precursor_mz", "collision_energy_ev", "fold_identity"],
    )
    n_q = len(mols_df)
    q_keys = mols_df["scorer_key"].astype(str).tolist()
    q_formulas = mols_df["formula"].astype(str).tolist()
    q_true_mass = mols_df["mono_mass"].to_numpy(dtype=np.float64)
    q_n_spectra = mols_df["n_spectra"].to_numpy(dtype=np.int32)
    q_mode_class = mols_df["mode_class"].astype(str).tolist()
    q_enveda_np = mols_df["is_enveda_np"].to_numpy(dtype=bool)

    spec_f0 = spec_meta.loc[spec_meta["fold_identity"] == 0]
    spec_groups = spec_f0.groupby("scorer_key")

    q_obs_mass = np.zeros(n_q, dtype=np.float64)
    n_tta_chunks = 4
    chunks = [
        (
            np.zeros((n_q, MAX_SPECTRA, MAX_PEAKS, 2), dtype=np.float32),
            np.zeros((n_q, MAX_SPECTRA, META_DIM), dtype=np.float32),
            np.zeros((n_q, MAX_SPECTRA), dtype=np.int64),
            np.zeros((n_q, MAX_SPECTRA), dtype=np.int64),
            np.zeros((n_q, MAX_SPECTRA), dtype=bool),
        )
        for _ in range(n_tta_chunks)
    ]

    rng = np.random.default_rng(42)
    row_to_targets: dict[int, list[tuple[int, int, int, float, float, str, float, str]]] = {}
    for qi, key in enumerate(q_keys):
        sub = spec_groups.get_group(key)
        nms = calc_neutral_mass(sub["precursor_mz"].to_numpy(dtype=np.float64), sub["adduct"].astype(str).tolist())
        nms = nms[np.isfinite(nms) & (nms > 0)]
        obs_m = float(np.median(nms)) if len(nms) > 0 else float(q_true_mass[qi])
        q_obs_mass[qi] = obs_m

        pos_idx = sub.index[sub["ionization_mode"].astype(str).str.lower().str.startswith("p")].to_numpy()
        neg_idx = sub.index[sub["ionization_mode"].astype(str).str.lower().str.startswith("n")].to_numpy()
        all_idx = sub.index.to_numpy()

        # Chunk 0: exact match to eval_specgraphnet_realistic.py
        chosen0: list[int] = []
        if len(pos_idx) > 0 and len(neg_idx) > 0:
            chosen0.append(int(rng.choice(pos_idx)))
            chosen0.append(int(rng.choice(neg_idx)))
            rest = np.setdiff1d(all_idx, np.array(chosen0))
            if len(rest) > 0:
                chosen0.extend(int(x) for x in rng.choice(rest, size=min(MAX_SPECTRA - 2, len(rest)), replace=False))
        else:
            chosen0.extend(int(x) for x in rng.choice(all_idx, size=min(MAX_SPECTRA, len(all_idx)), replace=False))

        chunk_lists = [chosen0[:MAX_SPECTRA]]
        if len(all_idx) > MAX_SPECTRA:
            rem = np.setdiff1d(all_idx, np.array(chosen0))
            rng.shuffle(rem)
            for ci in range(1, n_tta_chunks):
                sub_rem = rem[(ci - 1) * MAX_SPECTRA : ci * MAX_SPECTRA]
                if len(sub_rem) > 0:
                    chunk_lists.append(sub_rem.tolist())

        for ci, clist in enumerate(chunk_lists):
            for si, row_i in enumerate(clist):
                row = spec_meta.loc[row_i]
                row_to_targets.setdefault(int(row_i), []).append((
                    ci, qi, si, float(row["precursor_mz"]), obs_m,
                    str(row["adduct"]), _parse_ce(row["collision_energy_ev"]), str(row["ionization_mode"]),
                ))

    del spec_meta, spec_f0, mols_df, spec_groups
    gc.collect()

    pf = pq.ParquetFile(bench_dir / "np_class2_strict_spectra.parquet")
    offset = 0
    for rg_i in range(pf.num_row_groups):
        n_rg = pf.metadata.row_group(rg_i).num_rows
        hits = [r for r in range(offset, offset + n_rg) if r in row_to_targets]
        if hits:
            tb = pf.read_row_group(rg_i, columns=["ms2_mzs", "ms2_normalized_intensities"])
            mzs_col = tb["ms2_mzs"].to_pylist()
            its_col = tb["ms2_normalized_intensities"].to_pylist()
            for r in hits:
                loc_r = r - offset
                for ci, qi, si, prec, obs_m, add_s, ce_v, pol_s in row_to_targets[r]:
                    f = featurize_spectrum_compact(mzs_col[loc_r], its_col[loc_r], prec, obs_m, add_s, ce_ev=ce_v, polarity=pol_s)
                    chunks[ci][0][qi, si] = f["peaks_mz_it"]
                    chunks[ci][1][qi, si] = f["meta"]
                    chunks[ci][2][qi, si] = f["adduct_id"]
                    chunks[ci][3][qi, si] = f["peak_len"]
                    chunks[ci][4][qi, si] = True
            del tb, mzs_col, its_col
            gc.collect()
        offset += n_rg

    # Mean peak_len in chunk 0 per query
    q_mean_plen = np.array([
        float(chunks[0][3][qi, chunks[0][4][qi]].mean()) if chunks[0][4][qi].any() else 0.0
        for qi in range(n_q)
    ])

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = SpecGraphNet()
    model.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
    model.eval()
    del ckpt

    z_spec_1, fp_prob_1, elem_p_1, elem_b_1 = _encode_query_chunks(model, [chunks[0]])
    z_spec_tta, fp_prob_tta, elem_p_tta, elem_b_tta = _encode_query_chunks(model, chunks)
    del chunks
    gc.collect()
    print("[analyze] Encoded Fold-0 single & TTA queries", flush=True)

    sp = pd.read_parquet(
        sp_path,
        columns=[
            "scorer_key", "smiles", "formula", "exact_mass", "is_np_core",
            "in_coconut", "in_lotus", "in_chebi_lmsd", "in_pubchemlite",
            "coconut_annotation_level", "is_multicomponent",
        ],
    )
    sp_key_to_rows: dict[str, tuple[bool, float]] = {}
    q_key_set = set(q_keys)
    sub_match = sp.loc[sp["scorer_key"].astype(str).isin(q_key_set), ["scorer_key", "is_multicomponent", "exact_mass"]]
    for row in sub_match.itertuples(index=False):
        k = str(row.scorer_key)
        is_mc = bool(row.is_multicomponent)
        em = float(row.exact_mass)
        if k not in sp_key_to_rows or (sp_key_to_rows[k][0] and not is_mc):
            sp_key_to_rows[k] = (is_mc, em)

    sp = sp.loc[~sp["is_multicomponent"].astype(bool)].sort_values("exact_mass", kind="mergesort").reset_index(drop=True)
    sp_masses = sp["exact_mass"].to_numpy(dtype=np.float64)

    # Part 1: Missed-Window Forensics at 10 ppm
    missed_cats = {"absent_from_pool": 0, "multicomponent_only": 0, "in_10_to_15ppm": 0, "in_15_to_20ppm": 0, "gt_20ppm": 0}
    missed_samples = []
    win20_sp = []
    used_sp = set()
    for qi in range(n_q):
        qm = q_obs_mass[qi]
        tol20 = qm * 20e-6
        lo20 = int(np.searchsorted(sp_masses, qm - tol20, side="left"))
        hi20 = int(np.searchsorted(sp_masses, qm + tol20, side="right"))
        sl20 = np.arange(lo20, hi20, dtype=np.int64)
        win20_sp.append(sl20)
        used_sp.update(sl20.tolist())

        k = q_keys[qi]
        if k not in sp_key_to_rows:
            missed_cats["absent_from_pool"] += 1
            missed_samples.append({"qi": qi, "cat": "absent_from_pool", "obs_mass": round(qm, 5), "true_mass": round(float(q_true_mass[qi]), 5)})
        else:
            is_mc, em = sp_key_to_rows[k]
            ppm = abs(em - qm) / qm * 1e6
            if is_mc:
                missed_cats["multicomponent_only"] += 1
                missed_samples.append({"qi": qi, "cat": "multicomponent_only", "ppm": round(ppm, 2)})
            elif ppm > 10.0:
                if ppm <= 15.0:
                    cat = "in_10_to_15ppm"
                elif ppm <= 20.0:
                    cat = "in_15_to_20ppm"
                else:
                    cat = "gt_20ppm"
                missed_cats[cat] += 1
                missed_samples.append({"qi": qi, "cat": cat, "ppm": round(ppm, 2), "obs_mass": round(qm, 5), "true_mass": round(em, 5), "n_spec": int(q_n_spectra[qi])})

    unique_sp = sorted(used_sp)
    sp_to_loc = {s: l for l, s in enumerate(unique_sp)}
    cand_df = sp.iloc[unique_sp].reset_index(drop=True)
    del sp, sp_masses, used_sp, sub_match
    gc.collect()

    n_c = len(unique_sp)
    if cache_npz.exists() and cache_meta.exists() and len(pd.read_parquet(cache_meta, columns=["scorer_key"])) == n_c:
        print(f"[analyze] Loading cached candidate encodings ({n_c} cands)...", flush=True)
        npz = np.load(cache_npz)
        c_z, c_fp_pack, c_et, c_eb, c_valid = npz["c_z"], npz["c_fp_pack"], npz["c_et"], npz["c_eb"], npz["c_valid"]
        cand_df = pd.read_parquet(cache_meta)
        del model
    else:
        print(f"[analyze] Streaming featurize+encode for {n_c} (±20ppm) candidates...", flush=True)
        c_z = np.zeros((n_c, 512), dtype=np.float16)
        c_fp_pack = np.zeros((n_c, 512), dtype=np.uint8)
        c_et = np.zeros((n_c, 11), dtype=np.float32)
        c_eb = np.zeros((n_c, 6), dtype=np.float32)
        c_valid = np.zeros(n_c, dtype=bool)
        cand_smiles = cand_df["smiles"].astype(str).tolist()
        with torch.no_grad():
            for st in range(0, n_c, 1024):
                ed = min(st + 1024, n_c)
                m = ed - st
                b_fp = np.zeros((m, 4096), dtype=np.uint8)
                b_md = np.zeros((m, 187), dtype=np.float16)
                for j, smi in enumerate(cand_smiles[st:ed]):
                    res = featurize_molecule_compact(smi)
                    if res is None:
                        continue
                    c_valid[st + j] = True
                    b_fp[j] = res["fp_count_u8"]
                    b_md[j] = res["maccs_desc_fp16"]
                    c_fp_pack[st + j] = np.packbits((res["fp_count_u8"] > 0).astype(np.uint8), axis=-1)
                    c_et[st + j] = res["elem_target"]
                    c_eb[st + j] = res["elem_bin"]
                t_mf, _ = expand_mol_feat_torch(torch.from_numpy(b_fp), torch.from_numpy(b_md))
                c_z[st:ed] = model.encode_molecules(t_mf).numpy().astype(np.float16)
        del model
        np.savez(cache_npz, c_z=c_z, c_fp_pack=c_fp_pack, c_et=c_et, c_eb=c_eb, c_valid=c_valid)
        cand_df.to_parquet(cache_meta, index=False)
    gc.collect()

    c_keys = cand_df["scorer_key"].astype(str).to_numpy()
    c_form = cand_df["formula"].astype(str).to_numpy()
    c_mass = cand_df["exact_mass"].to_numpy(dtype=np.float64)
    c_npcore = cand_df["is_np_core"].to_numpy(dtype=np.float32)
    c_coco = cand_df["in_coconut"].to_numpy(dtype=np.float32)
    c_lotus = cand_df["in_lotus"].to_numpy(dtype=np.float32)
    c_chebi = cand_df["in_chebi_lmsd"].to_numpy(dtype=np.float32)
    c_pubchem = cand_df["in_pubchemlite"].to_numpy(dtype=np.float32)
    c_coco_ann = cand_df["coconut_annotation_level"].fillna(0).to_numpy(dtype=np.float32)
    c_nsrc = np.log1p(c_coco + c_lotus + c_chebi + c_pubchem).astype(np.float32)
    del cand_df
    gc.collect()

    q_obs_mass_jit = q_obs_mass * (1.0 + np.random.default_rng(2026).normal(0.0, 3e-6, size=n_q))
    folds = np.arange(n_q) % 5

    def _make_windows(q_masses: np.ndarray, ppm_tol: float) -> tuple[list[np.ndarray], list[int]]:
        win_loc, tp_l = [], []
        for qi in range(n_q):
            locs = np.array([sp_to_loc[i] for i in win20_sp[qi] if c_valid[sp_to_loc[i]]], dtype=np.int64)
            if len(locs) > 0 and ppm_tol < 20.0:
                appm = np.abs(c_mass[locs] - q_masses[qi]) / q_masses[qi] * 1e6
                locs = locs[appm <= ppm_tol]
            tp = -1
            for pi, li in enumerate(locs):
                if c_keys[li] == q_keys[qi]:
                    tp = pi
                    break
            win_loc.append(locs)
            tp_l.append(tp)
        return win_loc, tp_l

    def _run_regime(name: str, q_masses: np.ndarray) -> dict[str, Any]:
        reg_res: dict[str, Any] = {}
        w10, tp10 = _make_windows(q_masses, 10.0)
        qf6_1, rich_1, feat_names = _build_rich_features(
            w10, tp10, q_masses, z_spec_1, fp_prob_1, elem_p_1, elem_b_1,
            c_z, c_fp_pack, c_et, c_eb, c_mass, c_npcore, c_nsrc, c_coco, c_lotus, c_chebi, c_pubchem, c_coco_ann, c_form,
        )
        prior_sc = [0.5 * f[:, 3] + 0.5 * f[:, 4] + 0.2 * f[:, 5] for f in qf6_1]
        oof6_1, w6_1 = _coord_search_mrr(qf6_1, tp10, folds)
        reg_res["10ppm_honest_np_prior"] = _eval_scores(prior_sc, tp10)
        reg_res["10ppm_sgn_linear_6feat"] = _eval_scores(oof6_1, tp10)

        # TTA
        qf6_tta, _, _ = _build_rich_features(
            w10, tp10, q_masses, z_spec_tta, fp_prob_tta, elem_p_tta, elem_b_tta,
            c_z, c_fp_pack, c_et, c_eb, c_mass, c_npcore, c_nsrc, c_coco, c_lotus, c_chebi, c_pubchem, c_coco_ann, c_form,
        )
        oof6_tta, _ = _coord_search_mrr(qf6_tta, tp10, folds)
        reg_res["10ppm_sgn_linear_tta"] = _eval_scores(oof6_tta, tp10)

        # LightGBM & Ridge & 50/50 blend on 10ppm
        lgb_res, _, _ = _eval_lgb_and_ridge(rich_1, oof6_1, tp10, folds, feat_names)
        reg_res["10ppm_rich_models"] = lgb_res

        # Window width ablations: 15ppm, 20ppm
        for ppm_w in (15.0, 20.0):
            ww, tpw = _make_windows(q_masses, ppm_w)
            qfw, richw, _ = _build_rich_features(
                ww, tpw, q_masses, z_spec_1, fp_prob_1, elem_p_1, elem_b_1,
                c_z, c_fp_pack, c_et, c_eb, c_mass, c_npcore, c_nsrc, c_coco, c_lotus, c_chebi, c_pubchem, c_coco_ann, c_form,
            )
            oofw, _ = _coord_search_mrr(qfw, tpw, folds)
            lgb_w, _, _ = _eval_lgb_and_ridge(richw, oofw, tpw, folds, feat_names)
            reg_res[f"{int(ppm_w)}ppm_sgn_linear"] = _eval_scores(oofw, tpw)
            reg_res[f"{int(ppm_w)}ppm_rich_blend"] = lgb_w["blend_50_50_cv"]

        if name == "observed_mass":
            # Part 2: Top-1 Regression & Rescue Forensics
            cont = {"both_top1": 0, "prior_only_top1": 0, "sgn_only_top1": 0, "neither_top1": 0}
            reg_same_form = 0
            reg_tans = []
            reg_cos_diffs = []
            reg_nsrc_diffs = []
            reg_samples = []
            form_oracle_sc, form_oracle_tp = [], []
            sgn_form_top1 = prior_form_top1 = elem_form_top1 = 0
            n_cov = 0
            for qi in range(n_q):
                tp = tp10[qi]
                if tp < 0 or len(w10[qi]) == 0:
                    form_oracle_sc.append(np.zeros(0, dtype=np.float32))
                    form_oracle_tp.append(-1)
                    continue
                n_cov += 1
                p_top = int(np.argmax(prior_sc[qi]))
                s_top = int(np.argmax(oof6_1[qi]))
                e_top = int(np.argmax(qf6_1[qi][:, 2]))
                p_ok, s_ok = (p_top == tp), (s_top == tp)
                if p_ok and s_ok:
                    cont["both_top1"] += 1
                elif p_ok and not s_ok:
                    cont["prior_only_top1"] += 1
                    loc = w10[qi]
                    same_f = (c_form[loc[s_top]] == q_formulas[qi])
                    if same_f:
                        reg_same_form += 1
                    fp_true = np.unpackbits(c_fp_pack[loc[tp]]).astype(np.float32)
                    fp_pred = np.unpackbits(c_fp_pack[loc[s_top]]).astype(np.float32)
                    inter = float((fp_true * fp_pred).sum())
                    tan = inter / max(1e-6, float(fp_true.sum() + fp_pred.sum() - inter))
                    reg_tans.append(tan)
                    reg_cos_diffs.append(float(qf6_1[qi][s_top, 0] - qf6_1[qi][tp, 0]))
                    reg_nsrc_diffs.append(float(qf6_1[qi][s_top, 4] - qf6_1[qi][tp, 4]))
                    if len(reg_samples) < 10:
                        reg_samples.append({
                            "qi": qi, "true_form": q_formulas[qi], "pred_form": str(c_form[loc[s_top]]),
                            "same_form": same_f, "fp_tan": round(tan, 3), "win_size": int(len(loc)),
                            "true_cos": round(float(qf6_1[qi][tp, 0]), 3), "pred_cos": round(float(qf6_1[qi][s_top, 0]), 3),
                            "true_nsrc": round(float(qf6_1[qi][tp, 4]), 3), "pred_nsrc": round(float(qf6_1[qi][s_top, 4]), 3),
                        })
                elif s_ok and not p_ok:
                    cont["sgn_only_top1"] += 1
                else:
                    cont["neither_top1"] += 1

                if c_form[w10[qi][s_top]] == q_formulas[qi]:
                    sgn_form_top1 += 1
                if c_form[w10[qi][p_top]] == q_formulas[qi]:
                    prior_form_top1 += 1
                if c_form[w10[qi][e_top]] == q_formulas[qi]:
                    elem_form_top1 += 1

                f_mask = (c_form[w10[qi]] == q_formulas[qi])
                f_idx = np.flatnonzero(f_mask)
                f_tp = int(np.flatnonzero(f_idx == tp)[0]) if tp in f_idx else -1
                form_oracle_sc.append(oof6_1[qi][f_idx])
                form_oracle_tp.append(f_tp)

            n_reg = max(1, cont["prior_only_top1"])
            reg_res["part2_regression_forensics"] = {
                "contingency": cont,
                "regression_same_formula_rate": round(reg_same_form / n_reg, 4),
                "regression_mean_fp_tan": round(float(np.mean(reg_tans)), 4) if reg_tans else 0.0,
                "regression_mean_cos_diff_pred_minus_true": round(float(np.mean(reg_cos_diffs)), 4) if reg_cos_diffs else 0.0,
                "regression_mean_nsrc_diff_pred_minus_true": round(float(np.mean(reg_nsrc_diffs)), 4) if reg_nsrc_diffs else 0.0,
                "formula_top1_acc": {
                    "sgn_linear": round(sgn_form_top1 / max(1, n_cov), 4),
                    "prior_only": round(prior_form_top1 / max(1, n_cov), 4),
                    "elem_only": round(elem_form_top1 / max(1, n_cov), 4),
                },
                "formula_oracle_on_10ppm": _eval_scores(form_oracle_sc, form_oracle_tp),
                "sample_regressions": reg_samples,
            }

            # Part 3: Stratified Failure Breakdown
            strat: dict[str, dict[str, Any]] = {}
            strata_defs = {
                "mode_class": {mc: [i for i in range(n_q) if q_mode_class[i] == mc] for mc in sorted(set(q_mode_class))},
                "n_spectra": {
                    "1": [i for i in range(n_q) if q_n_spectra[i] == 1],
                    "2-3": [i for i in range(n_q) if 2 <= q_n_spectra[i] <= 3],
                    "4+": [i for i in range(n_q) if q_n_spectra[i] >= 4],
                },
                "mass_bin": {
                    "<300": [i for i in range(n_q) if q_true_mass[i] < 300],
                    "300-450": [i for i in range(n_q) if 300 <= q_true_mass[i] < 450],
                    "450-650": [i for i in range(n_q) if 450 <= q_true_mass[i] < 650],
                    ">=650": [i for i in range(n_q) if q_true_mass[i] >= 650],
                },
                "win_size": {
                    "1-10": [i for i in range(n_q) if 1 <= len(w10[i]) <= 10],
                    "11-50": [i for i in range(n_q) if 11 <= len(w10[i]) <= 50],
                    "51-150": [i for i in range(n_q) if 51 <= len(w10[i]) <= 150],
                    ">150": [i for i in range(n_q) if len(w10[i]) > 150],
                },
                "peak_len": {
                    "<10": [i for i in range(n_q) if q_mean_plen[i] < 10],
                    "10-30": [i for i in range(n_q) if 10 <= q_mean_plen[i] < 30],
                    ">=30": [i for i in range(n_q) if q_mean_plen[i] >= 30],
                },
                "is_enveda_np": {
                    "True": [i for i in range(n_q) if q_enveda_np[i]],
                    "False": [i for i in range(n_q) if not q_enveda_np[i]],
                },
            }
            for sname, groups in strata_defs.items():
                strat[sname] = {}
                for gname, idxs in groups.items():
                    if len(idxs) == 0:
                        continue
                    strat[sname][gname] = {
                        "prior": _eval_scores(prior_sc, tp10, idxs),
                        "sgn": _eval_scores(oof6_1, tp10, idxs),
                    }
            reg_res["part3_stratified"] = strat
        return reg_res

    report = {
        "n_queries": n_q,
        "unique_20ppm_cands": n_c,
        "part1_missed_10ppm_forensics": {"counts": missed_cats, "samples": missed_samples},
        "observed_mass": _run_regime("observed_mass", q_obs_mass),
        "jittered_3ppm_mass": _run_regime("jittered_3ppm_mass", q_obs_mass_jit),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = out_dir / "error_analysis.json"
    out_p.write_text(json.dumps(report, indent=2))
    print("[analyze] Wrote", out_p, "in", report["elapsed_sec"], "s", flush=True)
    for reg in ("observed_mass", "jittered_3ppm_mass"):
        r = report[reg]
        print(f"\n=== {reg} ===")
        for k in ("10ppm_honest_np_prior", "10ppm_sgn_linear_6feat", "10ppm_sgn_linear_tta", "15ppm_sgn_linear", "20ppm_sgn_linear"):
            print(f"  {k:24s}: {r[k]}")
        for k in ("lgb_ranker_cv", "ridge_rich_cv", "blend_50_50_cv"):
            print(f"  10ppm_{k:18s}: {r['10ppm_rich_models'][k]}")
        print(f"  15ppm_rich_blend        : {r['15ppm_rich_blend']}")
        print(f"  20ppm_rich_blend        : {r['20ppm_rich_blend']}")


if __name__ == "__main__":
    main()
