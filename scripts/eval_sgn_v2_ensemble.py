"""Leak-free Fold-0 benchmark: SpecGraphNet-v2 + v1+v2 ensemble + TTA + LGBMRanker (10ppm & 15ppm)."""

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
            idx = np.flatnonzero(q_svalid.any(axis=1))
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
    z_avg = z_avg / np.maximum(np.linalg.norm(z_avg, axis=1, keepdims=True), 1e-8)
    return z_avg, fp_sum / counts, el_sum / counts, eb_sum / counts


def _load_model(ckpt_path: Path) -> SpecGraphNet:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = SpecGraphNet()
    model.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()}, strict=True)
    model.eval()
    return model


def _build_features_single(
    win_loc: list[np.ndarray],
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
    extra_model: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    base_names = [
        "cos_sim", "fp_soft_tan", "elem_score",
        "z_cos", "cos_minus_max", "z_fp", "fp_minus_max", "z_elem", "elem_minus_max", "rank_pct_cos",
        "is_np_core", "log1p_nsrc_notrain", "in_coconut", "in_lotus", "in_chebi_lmsd", "in_pubchemlite", "coco_ann_lvl",
        "neg_abs_ppm_div10", "ppm_minus_min", "log1p_win_size",
        "fgrp_mean_cos", "fgrp_max_cos", "cos_minus_fgrp_max", "fgrp_mean_elem", "fgrp_max_nsrc", "log1p_fgrp_size",
    ]
    feat_names = base_names + (["v1_cos", "v2_cos", "v1_fp", "v2_fp"] if extra_model is not None else [])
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
        w_fp_bin = np.unpackbits(c_fp_pack[loc], axis=-1).astype(np.float32)
        fp_sum_c = w_fp_bin.sum(axis=1)

        if extra_model is None:
            s_cos = (c_z[loc].astype(np.float32) @ z_spec[qi]).astype(np.float32)
            iw = w_fp_bin @ fp_prob[qi]
            s_fp = (iw / (fp_sum_c + fp_prob[qi].sum() - iw + 1e-6)).astype(np.float32)
            s_el = (-np.mean(np.abs(c_et[loc] - elem_p[qi]), axis=1) - 0.5 * np.mean(np.abs(c_eb[loc] - elem_b[qi]), axis=1)).astype(np.float32)
        else:
            z1, fp1, ep1, eb1, cz1 = extra_model
            v1_cos = (cz1[loc].astype(np.float32) @ z1[qi]).astype(np.float32)
            v2_cos = (c_z[loc].astype(np.float32) @ z_spec[qi]).astype(np.float32)
            iw1 = w_fp_bin @ fp1[qi]
            v1_fp = (iw1 / (fp_sum_c + fp1[qi].sum() - iw1 + 1e-6)).astype(np.float32)
            iw2 = w_fp_bin @ fp_prob[qi]
            v2_fp = (iw2 / (fp_sum_c + fp_prob[qi].sum() - iw2 + 1e-6)).astype(np.float32)
            el1 = (-np.mean(np.abs(c_et[loc] - ep1[qi]), axis=1) - 0.5 * np.mean(np.abs(c_eb[loc] - eb1[qi]), axis=1)).astype(np.float32)
            el2 = (-np.mean(np.abs(c_et[loc] - elem_p[qi]), axis=1) - 0.5 * np.mean(np.abs(c_eb[loc] - elem_b[qi]), axis=1)).astype(np.float32)
            s_cos = 0.5 * (v1_cos + v2_cos)
            s_fp = 0.5 * (v1_fp + v2_fp)
            s_el = 0.5 * (el1 + el2)

        abs_ppm = (np.abs(c_mass[loc] - query_masses[qi]) / query_masses[qi] * 1e6).astype(np.float32)
        neg_ppm = -abs_ppm / 10.0
        qf6_list.append(np.stack([s_cos, s_fp, s_el, c_npcore[loc], c_nsrc[loc], neg_ppm], axis=1).astype(np.float32))

        def _z(x: np.ndarray) -> np.ndarray:
            std = float(np.std(x))
            return ((x - float(np.mean(x))) / (std if std > 1e-6 else 1.0)).astype(np.float32)

        rank_pct_cos = (np.argsort(np.argsort(s_cos)) / max(1, m - 1)).astype(np.float32) if m > 1 else np.ones(1, dtype=np.float32)
        ppm_minus_min = (abs_ppm - float(np.min(abs_ppm))).astype(np.float32)
        log_win = np.full(m, np.log1p(m), dtype=np.float32)

        _, inv, counts = np.unique(c_formula[loc], return_inverse=True, return_counts=True)
        n_f = len(counts)
        f_mean_cos = np.bincount(inv, weights=s_cos, minlength=n_f) / counts
        f_mean_el = np.bincount(inv, weights=s_el, minlength=n_f) / counts
        f_max_cos = np.full(n_f, -1e9, dtype=np.float32)
        f_max_nsrc = np.full(n_f, -1e9, dtype=np.float32)
        np.maximum.at(f_max_cos, inv, s_cos)
        np.maximum.at(f_max_nsrc, inv, c_nsrc[loc])

        cols = [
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
        ]
        if extra_model is not None:
            cols.extend([v1_cos, v2_cos, v1_fp, v2_fp])
        rich_list.append(np.stack(cols, axis=1).astype(np.float32))
    return qf6_list, rich_list, feat_names


def _eval_lgb_blend(rich_list: list[np.ndarray], qf6_oof: list[np.ndarray], tp_l: list[int], folds: np.ndarray, feat_names: list[str]) -> dict[str, Any]:
    n_q = len(rich_list)
    lgb_oof = [np.zeros(len(r), dtype=np.float32) for r in rich_list]
    blend_oof = [np.zeros(len(r), dtype=np.float32) for r in rich_list]
    gain_acc = np.zeros(len(feat_names), dtype=np.float64)
    for f_id in range(5):
        tr_idx = [i for i in range(n_q) if folds[i] != f_id and tp_l[i] >= 0 and len(rich_list[i]) > 1]
        va_idx = [i for i in range(n_q) if folds[i] == f_id]
        X_tr = np.concatenate([rich_list[i] for i in tr_idx], axis=0)
        y_tr_l, grp_tr = [], []
        for i in tr_idx:
            y_i = np.zeros(len(rich_list[i]), dtype=np.int32)
            y_i[tp_l[i]] = 1
            y_tr_l.append(y_i)
            grp_tr.append(len(rich_list[i]))
        dtrain = lgb.Dataset(X_tr, label=np.concatenate(y_tr_l), group=grp_tr)
        booster = lgb.train(
            {
                "objective": "lambdarank", "learning_rate": 0.05, "num_leaves": 7, "max_depth": 3,
                "min_data_in_leaf": 40, "bagging_fraction": 0.8, "bagging_freq": 1,
                "feature_fraction": 0.8, "seed": 42 + f_id, "verbose": -1,
            },
            dtrain, num_boost_round=80,
        )
        gain_acc += booster.feature_importance(importance_type="gain") / 5.0
        for qi in va_idx:
            if len(rich_list[qi]) == 0:
                continue
            sc_lgb = booster.predict(rich_list[qi]).astype(np.float32)
            lgb_oof[qi] = sc_lgb
            s1 = (sc_lgb - sc_lgb.mean()) / max(float(sc_lgb.std()), 1e-6)
            s2 = (qf6_oof[qi] - qf6_oof[qi].mean()) / max(float(qf6_oof[qi].std()), 1e-6)
            blend_oof[qi] = (0.5 * s1 + 0.5 * s2).astype(np.float32)
    top_imp = sorted(zip(feat_names, gain_acc.tolist()), key=lambda x: -x[1])[:10]
    return {
        "lgb": _eval_scores(lgb_oof, tp_l),
        "blend": _eval_scores(blend_oof, tp_l),
        "top_gain": [[k, round(v, 1)] for k, v in top_imp],
    }


def main() -> None:
    t0 = time.time()
    v1_dir = Path("artifacts/specgraphnet_v1")
    v2_dir = Path("artifacts/specgraphnet_v2")
    bench_dir = Path("artifacts/np_benchmark")

    mols_df = pd.read_parquet(bench_dir / "np_class2_strict_mols.parquet")
    mols_df = mols_df.loc[mols_df["fold_identity"] == 0].reset_index(drop=True)
    spec_meta = pd.read_parquet(
        bench_dir / "np_class2_strict_spectra.parquet",
        columns=["scorer_key", "ionization_mode", "adduct", "precursor_mz", "collision_energy_ev", "fold_identity"],
    )
    n_q = len(mols_df)
    q_keys = mols_df["scorer_key"].astype(str).tolist()
    q_true_mass = mols_df["mono_mass"].to_numpy(dtype=np.float64)
    spec_f0 = spec_meta.loc[spec_meta["fold_identity"] == 0]
    spec_groups = spec_f0.groupby("scorer_key")

    q_obs_mass = np.zeros(n_q, dtype=np.float64)
    chunks = [
        (
            np.zeros((n_q, MAX_SPECTRA, MAX_PEAKS, 2), dtype=np.float32),
            np.zeros((n_q, MAX_SPECTRA, META_DIM), dtype=np.float32),
            np.zeros((n_q, MAX_SPECTRA), dtype=np.int64),
            np.zeros((n_q, MAX_SPECTRA), dtype=np.int64),
            np.zeros((n_q, MAX_SPECTRA), dtype=bool),
        )
        for _ in range(4)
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
        chosen0: list[int] = []
        if len(pos_idx) > 0 and len(neg_idx) > 0:
            chosen0.extend([int(rng.choice(pos_idx)), int(rng.choice(neg_idx))])
            rest = np.setdiff1d(all_idx, np.array(chosen0))
            if len(rest) > 0:
                chosen0.extend(int(x) for x in rng.choice(rest, size=min(MAX_SPECTRA - 2, len(rest)), replace=False))
        else:
            chosen0.extend(int(x) for x in rng.choice(all_idx, size=min(MAX_SPECTRA, len(all_idx)), replace=False))
        chunk_lists = [chosen0[:MAX_SPECTRA]]
        if len(all_idx) > MAX_SPECTRA:
            rem = np.setdiff1d(all_idx, np.array(chosen0))
            rng.shuffle(rem)
            for ci in range(1, 4):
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
            mzs_col, its_col = tb["ms2_mzs"].to_pylist(), tb["ms2_normalized_intensities"].to_pylist()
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

    m1 = _load_model(v1_dir / "specgraphnet_v1_fold0.pt")
    z1_tta, fp1_tta, ep1_tta, eb1_tta = _encode_query_chunks(m1, chunks)
    del m1

    m2 = _load_model(v2_dir / "specgraphnet_v2_fold0.pt")
    z2_1, fp2_1, ep2_1, eb2_1 = _encode_query_chunks(m2, [chunks[0]])
    z2_tta, fp2_tta, ep2_tta, eb2_tta = _encode_query_chunks(m2, chunks)
    del chunks
    gc.collect()

    npz = np.load(v1_dir / "fold0_analysis_cache.npz")
    c_z_v1, c_fp_pack, c_et, c_eb, c_valid = npz["c_z"], npz["c_fp_pack"], npz["c_et"], npz["c_eb"], npz["c_valid"]
    cand_df = pd.read_parquet(v1_dir / "fold0_cand_meta.parquet")
    n_c = len(cand_df)

    v2_cz_path = v2_dir / "fold0_v2_cand_z.npy"
    if v2_cz_path.exists():
        c_z_v2 = np.load(v2_cz_path)
    else:
        print(f"[eval-v2] Encoding {n_c} candidates with SpecGraphNet-v2...", flush=True)
        c_z_v2 = np.zeros((n_c, 512), dtype=np.float16)
        cand_smiles = cand_df["smiles"].astype(str).tolist()
        with torch.no_grad():
            for st in range(0, n_c, 1024):
                ed = min(st + 1024, n_c)
                m = ed - st
                b_fp = np.zeros((m, 4096), dtype=np.uint8)
                b_md = np.zeros((m, 187), dtype=np.float16)
                for j, smi in enumerate(cand_smiles[st:ed]):
                    res = featurize_molecule_compact(smi)
                    if res is not None:
                        b_fp[j] = res["fp_count_u8"]
                        b_md[j] = res["maccs_desc_fp16"]
                t_mf, _ = expand_mol_feat_torch(torch.from_numpy(b_fp), torch.from_numpy(b_md))
                c_z_v2[st:ed] = m2.encode_molecules(t_mf).numpy().astype(np.float16)
        np.save(v2_cz_path, c_z_v2)
    del m2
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

    # Build mass windows on cached 20ppm candidates
    valid_idx = np.flatnonzero(c_valid)
    valid_masses = c_mass[valid_idx]
    q_obs_mass_jit = q_obs_mass * (1.0 + np.random.default_rng(2026).normal(0.0, 3e-6, size=n_q))
    folds = np.arange(n_q) % 5

    def _get_win(q_masses: np.ndarray, ppm_tol: float) -> tuple[list[np.ndarray], list[int]]:
        win_loc, tp_l = [], []
        for qi in range(n_q):
            qm = q_masses[qi]
            appm = np.abs(valid_masses - qm) / qm * 1e6
            locs = valid_idx[appm <= ppm_tol]
            tp = -1
            for pi, li in enumerate(locs):
                if c_keys[li] == q_keys[qi]:
                    tp = pi
                    break
            win_loc.append(locs)
            tp_l.append(tp)
        return win_loc, tp_l

    report: dict[str, Any] = {"n_queries": n_q, "n_cands_20ppm": n_c}
    for reg_name, qm_arr in (("observed_mass", q_obs_mass), ("jittered_3ppm_mass", q_obs_mass_jit)):
        reg_out: dict[str, Any] = {}
        for ppm_tol in (10.0, 15.0):
            tag = f"{int(ppm_tol)}ppm"
            wl, tpl = _get_win(qm_arr, ppm_tol)

            qf_v1_tta, _, _ = _build_features_single(
                wl, qm_arr, z1_tta, fp1_tta, ep1_tta, eb1_tta,
                c_z_v1, c_fp_pack, c_et, c_eb, c_mass, c_npcore, c_nsrc, c_coco, c_lotus, c_chebi, c_pubchem, c_coco_ann, c_form,
            )
            oof_v1_tta, _ = _coord_search_mrr(qf_v1_tta, tpl, folds)
            reg_out[f"{tag}_v1_tta_linear"] = _eval_scores(oof_v1_tta, tpl)

            qf_v2_1, _, _ = _build_features_single(
                wl, qm_arr, z2_1, fp2_1, ep2_1, eb2_1,
                c_z_v2, c_fp_pack, c_et, c_eb, c_mass, c_npcore, c_nsrc, c_coco, c_lotus, c_chebi, c_pubchem, c_coco_ann, c_form,
            )
            oof_v2_1, _ = _coord_search_mrr(qf_v2_1, tpl, folds)
            reg_out[f"{tag}_v2_single_linear"] = _eval_scores(oof_v2_1, tpl)

            qf_v2_tta, rich_v2_tta, fn_v2 = _build_features_single(
                wl, qm_arr, z2_tta, fp2_tta, ep2_tta, eb2_tta,
                c_z_v2, c_fp_pack, c_et, c_eb, c_mass, c_npcore, c_nsrc, c_coco, c_lotus, c_chebi, c_pubchem, c_coco_ann, c_form,
            )
            oof_v2_tta, _ = _coord_search_mrr(qf_v2_tta, tpl, folds)
            reg_out[f"{tag}_v2_tta_linear"] = _eval_scores(oof_v2_tta, tpl)
            reg_out[f"{tag}_v2_tta_rich"] = _eval_lgb_blend(rich_v2_tta, oof_v2_tta, tpl, folds, fn_v2)

            qf_ens, rich_ens, fn_ens = _build_features_single(
                wl, qm_arr, z2_tta, fp2_tta, ep2_tta, eb2_tta,
                c_z_v2, c_fp_pack, c_et, c_eb, c_mass, c_npcore, c_nsrc, c_coco, c_lotus, c_chebi, c_pubchem, c_coco_ann, c_form,
                extra_model=(z1_tta, fp1_tta, ep1_tta, eb1_tta, c_z_v1),
            )
            oof_ens, _ = _coord_search_mrr(qf_ens, tpl, folds)
            reg_out[f"{tag}_ens_v1_v2_tta_linear"] = _eval_scores(oof_ens, tpl)
            reg_out[f"{tag}_ens_v1_v2_tta_rich"] = _eval_lgb_blend(rich_ens, oof_ens, tpl, folds, fn_ens)
        report[reg_name] = reg_out

    report["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = v2_dir / "fold0_v2_ensemble_eval.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[eval-v2] Wrote {out_p} in {report['elapsed_sec']}s", flush=True)
    for reg_name in ("observed_mass", "jittered_3ppm_mass"):
        print(f"\n=== {reg_name} ===")
        for k, v in report[reg_name].items():
            print(f"  {k:28s}: {v}")


if __name__ == "__main__":
    main()
