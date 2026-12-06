"""Export 5-fold LGBMRanker (15ppm, 26 honest features) and linear weights for SpecGraphNet-v2."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi.chem import neutral_mass as calc_neutral_mass
from casmi.specgraphnet import MAX_PEAKS, MAX_SPECTRA, META_DIM, featurize_spectrum_compact

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_sgn_v2_ensemble as ev2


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
                    str(row["adduct"]), ev2._parse_ce(row["collision_energy_ev"]), str(row["ionization_mode"]),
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

    m2 = ev2._load_model(v2_dir / "specgraphnet_v2_fold0.pt")
    z2_tta, fp2_tta, ep2_tta, eb2_tta = ev2._encode_query_chunks(m2, chunks)
    del m2, chunks
    gc.collect()

    npz = np.load(v1_dir / "fold0_analysis_cache.npz")
    c_fp_pack, c_et, c_eb, c_valid = npz["c_fp_pack"], npz["c_et"], npz["c_eb"], npz["c_valid"]
    c_z_v2 = np.load(v2_dir / "fold0_v2_cand_z.npy")
    cand_df = pd.read_parquet(v1_dir / "fold0_cand_meta.parquet")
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

    valid_idx = np.flatnonzero(c_valid)
    valid_masses = c_mass[valid_idx]
    q_obs_mass_jit = q_obs_mass * (1.0 + np.random.default_rng(2026).normal(0.0, 3e-6, size=n_q))
    folds = np.arange(n_q) % 5

    def _get_win(q_masses: np.ndarray, ppm_tol: float) -> tuple[list[np.ndarray], list[int]]:
        win_loc, tp_l = [], []
        for qi in range(n_q):
            qm = q_masses[qi]
            locs = valid_idx[np.abs(valid_masses - qm) / qm * 1e6 <= ppm_tol]
            tp = -1
            for pi, li in enumerate(locs):
                if c_keys[li] == q_keys[qi]:
                    tp = pi
                    break
            win_loc.append(locs)
            tp_l.append(tp)
        return win_loc, tp_l

    wl_jit, tpl_jit = _get_win(q_obs_mass_jit, 15.0)
    qf6_jit, rich_jit, feat_names = ev2._build_features_single(
        wl_jit, q_obs_mass_jit, z2_tta, fp2_tta, ep2_tta, eb2_tta,
        c_z_v2, c_fp_pack, c_et, c_eb, c_mass, c_npcore, c_nsrc, c_coco, c_lotus, c_chebi, c_pubchem, c_coco_ann, c_form,
    )
    oof_lin_jit, w_lin = ev2._coord_search_mrr(qf6_jit, tpl_jit, folds)

    boosters_str: list[str] = []
    lgb_oof_jit = [np.zeros(len(r), dtype=np.float32) for r in rich_jit]
    blend_oof_jit = [np.zeros(len(r), dtype=np.float32) for r in rich_jit]
    for f_id in range(5):
        tr_idx = [i for i in range(n_q) if folds[i] != f_id and tpl_jit[i] >= 0 and len(rich_jit[i]) > 1]
        va_idx = [i for i in range(n_q) if folds[i] == f_id]
        X_tr = np.concatenate([rich_jit[i] for i in tr_idx], axis=0)
        y_tr_l, grp_tr = [], []
        for i in tr_idx:
            y_i = np.zeros(len(rich_jit[i]), dtype=np.int32)
            y_i[tpl_jit[i]] = 1
            y_tr_l.append(y_i)
            grp_tr.append(len(rich_jit[i]))
        dtrain = lgb.Dataset(X_tr, label=np.concatenate(y_tr_l), group=grp_tr)
        booster = lgb.train(
            {
                "objective": "lambdarank", "learning_rate": 0.05, "num_leaves": 7, "max_depth": 3,
                "min_data_in_leaf": 40, "bagging_fraction": 0.8, "bagging_freq": 1,
                "feature_fraction": 0.8, "seed": 42 + f_id, "verbose": -1,
            },
            dtrain, num_boost_round=80,
        )
        boosters_str.append(booster.model_to_string())
        for qi in va_idx:
            if len(rich_jit[qi]) == 0:
                continue
            sc_lgb = booster.predict(rich_jit[qi]).astype(np.float32)
            lgb_oof_jit[qi] = sc_lgb
            s1 = (sc_lgb - sc_lgb.mean()) / max(float(sc_lgb.std()), 1e-6)
            s2 = (oof_lin_jit[qi] - oof_lin_jit[qi].mean()) / max(float(oof_lin_jit[qi].std()), 1e-6)
            blend_oof_jit[qi] = (0.5 * s1 + 0.5 * s2).astype(np.float32)

    # Also verify on observed_15ppm using the exported boosters + w_lin
    wl_obs, tpl_obs = _get_win(q_obs_mass, 15.0)
    qf6_obs, rich_obs, _ = ev2._build_features_single(
        wl_obs, q_obs_mass, z2_tta, fp2_tta, ep2_tta, eb2_tta,
        c_z_v2, c_fp_pack, c_et, c_eb, c_mass, c_npcore, c_nsrc, c_coco, c_lotus, c_chebi, c_pubchem, c_coco_ann, c_form,
    )
    loaded_boosters = [lgb.Booster(model_str=s) for s in boosters_str]
    obs_lgb, obs_lin, obs_blend = [], [], []
    for qi in range(n_q):
        if len(rich_obs[qi]) == 0:
            obs_lgb.append(np.zeros(0, dtype=np.float32))
            obs_lin.append(np.zeros(0, dtype=np.float32))
            obs_blend.append(np.zeros(0, dtype=np.float32))
            continue
        sc_l = np.mean([b.predict(rich_obs[qi]) for b in loaded_boosters], axis=0).astype(np.float32)
        sc_w = (qf6_obs[qi] @ w_lin).astype(np.float32)
        obs_lgb.append(sc_l)
        obs_lin.append(sc_w)
        s1 = (sc_l - sc_l.mean()) / max(float(sc_l.std()), 1e-6)
        s2 = (sc_w - sc_w.mean()) / max(float(sc_w.std()), 1e-6)
        obs_blend.append((0.5 * s1 + 0.5 * s2).astype(np.float32))

    payload: dict[str, Any] = {
        "feature_names": feat_names,
        "linear_weights": [round(float(x), 4) for x in w_lin],
        "boosters": boosters_str,
        "cv_metrics": {
            "jittered_15ppm_oof": {
                "linear": ev2._eval_scores(oof_lin_jit, tpl_jit),
                "lgb": ev2._eval_scores(lgb_oof_jit, tpl_jit),
                "blend": ev2._eval_scores(blend_oof_jit, tpl_jit),
            },
            "observed_15ppm_5fold_mean": {
                "linear": ev2._eval_scores(obs_lin, tpl_obs),
                "lgb": ev2._eval_scores(obs_lgb, tpl_obs),
                "blend": ev2._eval_scores(obs_blend, tpl_obs),
            },
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = v2_dir / "sgn_v2_lgb_ranker.json"
    out_p.write_text(json.dumps(payload))
    print(f"[export] Wrote {out_p} ({out_p.stat().st_size / 1e3:.1f} KB) in {payload['elapsed_sec']}s")
    print("[export] w_lin:", payload["linear_weights"])
    print("[export] cv_metrics:", json.dumps(payload["cv_metrics"], indent=2))


if __name__ == "__main__":
    main()
