"""Diagnose 58797854 (0.505 -> 0.467) and evaluate SpecGraphNet-v2 on Enveda timsTOF under rank-locked overlays."""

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

from casmi.chem import neutral_mass as calc_neutral_mass
from casmi.specgraphnet import MAX_PEAKS, MAX_SPECTRA, META_DIM, featurize_spectrum_compact

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_sgn_v2_ensemble as ev2


def _eval_subset(scores: list[np.ndarray], tp_l: list[int], idxs: list[int]) -> dict[str, float]:
    return ev2._eval_scores(scores, tp_l, idxs)


def _eval_lgb_with_oof(
    rich_list: list[np.ndarray],
    qf6_oof: list[np.ndarray],
    tp_l: list[int],
    folds: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    n_q = len(rich_list)
    lgb_oof = [np.zeros(len(r), dtype=np.float32) for r in rich_list]
    blend_oof = [np.zeros(len(r), dtype=np.float32) for r in rich_list]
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
        for qi in va_idx:
            if len(rich_list[qi]) == 0:
                continue
            sc_lgb = booster.predict(rich_list[qi]).astype(np.float32)
            lgb_oof[qi] = sc_lgb
            s1 = (sc_lgb - sc_lgb.mean()) / max(float(sc_lgb.std()), 1e-6)
            s2 = (qf6_oof[qi] - qf6_oof[qi].mean()) / max(float(qf6_oof[qi].std()), 1e-6)
            blend_oof[qi] = (0.5 * s1 + 0.5 * s2).astype(np.float32)
    return lgb_oof, blend_oof


def _simulate_locked_overlay(
    base_scores: list[np.ndarray],
    new_scores: list[np.ndarray],
    tp_l: list[int],
    lock_n: int,
    inject_floor_rank: int,
) -> tuple[list[np.ndarray], dict[str, int]]:
    """Simulate rank-locked overlay on top of base_scores top-25 list."""
    out_scores: list[np.ndarray] = []
    stats = {"n_cov": 0, "rescued_from_outside_top25": 0, "improved_rank": 0, "worsened_rank": 0}
    for base_sc, new_sc, tp in zip(base_scores, new_scores, tp_l):
        m = len(base_sc)
        if m == 0:
            out_scores.append(base_sc)
            continue
        base_ord = np.argsort(-base_sc, kind="mergesort")
        top25 = base_ord[:25].tolist()
        locked = top25[:lock_n]
        locked_set = set(locked)

        # Base ranks 1..25 for candidates in top25; rerank tail [lock_n:25] + inject pool top-10 at >= inject_floor_rank
        new_top10 = np.argsort(-new_sc, kind="mergesort")[:10].tolist()
        cand_items: list[tuple[float, int]] = []
        tail = [idx for idx in top25[lock_n:] if idx not in locked_set]
        seen = set(locked)
        seen.update(tail)

        sub_sc = new_sc[top25]
        mu = float(np.mean(sub_sc))
        sd = max(float(np.std(sub_sc)), 1e-3)

        for r_off, idx in enumerate(tail):
            r_1 = lock_n + r_off + 1
            z = (float(new_sc[idx]) - mu) / sd
            cand_items.append((-1.5 * np.log(r_1) + 0.8 * z, idx))

        for p_r, idx in enumerate(new_top10):
            if idx in seen:
                continue
            seen.add(idx)
            z = (float(new_sc[idx]) - mu) / sd
            eff_r = max(inject_floor_rank, lock_n + 1) + p_r
            cand_items.append((-1.5 * np.log(eff_r) + 0.8 * z, idx))

        cand_items.sort(key=lambda t: t[0], reverse=True)
        final_25 = locked + [t[1] for t in cand_items[: max(0, 25 - lock_n)]]

        synth = np.full(m, -1e9, dtype=np.float32)
        for rank_i, idx in enumerate(final_25):
            synth[idx] = float(25 - rank_i)
        out_scores.append(synth)

        if tp >= 0:
            stats["n_cov"] += 1
            old_rank = top25.index(tp) + 1 if tp in top25 else 999
            new_rank = final_25.index(tp) + 1 if tp in final_25 else 999
            if old_rank == 999 and new_rank <= 25:
                stats["rescued_from_outside_top25"] += 1
            elif new_rank < old_rank:
                stats["improved_rank"] += 1
            elif new_rank > old_rank:
                stats["worsened_rank"] += 1
    return out_scores, stats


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
    q_enveda = mols_df["is_enveda_np"].to_numpy(dtype=bool)
    idx_all = list(range(n_q))
    idx_env = [i for i in range(n_q) if q_enveda[i]]
    idx_non = [i for i in range(n_q) if not q_enveda[i]]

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

    m1 = ev2._load_model(v1_dir / "specgraphnet_v1_fold0.pt")
    z1_1, fp1_1, ep1_1, eb1_1 = ev2._encode_query_chunks(m1, [chunks[0]])
    z1_tta, fp1_tta, ep1_tta, eb1_tta = ev2._encode_query_chunks(m1, chunks)
    del m1

    m2 = ev2._load_model(v2_dir / "specgraphnet_v2_fold0.pt")
    z2_tta, fp2_tta, ep2_tta, eb2_tta = ev2._encode_query_chunks(m2, chunks)
    del m2, chunks
    gc.collect()

    npz = np.load(v1_dir / "fold0_analysis_cache.npz")
    c_z_v1, c_fp_pack, c_et, c_eb, c_valid = npz["c_z"], npz["c_fp_pack"], npz["c_et"], npz["c_eb"], npz["c_valid"]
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

    report: dict[str, Any] = {"n_all": len(idx_all), "n_enveda": len(idx_env), "n_non_enveda": len(idx_non)}
    for reg_name, qm_arr, ppm_tol in (
        ("observed_10ppm", q_obs_mass, 10.0),
        ("observed_15ppm", q_obs_mass, 15.0),
        ("jittered_15ppm", q_obs_mass_jit, 15.0),
    ):
        wl, tpl = _get_win(qm_arr, ppm_tol)
        qf_v1, _, _ = ev2._build_features_single(
            wl, qm_arr, z1_1, fp1_1, ep1_1, eb1_1,
            c_z_v1, c_fp_pack, c_et, c_eb, c_mass, c_npcore, c_nsrc, c_coco, c_lotus, c_chebi, c_pubchem, c_coco_ann, c_form,
        )
        prior_sc = [0.5 * f[:, 3] + 0.5 * f[:, 4] + 0.2 * f[:, 5] for f in qf_v1]
        oof_v1, _ = ev2._coord_search_mrr(qf_v1, tpl, folds)

        qf_v2, rich_v2, _ = ev2._build_features_single(
            wl, qm_arr, z2_tta, fp2_tta, ep2_tta, eb2_tta,
            c_z_v2, c_fp_pack, c_et, c_eb, c_mass, c_npcore, c_nsrc, c_coco, c_lotus, c_chebi, c_pubchem, c_coco_ann, c_form,
        )
        oof_v2_lin, _ = ev2._coord_search_mrr(qf_v2, tpl, folds)
        v2_lgb, v2_blend = _eval_lgb_with_oof(rich_v2, oof_v2_lin, tpl, folds)

        qf_ens, rich_ens, _ = ev2._build_features_single(
            wl, qm_arr, z2_tta, fp2_tta, ep2_tta, eb2_tta,
            c_z_v2, c_fp_pack, c_et, c_eb, c_mass, c_npcore, c_nsrc, c_coco, c_lotus, c_chebi, c_pubchem, c_coco_ann, c_form,
            extra_model=(z1_tta, fp1_tta, ep1_tta, eb1_tta, c_z_v1),
        )
        oof_ens_lin, _ = ev2._coord_search_mrr(qf_ens, tpl, folds)
        ens_lgb, ens_blend = _eval_lgb_with_oof(rich_ens, oof_ens_lin, tpl, folds)

        models = {
            "honest_np_prior": prior_sc,
            "v1_linear_6feat": oof_v1,
            "v2_tta_linear": oof_v2_lin,
            "v2_tta_lgb": v2_lgb,
            "v2_tta_blend": v2_blend,
            "ens_v1_v2_tta_lgb": ens_lgb,
            "ens_v1_v2_tta_blend": ens_blend,
        }
        reg_out: dict[str, Any] = {"models": {}, "lock_simulations": {}}
        for mname, sc_list in models.items():
            reg_out["models"][mname] = {
                "all": _eval_subset(sc_list, tpl, idx_all),
                "enveda_np": _eval_subset(sc_list, tpl, idx_env),
                "non_enveda": _eval_subset(sc_list, tpl, idx_non),
            }

        for sim_name, src_sc, lock_n, inj_r in (
            ("v2_blend_lock1_inj3", v2_blend, 1, 3),
            ("v2_blend_lock2_inj5", v2_blend, 2, 5),
            ("ens_blend_lock1_inj3", ens_blend, 1, 3),
            ("ens_blend_lock2_inj5", ens_blend, 2, 5),
        ):
            sim_sc, sim_st = _simulate_locked_overlay(prior_sc, src_sc, tpl, lock_n, inj_r)
            reg_out["lock_simulations"][sim_name] = {
                "all": _eval_subset(sim_sc, tpl, idx_all),
                "enveda_np": _eval_subset(sim_sc, tpl, idx_env),
                "non_enveda": _eval_subset(sim_sc, tpl, idx_non),
                "stats": sim_st,
            }
        report[reg_name] = reg_out

    report["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = v2_dir / "enveda_lock_diagnosis.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[diag] Wrote {out_p} in {report['elapsed_sec']}s", flush=True)
    for reg_name in ("observed_15ppm", "jittered_15ppm"):
        print(f"\n=== {reg_name} (enveda_np=52 | all=300) ===")
        for mname, d in report[reg_name]["models"].items():
            print(f"  {mname:22s}: env={d['enveda_np']['mrr25']:.4f} (top1={d['enveda_np']['top1']:.4f}) | all={d['all']['mrr25']:.4f}")
        for sname, d in report[reg_name]["lock_simulations"].items():
            print(f"  {sname:22s}: env={d['enveda_np']['mrr25']:.4f} | all={d['all']['mrr25']:.4f} | {d['stats']}")


if __name__ == "__main__":
    main()
