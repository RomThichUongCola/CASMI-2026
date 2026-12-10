"""Realistic Fold-0 Class-2 evaluation of SpecGraphNet-v1 using observed precursor neutral mass."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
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


def _parse_ce(val) -> float:
    if val is None:
        return -1.0
    if isinstance(val, (int, float, np.floating, np.integer)):
        v = float(val)
        return v if np.isfinite(v) and v > 0 else -1.0
    arr = np.asarray(val, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr) & (arr > 0)]
    return float(np.mean(arr)) if len(arr) > 0 else -1.0


def _eval_scores(win_scores: list[np.ndarray], true_pos: list[int], n_q: int) -> dict[str, float]:
    mrr25 = top1 = rec25 = 0.0
    for sc, tp in zip(win_scores, true_pos):
        if tp < 0 or len(sc) == 0:
            continue
        rank = int(np.sum(sc > sc[tp])) + 1
        if rank == 1:
            top1 += 1.0
        if rank <= 25:
            rec25 += 1.0
            mrr25 += 1.0 / rank
    return {"mrr25": round(mrr25 / n_q, 4), "top1": round(top1 / n_q, 4), "rec25": round(rec25 / n_q, 4)}


def main() -> None:
    t0 = time.time()
    ckpt_path = Path("artifacts/specgraphnet_v1/specgraphnet_v1_fold0.pt")
    bench_dir = Path("artifacts/np_benchmark")
    sp_path = Path("artifacts/np_superpool/np_superpool_v1.parquet")

    mols_df = pd.read_parquet(bench_dir / "np_class2_strict_mols.parquet")
    mols_df = mols_df.loc[mols_df["fold_identity"] == 0].reset_index(drop=True)
    spec_meta = pd.read_parquet(
        bench_dir / "np_class2_strict_spectra.parquet",
        columns=["scorer_key", "ionization_mode", "adduct", "precursor_mz", "collision_energy_ev", "fold_identity"],
    )
    print(f"[eval] Loaded spec_meta rows={len(spec_meta)}", flush=True)

    n_q = len(mols_df)
    q_keys = mols_df["scorer_key"].astype(str).tolist()
    spec_f0 = spec_meta.loc[spec_meta["fold_identity"] == 0]
    spec_groups = spec_f0.groupby("scorer_key")

    q_obs_mass = np.zeros(n_q, dtype=np.float64)
    q_mz_it = np.zeros((n_q, MAX_SPECTRA, MAX_PEAKS, 2), dtype=np.float32)
    q_meta = np.zeros((n_q, MAX_SPECTRA, META_DIM), dtype=np.float32)
    q_add = np.zeros((n_q, MAX_SPECTRA), dtype=np.int64)
    q_plen = np.zeros((n_q, MAX_SPECTRA), dtype=np.int64)
    q_svalid = np.zeros((n_q, MAX_SPECTRA), dtype=bool)

    rng = np.random.default_rng(42)
    row_to_target: dict[int, tuple[int, int, float, float, str, float, str]] = {}
    for qi, key in enumerate(q_keys):
        sub = spec_groups.get_group(key)
        nms = calc_neutral_mass(sub["precursor_mz"].to_numpy(dtype=np.float64), sub["adduct"].astype(str).tolist())
        nms = nms[np.isfinite(nms) & (nms > 0)]
        obs_m = float(np.median(nms)) if len(nms) > 0 else float(mols_df.loc[qi, "mono_mass"])
        q_obs_mass[qi] = obs_m

        pos_idx = sub.index[sub["ionization_mode"].astype(str).str.lower().str.startswith("p")].to_numpy()
        neg_idx = sub.index[sub["ionization_mode"].astype(str).str.lower().str.startswith("n")].to_numpy()
        chosen: list[int] = []
        if len(pos_idx) > 0 and len(neg_idx) > 0:
            chosen.append(int(rng.choice(pos_idx)))
            chosen.append(int(rng.choice(neg_idx)))
            rest = np.setdiff1d(sub.index.to_numpy(), np.array(chosen))
            if len(rest) > 0:
                chosen.extend(int(x) for x in rng.choice(rest, size=min(MAX_SPECTRA - 2, len(rest)), replace=False))
        else:
            all_idx = sub.index.to_numpy()
            chosen.extend(int(x) for x in rng.choice(all_idx, size=min(MAX_SPECTRA, len(all_idx)), replace=False))

        for si, row_i in enumerate(chosen[:MAX_SPECTRA]):
            row = spec_meta.loc[row_i]
            row_to_target[int(row_i)] = (
                qi, si, float(row["precursor_mz"]), obs_m, str(row["adduct"]),
                _parse_ce(row["collision_energy_ev"]), str(row["ionization_mode"]),
            )

    del spec_meta, spec_f0, mols_df, spec_groups
    gc.collect()

    import pyarrow.parquet as pq
    pf = pq.ParquetFile(bench_dir / "np_class2_strict_spectra.parquet")
    offset = 0
    for rg_i in range(pf.num_row_groups):
        n_rg = pf.metadata.row_group(rg_i).num_rows
        hits = [r for r in range(offset, offset + n_rg) if r in row_to_target]
        if hits:
            tb = pf.read_row_group(rg_i, columns=["ms2_mzs", "ms2_normalized_intensities"])
            mzs_col = tb["ms2_mzs"].to_pylist()
            its_col = tb["ms2_normalized_intensities"].to_pylist()
            for r in hits:
                qi, si, prec, obs_m, add_s, ce_v, pol_s = row_to_target[r]
                loc_r = r - offset
                f = featurize_spectrum_compact(mzs_col[loc_r], its_col[loc_r], prec, obs_m, add_s, ce_ev=ce_v, polarity=pol_s)
                q_mz_it[qi, si] = f["peaks_mz_it"]
                q_meta[qi, si] = f["meta"]
                q_add[qi, si] = f["adduct_id"]
                q_plen[qi, si] = f["peak_len"]
                q_svalid[qi, si] = True
            del tb, mzs_col, its_col
            gc.collect()
        offset += n_rg
    print("[eval] Query spectra featurized", flush=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = SpecGraphNet()
    model.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
    model.eval()
    del ckpt

    with torch.no_grad():
        z_spec_l, fp_p_l, el_p_l, el_b_l = [], [], [], []
        for qst in range(0, n_q, 32):
            qed = min(qst + 32, n_q)
            t_p = expand_peaks_torch(
                torch.from_numpy(q_mz_it[qst:qed]),
                torch.from_numpy(q_meta[qst:qed]),
                torch.from_numpy(q_plen[qst:qed]),
            )
            q_out = model.encode_spectra(
                t_p,
                torch.from_numpy(q_meta[qst:qed]),
                torch.from_numpy(q_add[qst:qed]),
                torch.from_numpy(q_plen[qst:qed]),
                torch.from_numpy(q_svalid[qst:qed]),
            )
            z_spec_l.append(q_out["z_spec"].numpy())
            fp_p_l.append(torch.sigmoid(q_out["fp_logits"]).numpy())
            el_p_l.append(q_out["elem_pred"].numpy())
            el_b_l.append(torch.sigmoid(q_out["elem_bin_logits"]).numpy())
        z_spec = np.concatenate(z_spec_l, axis=0)
        fp_prob = np.concatenate(fp_p_l, axis=0)
        elem_p = np.concatenate(el_p_l, axis=0)
        elem_b = np.concatenate(el_b_l, axis=0)
    print("[eval] Query spectra encoded", flush=True)
    del q_mz_it, q_meta, q_add, q_plen, q_svalid, t_p, q_out
    gc.collect()

    sp = pd.read_parquet(
        sp_path,
        columns=[
            "scorer_key", "smiles", "exact_mass", "is_np_core",
            "in_coconut", "in_lotus", "in_chebi_lmsd", "in_pubchemlite", "is_multicomponent",
        ],
    )
    sp = sp.loc[~sp["is_multicomponent"].astype(bool)].sort_values("exact_mass", kind="mergesort").reset_index(drop=True)
    sp_masses = sp["exact_mass"].to_numpy(dtype=np.float64)
    sp_keys = sp["scorer_key"].astype(str).to_numpy()
    sp_smiles = sp["smiles"].astype(str).to_numpy()
    sp_npcore = sp["is_np_core"].to_numpy(dtype=np.float32)
    n_src_notrain = (
        sp["in_coconut"].to_numpy(dtype=np.int32)
        + sp["in_lotus"].to_numpy(dtype=np.int32)
        + sp["in_chebi_lmsd"].to_numpy(dtype=np.int32)
        + sp["in_pubchemlite"].to_numpy(dtype=np.int32)
    )
    sp_nsrc = np.log1p(n_src_notrain.astype(np.float32))
    del sp, n_src_notrain
    gc.collect()

    win_sp = []
    used_sp = set()
    for qm in q_obs_mass:
        tol = qm * 10e-6
        lo = int(np.searchsorted(sp_masses, qm - tol, side="left"))
        hi = int(np.searchsorted(sp_masses, qm + tol, side="right"))
        sl = np.arange(lo, hi, dtype=np.int64)
        win_sp.append(sl)
        used_sp.update(sl.tolist())

    unique_sp = sorted(used_sp)
    sp_to_loc = {s: l for l, s in enumerate(unique_sp)}
    cand_smiles = [sp_smiles[i] for i in unique_sp]
    cand_keys = [sp_keys[i] for i in unique_sp]
    cand_masses = np.array([sp_masses[i] for i in unique_sp], dtype=np.float64)
    cand_npcore = np.array([sp_npcore[i] for i in unique_sp], dtype=np.float32)
    cand_nsrc = np.array([sp_nsrc[i] for i in unique_sp], dtype=np.float32)
    del sp_masses, sp_keys, sp_smiles, sp_npcore, sp_nsrc, used_sp
    gc.collect()

    n_c = len(unique_sp)
    c_z = np.zeros((n_c, 512), dtype=np.float32)
    c_fp_pack = np.zeros((n_c, 512), dtype=np.uint8)
    c_et = np.zeros((n_c, 11), dtype=np.float32)
    c_eb = np.zeros((n_c, 6), dtype=np.float32)
    c_valid = np.zeros(n_c, dtype=bool)

    print(f"[eval] Streaming featurize+encode for {n_c} candidates...", flush=True)
    chunk_sz = 1024
    with torch.no_grad():
        for st in range(0, n_c, chunk_sz):
            ed = min(st + chunk_sz, n_c)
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
            c_z[st:ed] = model.encode_molecules(t_mf).numpy()
    del model
    gc.collect()

    q_obs_mass_jit = q_obs_mass * (1.0 + np.random.default_rng(2026).normal(0.0, 3e-6, size=n_q))

    def _build_regime_feats(query_masses: np.ndarray) -> tuple[list[np.ndarray], list[int], float]:
        qf, tp_l = [], []
        for qi in range(n_q):
            loc = np.array([sp_to_loc[i] for i in win_sp[qi] if c_valid[sp_to_loc[i]]], dtype=np.int64)
            tp = -1
            for p_i, li in enumerate(loc):
                if cand_keys[li] == q_keys[qi]:
                    tp = p_i
                    break
            tp_l.append(tp)
            if len(loc) == 0:
                qf.append(np.zeros((0, 6), dtype=np.float32))
                continue
            s_cos = c_z[loc] @ z_spec[qi]
            w_fp_bin = np.unpackbits(c_fp_pack[loc], axis=-1).astype(np.float32)
            iw = w_fp_bin @ fp_prob[qi]
            s_fp = iw / (w_fp_bin.sum(axis=1) + fp_prob[qi].sum() - iw + 1e-6)
            s_el = -np.mean(np.abs(c_et[loc] - elem_p[qi]), axis=1) - 0.5 * np.mean(np.abs(c_eb[loc] - elem_b[qi]), axis=1)
            abs_ppm = np.abs(cand_masses[loc] - query_masses[qi]) / query_masses[qi] * 1e6
            qf.append(np.stack([s_cos, s_fp, s_el, cand_npcore[loc], cand_nsrc[loc], -abs_ppm / 10.0], axis=1).astype(np.float32))
        return qf, tp_l, sum(1 for t in tp_l if t >= 0) / n_q

    def _coord_search_mrr(qf: list[np.ndarray], tp_l: list[int]) -> tuple[list[np.ndarray], np.ndarray]:
        oof = [np.zeros(len(f), dtype=np.float32) for f in qf]
        fw = []
        folds = np.arange(n_q) % 5
        grid = [0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 1.0, 1.5, 2.0, 3.0]
        for f_id in range(5):
            tr_idx = [i for i in range(n_q) if folds[i] != f_id and tp_l[i] >= 0 and len(qf[i]) > 1]
            va_idx = [i for i in range(n_q) if folds[i] == f_id]
            w = np.array([1.0, 0.5, 0.1, 0.4, 0.4, 0.2], dtype=np.float32)
            best_m = _eval_scores([qf[i] @ w for i in tr_idx], [tp_l[i] for i in tr_idx], len(tr_idx))["mrr25"]
            for _ in range(3):
                for d in range(6):
                    for val in grid:
                        cand_w = w.copy()
                        cand_w[d] = val
                        m = _eval_scores([qf[i] @ cand_w for i in tr_idx], [tp_l[i] for i in tr_idx], len(tr_idx))["mrr25"]
                        if m > best_m:
                            best_m = m
                            w = cand_w
            fw.append(w)
            for qi in va_idx:
                if len(qf[qi]) > 0:
                    oof[qi] = qf[qi] @ w
        return oof, np.mean(fw, axis=0)

    qf_obs, tp_obs, cov_obs = _build_regime_feats(q_obs_mass)
    oof_obs, w_obs = _coord_search_mrr(qf_obs, tp_obs)

    qf_jit, tp_jit, cov_jit = _build_regime_feats(q_obs_mass_jit)
    oof_jit, w_jit = _coord_search_mrr(qf_jit, tp_jit)

    report = {
        "n_queries": n_q,
        "unique_window_cands": n_c,
        "observed_mass": {
            "coverage_10ppm": round(cov_obs, 4),
            "mass_only": _eval_scores([f[:, 5] for f in qf_obs], tp_obs, n_q),
            "honest_np_prior_only": _eval_scores([0.5 * f[:, 3] + 0.5 * f[:, 4] + 0.2 * f[:, 5] for f in qf_obs], tp_obs, n_q),
            "sgn_no_prior": _eval_scores([f[:, 0] + 0.5 * f[:, 1] + 0.1 * f[:, 2] for f in qf_obs], tp_obs, n_q),
            "sgn_plus_honest_prior_cv": _eval_scores(oof_obs, tp_obs, n_q),
            "weights": {k: round(float(v), 4) for k, v in zip(["cos_sim", "fp_soft_tan", "elem_score", "is_np_core", "log1p_n_sources_notrain", "neg_abs_ppm_div10"], w_obs)},
        },
        "jittered_3ppm_mass": {
            "coverage_10ppm": round(cov_jit, 4),
            "mass_only": _eval_scores([f[:, 5] for f in qf_jit], tp_jit, n_q),
            "honest_np_prior_only": _eval_scores([0.5 * f[:, 3] + 0.5 * f[:, 4] + 0.2 * f[:, 5] for f in qf_jit], tp_jit, n_q),
            "sgn_no_prior": _eval_scores([f[:, 0] + 0.5 * f[:, 1] + 0.1 * f[:, 2] for f in qf_jit], tp_jit, n_q),
            "sgn_plus_honest_prior_cv": _eval_scores(oof_jit, tp_jit, n_q),
            "weights": {k: round(float(v), 4) for k, v in zip(["cos_sim", "fp_soft_tan", "elem_score", "is_np_core", "log1p_n_sources_notrain", "neg_abs_ppm_div10"], w_jit)},
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = Path("artifacts/specgraphnet_v1/realistic_fold0_eval.json")
    out_p.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
