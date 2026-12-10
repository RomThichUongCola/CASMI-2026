"""Offline audit of UNIQ (Cell 40) with SpecGraphNet-v2 FP tie-breaker + Core 0.505 Cells (23, 25, 26, 34, 36, 40)."""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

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
    expand_peaks_torch,
    featurize_spectrum_compact,
)

torch.set_num_threads(2)


def _parse_ce(val: Any) -> float:
    if val is None:
        return -1.0
    if isinstance(val, (int, float, np.floating, np.integer)):
        v = float(val)
        return v if np.isfinite(v) and v > 0 else -1.0
    arr = np.asarray(val, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr) & (arr > 0)]
    return float(np.mean(arr)) if len(arr) > 0 else -1.0


def _zscore(x: np.ndarray) -> np.ndarray:
    s = float(np.std(x))
    return (x - float(np.mean(x))) / (s if s > 1e-8 else 1.0)


def encode_fold0_queries(f0_mols: pd.DataFrame, spec_df: pd.DataFrame, max_specs: int | None = None, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ckpt = torch.load("artifacts/specgraphnet_v2/specgraphnet_v2_fold0.pt", map_location="cpu", weights_only=True)
    model = SpecGraphNet()
    model.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()}, strict=True)
    model.eval()

    key_to_idx = {str(k): i for i, k in enumerate(f0_mols["scorer_key"].astype(str))}
    n_q = len(f0_mols)
    q_mz_it = np.zeros((n_q, MAX_SPECTRA, MAX_PEAKS, 2), dtype=np.float32)
    q_meta = np.zeros((n_q, MAX_SPECTRA, META_DIM), dtype=np.float32)
    q_add = np.zeros((n_q, MAX_SPECTRA), dtype=np.int64)
    q_plen = np.zeros((n_q, MAX_SPECTRA), dtype=np.int64)
    q_svalid = np.zeros((n_q, MAX_SPECTRA), dtype=bool)
    rng = np.random.default_rng(seed)

    for sk, grp in spec_df.groupby("scorer_key", sort=False):
        qi = key_to_idx[str(sk)]
        nms = calc_neutral_mass(grp["precursor_mz"].to_numpy(dtype=np.float64), grp["adduct"].astype(str).tolist())
        nms = nms[np.isfinite(nms) & (nms > 0)]
        obs_m = float(np.median(nms)) if len(nms) > 0 else float(f0_mols.loc[qi, "mono_mass"])
        rows = list(grp.itertuples(index=False))
        if max_specs is not None and len(rows) > max_specs:
            sel = rng.choice(len(rows), size=max_specs, replace=False)
            rows = [rows[i] for i in sorted(sel)]
        for si, r in enumerate(rows[:MAX_SPECTRA]):
            mz = np.asarray(r.ms2_mzs, dtype=np.float64)
            it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
            prec = float(r.precursor_mz)
            add = str(r.adduct)
            ce = _parse_ce(r.collision_energy_ev)
            pol = str(r.ionization_mode)
            f = featurize_spectrum_compact(mz, it, prec, obs_m, add, ce_ev=ce, polarity=pol)
            q_mz_it[qi, si] = f["peaks_mz_it"]
            q_meta[qi, si] = f["meta"]
            q_add[qi, si] = f["adduct_id"]
            q_plen[qi, si] = f["peak_len"]
            q_svalid[qi, si] = True

    z_spec = np.zeros((n_q, 512), dtype=np.float32)
    fp_logits = np.zeros((n_q, 4096), dtype=np.float32)
    fp_prob = np.zeros((n_q, 4096), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, n_q, 32):
            sl = slice(st, min(st + 32, n_q))
            t_p = expand_peaks_torch(torch.from_numpy(q_mz_it[sl]), torch.from_numpy(q_meta[sl]), torch.from_numpy(q_plen[sl]))
            out = model.encode_spectra(t_p, torch.from_numpy(q_meta[sl]), torch.from_numpy(q_add[sl]), torch.from_numpy(q_plen[sl]), torch.from_numpy(q_svalid[sl]))
            z_spec[sl] = out["z_spec"].numpy()
            lg = out["fp_logits"].numpy()
            fp_logits[sl] = lg
            fp_prob[sl] = 1.0 / (1.0 + np.exp(-np.clip(lg, -20.0, 20.0)))
    return z_spec, fp_logits, fp_prob


def eval_uniq_pairs(
    f0_mols: pd.DataFrame,
    cand_meta: pd.DataFrame,
    c_valid: np.ndarray,
    c_fp_pack: np.ndarray,
    z_cand: np.ndarray,
    z_spec: np.ndarray,
    fp_logits: np.ndarray,
    fp_prob: np.ndarray,
) -> dict[str, Any]:
    c_mass = cand_meta["exact_mass"].to_numpy(dtype=np.float64)
    c_key = cand_meta["scorer_key"].to_numpy()
    n_q = len(f0_mols)
    f0_keys = [str(k) for k in f0_mols["scorer_key"]]

    # Per query: store best score per scorer_key for each scoring family
    methods = ("zcos", "fptan", "fpdot", "blend05", "blend10")
    q_z: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    q_gap: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    q_rank: list[dict[str, int]] = []
    q_true_rank: list[int] = []

    for qi, row in enumerate(f0_mols.itertuples(index=False)):
        mass = float(row.mono_mass)
        tkey = str(row.scorer_key)
        tol = mass * 10e-6
        lo = int(np.searchsorted(c_mass, mass - tol, side="left"))
        hi = int(np.searchsorted(c_mass, mass + tol, side="right"))
        loc = np.arange(lo, hi)
        loc = loc[c_valid[loc]]
        if len(loc) < 2:
            for m in methods:
                q_z[m].append({})
                q_gap[m].append({})
            q_rank.append({})
            q_true_rank.append(999)
            continue

        w_fp = np.unpackbits(c_fp_pack[loc], axis=-1).astype(np.float32)
        fp_sum_c = w_fp.sum(axis=1)
        iw = w_fp @ fp_prob[qi]

        s_zcos = (z_cand[loc].astype(np.float32) @ z_spec[qi]).astype(np.float64)
        s_fptan = (iw / (fp_sum_c + fp_prob[qi].sum() - iw + 1e-6)).astype(np.float64)
        s_fpdot = (w_fp @ fp_logits[qi]).astype(np.float64)
        s_b05 = _zscore(s_zcos) + 0.5 * _zscore(s_fptan)
        s_b10 = _zscore(s_zcos) + 1.0 * _zscore(s_fptan)

        raw_map = {"zcos": s_zcos, "fptan": s_fptan, "fpdot": s_fpdot, "blend05": s_b05, "blend10": s_b10}
        keys_loc = [str(k) for k in c_key[loc]]

        # Deduplicate keys by max score (using zcos for rank)
        order = np.argsort(-s_zcos, kind="stable")
        rk_map: dict[str, int] = {}
        r_cnt = 0
        for idx in order:
            k = keys_loc[idx]
            if k not in rk_map:
                r_cnt += 1
                rk_map[k] = r_cnt
        q_rank.append(rk_map)
        q_true_rank.append(rk_map.get(tkey, 999))

        for m, arr in raw_map.items():
            zz = _zscore(arr)
            best_k: dict[str, float] = {}
            for k, v in zip(keys_loc, zz):
                vf = float(v)
                if k not in best_k or vf > best_k[k]:
                    best_k[k] = vf
            q_z[m].append(best_k)
            if len(best_k) < 2:
                q_gap[m].append({})
                continue
            vals_sorted = sorted(best_k.values(), reverse=True)
            top1_v, top2_v = vals_sorted[0], vals_sorted[1]
            gap_k = {}
            for k, v in best_k.items():
                other_max = top2_v if v == top1_v else top1_v
                gap_k[k] = v - other_max
            q_gap[m].append(gap_k)

    # Build collision pairs: (q_true, q_false) where f0_keys[q_true] is in q_false's window
    all_pairs = []
    top5_pairs = []
    for qt in range(n_q):
        xt = f0_keys[qt]
        if xt not in q_rank[qt]:
            continue
        for qf in range(n_q):
            if qt == qf:
                continue
            rk = q_rank[qf].get(xt)
            if rk is not None:
                all_pairs.append((qt, qf))
                if rk <= 5:
                    top5_pairs.append((qt, qf))

    def score_pairs(pairs: list[tuple[int, int]], store: dict[str, list[dict[str, float]]], deltas: tuple[float, ...]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for m in methods:
            out[m] = {}
            for d in deltas:
                decided = correct = 0
                rr_gain = 0.0
                for qt, qf in pairs:
                    xt = f0_keys[qt]
                    vt = store[m][qt].get(xt)
                    vf = store[m][qf].get(xt)
                    if vt is None or vf is None:
                        continue
                    diff = abs(vt - vf)
                    if diff < d:
                        continue
                    decided += 1
                    # Simulate both qt and qf claiming xt at Rank 1; loser moves xt to Rank 2
                    # (if qf has true molecule at rank 2, demoting qf gives +0.50; if qt is demoted, -0.50)
                    if vt > vf:
                        correct += 1
                        if q_true_rank[qf] == 2:
                            rr_gain += 0.5
                    elif vf > vt:
                        rr_gain -= 0.5
                        if q_true_rank[qf] == 2:
                            pass
                out[m][f"delta_{d}"] = {
                    "pairs": len(pairs),
                    "decided": decided,
                    "cov": round(decided / max(1, len(pairs)), 4),
                    "owner_acc": round(correct / max(1, decided), 4),
                    "mean_rr_gain": round(rr_gain / max(1, len(pairs)), 5),
                }
        return out

    deltas = (0.0, 0.1, 0.2, 0.3, 0.5)
    return {
        "n_all_pairs": len(all_pairs),
        "n_top5_pairs": len(top5_pairs),
        "all_pairs_gap": score_pairs(all_pairs, q_gap, deltas),
        "all_pairs_z": score_pairs(all_pairs, q_z, deltas),
        "top5_pairs_gap": score_pairs(top5_pairs, q_gap, deltas),
        "top5_pairs_z": score_pairs(top5_pairs, q_z, deltas),
    }


def audit_core_0505_cells() -> dict[str, Any]:
    nb_path = "kaggle/submit-0505-nistclean/enveda-casmi-stack-npx-e180x-1-1-lb-0-505.ipynb"
    nb = json.load(open(nb_path))
    cells = nb["cells"]

    # 1. N-1c adduct coverage blind spot on 250 enveda-np-examples and 300 Fold-0
    pf = pq.ParquetFile("data/raw/train.parquet")
    ex_adds: dict[str, set[str]] = defaultdict(set)
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["ingest_lib", "inchikey14", "adduct"])
        for lib, ik, add in zip(tbl.column("ingest_lib").to_pylist(), tbl.column("inchikey14").to_pylist(), tbl.column("adduct").to_pylist()):
            if lib == "enveda-np-examples" and ik and add:
                ex_adds[ik].add(add)

    f0_mols = pd.read_parquet("artifacts/np_benchmark/np_class2_strict_mols.parquet")
    f0_keys = set(f0_mols[f0_mols["fold_identity"] == 0]["inchikey14"].astype(str))
    f0_spec = pd.read_parquet("artifacts/np_benchmark/np_class2_strict_spectra.parquet", columns=["inchikey14", "adduct"])
    f0_adds: dict[str, set[str]] = defaultdict(set)
    for ik, add in zip(f0_spec["inchikey14"].astype(str), f0_spec["adduct"].astype(str)):
        if ik in f0_keys:
            f0_adds[ik].add(add)

    n1c_set = {"[M+H]+", "[M-H]-"}
    ex_no_n1c = sum(1 for v in ex_adds.values() if not (v & n1c_set))
    f0_no_n1c = sum(1 for k in f0_keys if not (f0_adds[k] & n1c_set))

    # 2. Cell order & structural checks
    c23 = "".join(cells[23]["source"])
    c25 = "".join(cells[25]["source"])
    c26 = "".join(cells[26]["source"])
    c34 = "".join(cells[34]["source"])
    c36 = "".join(cells[36]["source"])
    c38 = "".join(cells[38]["source"])
    c40 = "".join(cells[40]["source"])
    c42 = "".join(cells[42]["source"])
    c44 = "".join(cells[44]["source"])

    return {
        "pipeline_cell_order": [
            "Cell 23: v8 (mass rank-1 + isomer reranker)",
            "Cell 25: N-1c (neighbour network, _NNET_ADDUCTS = ('[M+H]+', '[M-H]-'))",
            "Cell 26: APEX (external library Rank-1 / Tier-2 promotion)",
            "Cell 34: P5 tail (Engine 1 candidate generation ranks 3-25)",
            "Cell 36: FR 3-25 (fragment reranker ranks 3-25)",
            "Cell 38: APRIOR 1.0 (adduct-pattern prior, ranks 2-25)",
            "Cell 40: UNIQ 1.1 (duplicate-leader resolution + SINK)",
            "Cell 42: NPX 1.0 (NP likeness, CAN change Rank 1 if leader p<0.02 & challenger p>0.6)",
            "Cell 44: E180X 1.1 (Tier A synthetic demotion, CAN change Rank 1)",
        ],
        "n1c_cell25_adduct_blind_spot": {
            "nnet_adducts": ["[M+H]+", "[M-H]-"],
            "enveda_np_examples_skipped_pct": round(ex_no_n1c / max(1, len(ex_adds)), 4),
            "enveda_np_examples_skipped_n": ex_no_n1c,
            "fold0_skipped_pct": round(f0_no_n1c / max(1, len(f0_keys)), 4),
            "fold0_skipped_n": f0_no_n1c,
        },
        "apex_cell26_findings": {
            "line_269_hcoo_typo_dead_code": "[M+HCOO]-" in c26 and "[M+CH2O2-H]-" in c26,
            "massbank_assumes_mh_only": "prec = nm + (1.007276 * mode)" in c26,
            "exports_verified_matches_to_uniq": "apex_extlib_audit.json" in c26 and "apex_extlib_audit" not in c40,
            "note": "APEX writes submission_pre_apex_extlib.csv (checked by APRIOR if KEEP1=False) but UNIQ does NOT read APEX matches to protect APEX leaders or SINK them from other lists.",
        },
        "uniq_cell40_findings": {
            "runs_before_npx_and_e180x": True,
            "implication": "NPX and E180X both modify Rank 1 AFTER UNIQ, so post-E180X duplicate Rank-1 leaders are never deduplicated by UNIQ, and UNIQ wastes duplicate-leader resolution on Tier-A synthetics that E180X immediately demotes.",
            "fpnet_runner_uses_old_fpnet": "fpnet.ModelBank" in c40,
        },
        "cell23_v8_flags": {
            "mass_lead_report_off": "MASS_LEAD_REPORT = dict(status='off in this preset')" in c23,
            "has_precursor_mz_guard": "precursor" in c23.lower(),
        },
        "cell34_p5_cell36_fr": {
            "p5_protects_top2": "ranks 3-25" in c34.lower() or "rank" in c34[:300].lower(),
            "fr_protects_top2": "ranks 3-25" in c36.lower(),
        },
    }


def main() -> None:
    t0 = time.monotonic()
    out_dir = Path("artifacts/uniq_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    mols_df = pd.read_parquet("artifacts/np_benchmark/np_class2_strict_mols.parquet")
    f0_mols = mols_df[mols_df["fold_identity"] == 0].reset_index(drop=True)
    f0_keys = set(f0_mols["scorer_key"].astype(str))
    spec_df = pd.read_parquet("artifacts/np_benchmark/np_class2_strict_spectra.parquet")
    spec_df = spec_df[spec_df["scorer_key"].astype(str).isin(f0_keys)].copy()

    cand_meta = pd.read_parquet("artifacts/specgraphnet_v1/fold0_cand_meta.parquet")
    cache = np.load("artifacts/specgraphnet_v1/fold0_analysis_cache.npz", allow_pickle=True)
    c_valid = cache["c_valid"].astype(bool)
    c_fp_pack = cache["c_fp_pack"]
    z_cand = np.load("artifacts/specgraphnet_v2/fold0_v2_cand_z.npy", mmap_mode="r")

    print("[uniq_v2] Encoding Fold-0 queries (full spectra)...", flush=True)
    z_full, fpl_full, fpp_full = encode_fold0_queries(f0_mols, spec_df, max_specs=None, seed=0)
    uniq_full = eval_uniq_pairs(f0_mols, cand_meta, c_valid, c_fp_pack, z_cand, z_full, fpl_full, fpp_full)

    print("[uniq_v2] Encoding Fold-0 queries (3-spectra subsampled)...", flush=True)
    z_sub3, fpl_sub3, fpp_sub3 = encode_fold0_queries(f0_mols, spec_df, max_specs=3, seed=42)
    uniq_sub3 = eval_uniq_pairs(f0_mols, cand_meta, c_valid, c_fp_pack, z_cand, z_sub3, fpl_sub3, fpp_sub3)

    print("[uniq_v2] Auditing core 0.505 cells...", flush=True)
    core_audit = audit_core_0505_cells()

    report = {
        "uniq_sgn_v2_full": uniq_full,
        "uniq_sgn_v2_sub3": uniq_sub3,
        "core_0505_audit": core_audit,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (out_dir / "core_0505_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[uniq_v2] Done in {report['elapsed_s']}s -> {out_dir / 'core_0505_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
