"""Benchmark Phase F: Post-Pipeline Top-25 Neural Reranking (RRF + Z-Score fusion with SpecCrossRanker-v1) on Leak-Free Bench A/B/C.

Measures exact MRR@25 / Top-1 / Top-5 lift when reranking ONLY the Top-25 output of a base pipeline
(e.g. 0.50*v1 + 0.50*v80, simulating post-VT submission.csv), comparing:
  - Full ranks 1..25 reranking (Class 2/3 regime)
  - Rank-1-locked ranks 2..25 reranking (safe Class-1 / high-confidence regime)
  - RRF fusion vs hybrid log-rank + xrank_full z-score fusion.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from casmi.specgraphnet_v3 import (
    MAX_PEAKS,
    META_DIM,
    expand_mol_feat_v3_torch,
    expand_peaks_v3_torch,
    featurize_molecule_v3,
    featurize_spectrum_v3,
)
from casmi.specmolgnn import (
    MAX_ATOMS,
    PAIR_TRIU_LEN,
    expand_graph_v1_torch,
    featurize_graph_v1,
)
from casmi.speccrossranker import SpecCrossRankerV1
from scripts.bench_scorers_h2h import (
    ADDUCT_DELTAS,
    SpectrumCandidateModel,
    _featurize_cand_worker,
    _init_worker,
    _parse_ce,
    _zs,
    kit_featurize_spectrum,
    kit_metadata,
)
from scripts.bench_scorers_leakfree import _build_isomer_cands, _parse_csv_floats


def _mol_worker_f(smi: str):
    kfp, _, _ = _featurize_cand_worker(smi)
    r3 = featurize_molecule_v3(smi)
    g = featurize_graph_v1(smi)
    return (
        kfp,
        None if r3 is None else (r3["fp_r2_u8"], r3["fp_r3_pack"], r3["fp_ap_pack"], r3["maccs_desc_fp16"]),
        None if g is None else (g["atom_u8"], g["n_atoms"], g["pair_triu_u8"]),
    )


def _eval_ranked_lists(queries: list[dict[str, Any]], ranked_top25: list[np.ndarray]) -> dict[str, float]:
    n = len(queries)
    mrr = top1 = top5 = rec25 = 0.0
    for q, order in zip(queries, ranked_top25):
        t = int(q["true_pos"])
        hits = np.flatnonzero(order == t)
        if len(hits) > 0:
            r = int(hits[0]) + 1
            if r <= 25:
                rec25 += 1.0
                mrr += 1.0 / r
                if r == 1:
                    top1 += 1.0
                if r <= 5:
                    top5 += 1.0
    d = max(1, n)
    return {
        "n": n,
        "mrr25": round(mrr / d, 5),
        "top1": round(top1 / d, 5),
        "top5": round(top5 / d, 5),
        "rec25": round(rec25 / d, 5),
    }


def _rerank_top25_rrf(base_order25: np.ndarray, x_sub: np.ndarray, w_x: float, k: float, lock_top1: bool) -> np.ndarray:
    m = len(base_order25)
    if m <= (2 if lock_top1 else 1):
        return base_order25
    start = 1 if lock_top1 else 0
    sub_ids = base_order25[start:]
    sub_x = x_sub[start:]
    base_ranks = np.arange(1, len(sub_ids) + 1, dtype=np.float64)
    x_order = np.argsort(-sub_x, kind="stable")
    x_ranks = np.empty_like(base_ranks)
    x_ranks[x_order] = np.arange(1, len(sub_ids) + 1, dtype=np.float64)
    fused = (1.0 / (k + base_ranks)) + w_x * (1.0 / (k + x_ranks))
    new_sub = sub_ids[np.argsort(-fused, kind="stable")]
    return np.concatenate([base_order25[:start], new_sub])


def _rerank_top25_z(base_order25: np.ndarray, x_sub: np.ndarray, w_x: float, k: float, lock_top1: bool) -> np.ndarray:
    m = len(base_order25)
    if m <= (2 if lock_top1 else 1):
        return base_order25
    start = 1 if lock_top1 else 0
    sub_ids = base_order25[start:]
    sub_x = x_sub[start:]
    base_ranks = np.arange(1, len(sub_ids) + 1, dtype=np.float64)
    base_prior = _zs(1.0 / (k + base_ranks))
    x_z = _zs(sub_x)
    fused = (1.0 - w_x) * base_prior + w_x * x_z
    new_sub = sub_ids[np.argsort(-fused, kind="stable")]
    return np.concatenate([base_order25[:start], new_sub])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xrank-ckpt", default="artifacts/speccrossranker_v1/speccrossranker_v1_fold0.pt")
    ap.add_argument("--out", default="artifacts/phase_a/phase_f_post_rerank_bench.json")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[phase-f-bench] device={dev}", flush=True)

    structures = pd.read_parquet(
        "data/external/casmi26_panel/casmi26-identity-disjoint-validation-folds/structures.parquet"
    ).drop_duplicates("inchikey14").reset_index(drop=True)
    tr_keys = set(structures["inchikey14"].astype(str))
    order = np.argsort(structures["mono_mass"].to_numpy(dtype=np.float64))
    st_masses = structures["mono_mass"].to_numpy(dtype=np.float64)[order]
    st_keys = structures["inchikey14"].astype(str).to_numpy()[order]
    st_smis = structures["smiles"].astype(str).to_numpy()[order]
    st_forms = structures["formula"].astype(str).to_numpy()[order]
    rng = np.random.default_rng(20261126)

    msn = pd.read_parquet("data/external/msnlib/msnlib_ms2.parquet")
    msn["ik14"] = msn["inchikey"].astype(str).str[:14]
    msn_unseen = msn.loc[~msn["ik14"].isin(tr_keys)].copy()
    bench_a: list[dict[str, Any]] = []
    for ik14, grp in msn_unseen.groupby("ik14"):
        r0 = grp.iloc[0]
        qm = float(r0["parent_mass"]) if pd.notna(r0["parent_mass"]) else float(r0["precursor_mz"]) - 1.007276
        built = _build_isomer_cands(rng, qm, str(r0["formula"]), str(r0["smiles"]), str(ik14), st_masses, st_keys, st_smis, st_forms)
        if built is None:
            continue
        cands, t_pos = built
        specs = []
        for r in grp.itertuples(index=False):
            mzs, its = _parse_csv_floats(r.mzs), _parse_csv_floats(r.intensities)
            if len(mzs) < 3:
                continue
            ce_arr = _parse_csv_floats(r.collision_energy) if pd.notna(r.collision_energy) else np.array([])
            delta = ADDUCT_DELTAS.get(str(r.adduct), 1.007276 if str(r.ionmode).lower().startswith("p") else -1.007276)
            specs.append({"mz": mzs, "it": its, "prec": float(r.precursor_mz), "nm": float(r.precursor_mz) - delta, "adduct": str(r.adduct), "mode": str(r.ionmode), "ce": float(ce_arr.mean()) if len(ce_arr) else None})
        if specs:
            bench_a.append({"key": str(ik14), "cands": cands, "true_pos": t_pos, "spectra": specs[:12]})

    def _load_np(mols_p: str, spec_p: str, limit: int, fold0: bool) -> list[dict[str, Any]]:
        mdf = pd.read_parquet(mols_p)
        if fold0:
            mdf = mdf.loc[mdf["fold_identity"] == 0]
        mdf = mdf.head(limit).reset_index(drop=True)
        sdf = pd.read_parquet(spec_p)
        sgrp = {k: g for k, g in sdf.groupby("inchikey14")}
        out = []
        for r in mdf.itertuples(index=False):
            ik14 = str(r.inchikey14)
            if ik14 not in sgrp:
                continue
            built = _build_isomer_cands(rng, float(r.mono_mass), str(r.formula), str(r.smiles), ik14, st_masses, st_keys, st_smis, st_forms)
            if built is None:
                continue
            cands, t_pos = built
            grp = sgrp[ik14]
            if len(grp) > 12:
                grp = grp.iloc[np.linspace(0, len(grp) - 1, 12, dtype=int)]
            specs = [{"mz": sr.ms2_mzs, "it": sr.ms2_normalized_intensities, "prec": float(sr.precursor_mz), "nm": float(r.mono_mass), "adduct": str(sr.adduct), "mode": str(sr.ionization_mode), "ce": _parse_ce(sr.collision_energy_ev)} for sr in grp.itertuples(index=False)]
            if specs:
                out.append({"key": ik14, "cands": cands, "true_pos": t_pos, "spectra": specs})
        return out

    bench_b = _load_np("artifacts/np_benchmark/np_class2_strict_mols.parquet", "artifacts/np_benchmark/np_class2_strict_spectra.parquet", 300, True)
    bench_c = _load_np("artifacts/np_benchmark/np_class3_strict_mols.parquet", "artifacts/np_benchmark/np_class3_strict_spectra.parquet", 250, False)

    all_smis = sorted({s for q in bench_a + bench_b + bench_c for s in q["cands"]})
    smi_to_id = {s: i for i, s in enumerate(all_smis)}
    ns = len(all_smis)
    kit_fps = np.zeros((ns, 2048), dtype=np.float32)
    r2_u8 = np.zeros((ns, 4096), dtype=np.uint8)
    r3_pk = np.zeros((ns, 256), dtype=np.uint8)
    ap_pk = np.zeros((ns, 256), dtype=np.uint8)
    md_fp16 = np.zeros((ns, 186), dtype=np.float16)
    atom_u8 = np.zeros((ns, MAX_ATOMS, 6), dtype=np.uint8)
    n_atoms = np.ones((ns,), dtype=np.uint8)
    pair_triu = np.full((ns, PAIR_TRIU_LEN), 15, dtype=np.uint8)

    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker) as ex:
        for i, (kfp, r3, g) in enumerate(ex.map(_mol_worker_f, all_smis, chunksize=128)):
            if kfp is not None:
                kit_fps[i] = kfp
            if r3 is not None:
                r2_u8[i], r3_pk[i], ap_pk[i], md_fp16[i] = r3
            if g is not None:
                atom_u8[i], n_atoms[i], pair_triu[i] = g[0], max(1, int(g[1])), g[2]

    t_kit_fps = torch.from_numpy(kit_fps).to(dev)
    kit_specs = {
        "v1": ("artifacts/public_scorers/sanpier_v1/casmi_spectrum_model_v1/config.json", "artifacts/public_scorers/sanpier_v1/casmi_spectrum_model_v1/best_validation_model.pt"),
        "v80": ("artifacts/scorer_v80_output/casmi_spectrum_model_ours_v80/config_used.json", "artifacts/scorer_v80_output/casmi_spectrum_model_ours_v80/final_model.pt"),
    }
    kit_loaded = {}
    for mname, (cfg_p, pt_p) in kit_specs.items():
        kc = json.loads(Path(cfg_p).read_text())
        net = SpectrumCandidateModel(kc).to(dev)
        net.load_state_dict(torch.load(pt_p, map_location=dev, weights_only=True)["state_dict"])
        net.eval()
        with torch.inference_mode():
            cz = torch.cat([net.encode_molecules(t_kit_fps[st : st + 1024]) for st in range(0, ns, 1024)], dim=0)
        kit_loaded[mname] = (kc, net, cz)

    xrank = SpecCrossRankerV1().to(dev)
    xrank.load_state_dict({k: v.float() for k, v in torch.load(args.xrank_ckpt, map_location=dev, weights_only=True)["state_dict"].items()}, strict=True)
    xrank.eval()
    with torch.inference_mode():
        czx_l, csx_l = [], []
        for st in range(0, ns, 256):
            ed = min(st + 256, ns)
            mf, _, _ = expand_mol_feat_v3_torch(
                torch.from_numpy(r2_u8[st:ed]).to(dev), torch.from_numpy(r3_pk[st:ed]).to(dev),
                torch.from_numpy(ap_pk[st:ed]).to(dev), torch.from_numpy(md_fp16[st:ed]).to(dev),
            )
            t_a, t_n, t_p = torch.from_numpy(atom_u8[st:ed]).to(dev), torch.from_numpy(n_atoms[st:ed]).to(dev), torch.from_numpy(pair_triu[st:ed]).to(dev)
            af, _, _ = expand_graph_v1_torch(t_a, t_n, t_p, pair_lut=xrank.mol_encoder.pair_lut)
            mo = xrank.encode_molecules(mf, af, t_n, t_p)
            czx_l.append(mo["z_mol"].cpu())
            csx_l.append(mo["c_slots"].cpu())
        cand_zx_t = torch.cat(czx_l, dim=0)
        cand_sx_t = torch.cat(csx_l, dim=0)

    def _run_bench(queries: list[dict[str, Any]]) -> dict[str, Any]:
        base_top25_list: list[np.ndarray] = []
        x_top25_list: list[np.ndarray] = []
        stage4_e1_top25_list: list[np.ndarray] = []

        with torch.inference_mode():
            for q in queries:
                cidx = [smi_to_id[s] for s in q["cands"]]
                cidx_t = torch.tensor(cidx, dtype=torch.long, device=dev)
                cidx_cpu = torch.tensor(cidx, dtype=torch.long)
                s_map = {}
                for mname, (kc, net, cz) in kit_loaded.items():
                    recs = [kit_featurize_spectrum(s["mz"], s["it"], s["prec"], kc["max_peaks"]) + kit_metadata(s["prec"], s["adduct"], s["mode"], s["ce"]) for s in q["spectra"]]
                    tx = torch.from_numpy(np.stack([r[0] for r in recs])).to(dev)
                    tl = torch.tensor([r[1] for r in recs], dtype=torch.long, device=dev)
                    tm = torch.from_numpy(np.stack([r[2] for r in recs])).to(dev)
                    ta = torch.tensor([r[3] for r in recs], dtype=torch.long, device=dev)
                    zq, pq = net.encode_spectra(tx, tl, tm, ta)
                    zq, pq = zq.mean(0), pq.mean(0)
                    cf = t_kit_fps[cidx_t]
                    s_map[mname] = ((cz[cidx_t] @ zq) / kc["temperature"] + kc["fp_score_weight"] * (cf @ pq) / kc["fp_bits"]).cpu().numpy().astype(np.float64)

                base_sc = 0.50 * _zs(s_map["v1"]) + 0.50 * _zs(s_map["v80"])
                base_ord = np.argsort(-base_sc, kind="stable")[:25]
                base_top25_list.append(base_ord)

                # Score ONLY Top-25 (and also full for Stage-4 E1 comparison)
                recs2 = q["spectra"][:12]
                s2n = len(recs2)
                mz3 = np.zeros((1, s2n, MAX_PEAKS), dtype=np.float32)
                it3 = np.zeros((1, s2n, MAX_PEAKS), dtype=np.int32)
                mt3 = np.zeros((1, s2n, META_DIM), dtype=np.float32)
                ad3 = np.zeros((1, s2n), dtype=np.int64)
                pl3 = np.zeros((1, s2n), dtype=np.int64)
                sv3 = np.ones((1, s2n), dtype=bool)
                for si, s in enumerate(recs2):
                    f = featurize_spectrum_v3(s["mz"], s["it"], s["prec"], s["nm"], s["adduct"], ce_ev=s["ce"], polarity=s["mode"])
                    mz3[0, si], it3[0, si], mt3[0, si], ad3[0, si], pl3[0, si] = f["peaks_mz"], f["peaks_it_u16"].astype(np.int32), f["meta"], f["adduct_id"], f["peak_len"]
                t_mt3, t_ad3, t_pl3, t_sv3 = torch.from_numpy(mt3).to(dev), torch.from_numpy(ad3).to(dev), torch.from_numpy(pl3).to(dev), torch.from_numpy(sv3).to(dev)
                pk3 = expand_peaks_v3_torch(torch.from_numpy(mz3).to(dev), torch.from_numpy(it3).to(dev), t_mt3, t_pl3)
                xout = xrank.encode_spectra(pk3, t_mt3, t_ad3, t_pl3, t_sv3)
                zx, qsx = xout["z_spec"][0], xout["q_slots"][0]
                sc_x_all = xrank.pair_head.score_query_candidates(
                    qsx, cand_sx_t[cidx_cpu].to(dev), zx, cand_zx_t[cidx_cpu].to(dev), chunk_size=1024
                ).cpu().numpy().astype(np.float64)
                x_top25_list.append(sc_x_all[base_ord])

                e1_sc = 0.30 * _zs(s_map["v1"]) + 0.30 * _zs(s_map["v80"]) + 0.40 * _zs(sc_x_all)
                stage4_e1_top25_list.append(np.argsort(-e1_sc, kind="stable")[:25])

        out: dict[str, Any] = {
            "base_v1_v80": _eval_ranked_lists(queries, base_top25_list),
            "stage4_e1_30_30_40": _eval_ranked_lists(queries, stage4_e1_top25_list),
        }
        # Evaluate Post-Pipeline Top-25 reranking on top of base_v1_v80
        for lock_top1 in (False, True):
            tag = "lock1" if lock_top1 else "full25"
            for w_x in (0.5, 0.75, 1.0, 1.5, 2.0):
                rr = [_rerank_top25_rrf(bo, xs, w_x=w_x, k=3.0, lock_top1=lock_top1) for bo, xs in zip(base_top25_list, x_top25_list)]
                out[f"post25_rrf_k3_w{w_x}_{tag}"] = _eval_ranked_lists(queries, rr)
            for w_x in (0.35, 0.50, 0.65, 0.80):
                rz = [_rerank_top25_z(bo, xs, w_x=w_x, k=3.0, lock_top1=lock_top1) for bo, xs in zip(base_top25_list, x_top25_list)]
                out[f"post25_z_k3_w{w_x}_{tag}"] = _eval_ranked_lists(queries, rz)
            # Pure xrank rerank of Top-25
            rp = [_rerank_top25_z(bo, xs, w_x=1.0, k=3.0, lock_top1=lock_top1) for bo, xs in zip(base_top25_list, x_top25_list)]
            out[f"post25_pure_xrank_{tag}"] = _eval_ranked_lists(queries, rp)
        return out

    results = {
        "benchA_unseen_msnlib": _run_bench(bench_a),
        "benchB_c2_fold0_disjoint": _run_bench(bench_b),
        "benchC_c3_strict": _run_bench(bench_c),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\n=== PHASE F POST-TOP25 RERANK BENCHMARK ({results['elapsed_sec']}s) ===", flush=True)
    keys = list(results["benchA_unseen_msnlib"].keys())
    for k in keys:
        a = results["benchA_unseen_msnlib"][k]["mrr25"]
        b = results["benchB_c2_fold0_disjoint"][k]["mrr25"]
        c = results["benchC_c3_strict"][k]["mrr25"]
        mean = (a + b + c) / 3.0
        print(f"  {k:28s} | A={a:.5f} | B={b:.5f} | C={c:.5f} | Mean={mean:.5f}", flush=True)


if __name__ == "__main__":
    main()
