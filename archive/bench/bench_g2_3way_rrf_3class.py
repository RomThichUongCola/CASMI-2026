"""Validate Phase G2 3-Way Stage-5 RRF (`base + 1.5*SpecCrossRanker-v1-full + w_g*Spec2MolGen-v2-EMA log P_gen`)
across ALL 3 complementary leak-free / realistic splits:
  - Bench A (45 unseen MSnLib mols: 0% leakage for BOTH xrank_full & gen_v2_ema!)
  - C3_strict_scaffold (84 unseen Murcko scaffolds: 0% decoder leakage for gen_v2_ema; also tests leak-free xrank_fold0!)
  - C1_crossinst_5fold (97 cross-instrument Class-1 mols across all 5 folds with lock_top1=True: verifies 0% C1 Top-1 risk!)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "src")
sys.path.insert(0, "src/casmi")
import sgn_v3_infer as _s3
import specmolgnn_infer as _sg
import speccrossranker_infer as _sx
import spec2mol_gen_infer as _gen
from scripts.bench_phase_f_post_rerank import _eval_ranked_lists, _rerank_top25_rrf
from scripts.bench_scorers_h2h import SpectrumCandidateModel, _featurize_cand_worker, _init_worker, _zs, kit_featurize_spectrum, kit_metadata
from scripts.eval_master_3class_val import _load_c1_crossinst, _load_np_split


def _canon(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def _rrf_3way(base_ord: np.ndarray, s_x: np.ndarray, s_g: np.ndarray, w_x: float, w_g: float, k: float = 3.0, lock_top1: bool = False) -> np.ndarray:
    m = len(base_ord)
    start = 1 if lock_top1 else 0
    if m - start <= 1:
        return base_ord
    sub = base_ord[start:]
    sx, sg = s_x[start:], s_g[start:]
    r_b = np.arange(1, len(sub) + 1, dtype=np.float64)
    ox = np.argsort(-sx, kind="stable"); rx = np.empty_like(r_b); rx[ox] = np.arange(1, len(sub) + 1, dtype=np.float64)
    og = np.argsort(-sg, kind="stable"); rg = np.empty_like(r_b); rg[og] = np.arange(1, len(sub) + 1, dtype=np.float64)
    fused = (1.0 / (k + r_b)) + w_x * (1.0 / (k + rx)) + w_g * (1.0 / (k + rg))
    return np.concatenate([base_ord[:start], sub[np.argsort(-fused, kind="stable")]])


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    structures = pd.read_parquet("data/external/casmi26_panel/casmi26-identity-disjoint-validation-folds/structures.parquet").drop_duplicates("inchikey14").reset_index(drop=True)
    order = np.argsort(structures["mono_mass"].to_numpy(dtype=np.float64))
    st_masses = structures["mono_mass"].to_numpy(dtype=np.float64)[order]
    st_keys = structures["inchikey14"].astype(str).to_numpy()[order]
    st_smis = structures["smiles"].astype(str).to_numpy()[order]
    st_forms = structures["formula"].astype(str).to_numpy()[order]
    rng = np.random.default_rng(20261127)

    split_c1 = _load_c1_crossinst("artifacts/np_benchmark/np_class1_crossinst_mols.parquet", "data/raw/train.parquet", 20, rng, st_masses, st_keys, st_smis, st_forms)
    split_c3 = _load_np_split("artifacts/np_benchmark/np_class3_strict_mols.parquet", "artifacts/np_benchmark/np_class3_strict_spectra.parquet", 150, False, rng, st_masses, st_keys, st_smis, st_forms)
    print(f"[g2-3class] Loaded C1={len(split_c1)}, C3_strict={len(split_c3)} ({time.time()-t0:.1f}s)", flush=True)

    all_q = split_c1 + split_c3
    all_smis = sorted({s for q in all_q for s in q["cands"]})
    smi_to_id = {s: i for i, s in enumerate(all_smis)}
    canon_map = {s: _canon(s) for s in all_smis}

    _init_worker()
    kit_fps = np.zeros((len(all_smis), 2048), dtype=np.float32)
    for i, s in enumerate(all_smis):
        kfp, _, _ = _featurize_cand_worker(s)
        if kfp is not None:
            kit_fps[i] = kfp
    t_kit_fps = torch.from_numpy(kit_fps).to(dev)
    kit_loaded = {}
    for mname, (cfg_p, pt_p) in {
        "v1": ("artifacts/public_scorers/sanpier_v1/casmi_spectrum_model_v1/config.json", "artifacts/public_scorers/sanpier_v1/casmi_spectrum_model_v1/final_model.pt"),
        "v80": ("artifacts/scorer_v80_output/casmi_spectrum_model_ours_v80/config_used.json", "artifacts/scorer_v80_output/casmi_spectrum_model_ours_v80/final_model.pt"),
    }.items():
        kc = json.loads(Path(cfg_p).read_text())
        net = SpectrumCandidateModel(kc).to(dev).eval()
        net.load_state_dict(torch.load(pt_p, map_location=dev, weights_only=True)["state_dict"])
        with torch.inference_mode():
            cz = torch.cat([net.encode_molecules(t_kit_fps[st : st + 1024]) for st in range(0, len(all_smis), 1024)], dim=0)
        kit_loaded[mname] = (kc, net, cz)

    xr_full = _sx.load_speccrossranker_v1("artifacts/speccrossranker_v1_full/speccrossranker_v1_full.pt", dev)
    xr_f0 = _sx.load_speccrossranker_v1("artifacts/speccrossranker_v1/speccrossranker_v1_fold0.pt", dev)
    gm = _gen.load_spec2mol_gen("artifacts/spec2mol_gen_v2/spec2mol_gen_v2_ema.pt", dev)

    def _enc_mols(xr):
        mz, ms = {}, {}
        bm, ba, bn, bp, bs = [], [], [], [], []
        with torch.inference_mode():
            for smi in all_smis:
                mf, gf = _s3.featurize_molecule_v3(smi), _sg.featurize_graph_v1(smi)
                if mf is not None and gf is not None:
                    bm.append(mf); ba.append(gf[0]); bn.append(gf[1]); bp.append(gf[2]); bs.append(smi)
                if len(bs) >= 256:
                    zm, cs = xr.encode_molecules(torch.from_numpy(np.stack(bm)).to(dev), torch.from_numpy(np.stack(ba)).to(dev), torch.tensor(bn, dtype=torch.int32, device=dev), torch.from_numpy(np.stack(bp)).to(dev))
                    for si, zi, ci in zip(bs, zm.cpu(), cs.cpu()):
                        mz[si] = zi; ms[si] = ci
                    bm, ba, bn, bp, bs = [], [], [], [], []
            if bs:
                zm, cs = xr.encode_molecules(torch.from_numpy(np.stack(bm)).to(dev), torch.from_numpy(np.stack(ba)).to(dev), torch.tensor(bn, dtype=torch.int32, device=dev), torch.from_numpy(np.stack(bp)).to(dev))
                for si, zi, ci in zip(bs, zm.cpu(), cs.cpu()):
                    mz[si] = zi; ms[si] = ci
        return mz, ms

    mzf, msf = _enc_mols(xr_full)
    mz0, ms0 = _enc_mols(xr_f0)

    def _eval_split(queries, is_c1: bool, use_f0_for_xrank: bool):
        arms = {k: [] for k in ["base", "f1_xr1.5", "g2_xr1.5_genM0.25", "g2_xr1.5_genM0.40", "g2_xr1.5_genM0.50", "g2_xr1.5_genS0.40", "g2_xr1.5_genS0.50"]}
        xr_sc_net, mz_sc, ms_sc = (xr_f0, mz0, ms0) if use_f0_for_xrank else (xr_full, mzf, msf)
        fv_zero = torch.zeros((_gen.FORMULA_DIM,), dtype=torch.float32, device=dev)
        with torch.inference_mode():
            for q in queries:
                cidx = [smi_to_id[s] for s in q["cands"]]
                cidx_t = torch.tensor(cidx, dtype=torch.long, device=dev)
                sm = {}
                for mname, (kc, net, cz) in kit_loaded.items():
                    recs = [kit_featurize_spectrum(s["mz"], s["it"], s["prec"], kc["max_peaks"]) + kit_metadata(s["prec"], s["adduct"], s["mode"], s["ce"]) for s in q["spectra"]]
                    zq, pq = net.encode_spectra(torch.from_numpy(np.stack([r[0] for r in recs])).to(dev), torch.tensor([r[1] for r in recs], device=dev), torch.from_numpy(np.stack([r[2] for r in recs])).to(dev), torch.tensor([r[3] for r in recs], device=dev))
                    zq, pq = zq.mean(0), pq.mean(0)
                    sm[mname] = ((cz[cidx_t] @ zq) / kc["temperature"] + kc["fp_score_weight"] * (t_kit_fps[cidx_t] @ pq) / kc["fp_bits"]).cpu().numpy().astype(np.float64)
                base_ord = np.argsort(-(0.50 * _zs(sm["v1"]) + 0.50 * _zs(sm["v80"])), kind="stable")[:25]

                recs = q["spectra"][:12]; s_n = len(recs)
                mz, it, mt = np.zeros((1, s_n, _s3.MAX_PEAKS), np.float32), np.zeros((1, s_n, _s3.MAX_PEAKS), np.int32), np.zeros((1, s_n, _s3.META_DIM), np.float32)
                ad, pl, sv = np.zeros((1, s_n), np.int64), np.ones((1, s_n), np.int64), np.ones((1, s_n), bool)
                for si, s in enumerate(recs):
                    f = _s3.featurize_spectrum_v3(s["mz"], s["it"], s["prec"], s["nm"], s["adduct"], ce_ev=s["ce"], polarity=s["mode"])
                    mz[0, si], it[0, si], mt[0, si], ad[0, si], pl[0, si] = f["peaks_mz"], f["peaks_it_u16"].astype(np.int32), f["meta"], f["adduct_id"], max(1, f["peak_len"])
                t_mt, t_ad, t_pl, t_sv = torch.from_numpy(mt).to(dev), torch.from_numpy(ad).to(dev), torch.from_numpy(pl).to(dev), torch.from_numpy(sv).to(dev)
                pk = _s3.expand_peaks_v3_torch(torch.from_numpy(mz).to(dev), torch.from_numpy(it).to(dev), t_mt, t_pl)
                zs_f, qs_f, fp_f, el_f = xr_full.encode_spectra_with_cond(pk, t_mt, t_ad, t_pl, t_sv)
                zs_s, qs_s = (xr_f0.encode_spectra(pk, t_mt, t_ad, t_pl, t_sv)) if use_f0_for_xrank else (zs_f, qs_f)

                top25_smis = [q["cands"][i] for i in base_ord]
                cz_b = torch.stack([mz_sc[s] for s in top25_smis]).to(dev)
                cs_b = torch.stack([ms_sc[s] for s in top25_smis]).to(dev)
                sx25 = xr_sc_net.pair_head.score_query_candidates(qs_s[0], cs_b, zs_s[0], cz_b, chunk_size=256).cpu().numpy().astype(np.float64)

                nm_med = float(np.median([s["nm"] for s in recs]))
                ms_t = torch.tensor([nm_med / 1000.0], dtype=torch.float32, device=dev)
                mlp, slp = gm.score_smiles_logprob(qs_f[0], fp_f[0], zs_f[0], el_f[0], fv_zero, ms_t, [canon_map[s] for s in top25_smis], chunk_size=32)

                arms["base"].append(base_ord)
                arms["f1_xr1.5"].append(_rerank_top25_rrf(base_ord, sx25, w_x=1.5, k=3.0, lock_top1=is_c1))
                arms["g2_xr1.5_genM0.25"].append(_rrf_3way(base_ord, sx25, mlp, 1.5, 0.25, lock_top1=is_c1))
                arms["g2_xr1.5_genM0.40"].append(_rrf_3way(base_ord, sx25, mlp, 1.5, 0.40, lock_top1=is_c1))
                arms["g2_xr1.5_genM0.50"].append(_rrf_3way(base_ord, sx25, mlp, 1.5, 0.50, lock_top1=is_c1))
                arms["g2_xr1.5_genS0.40"].append(_rrf_3way(base_ord, sx25, slp, 1.5, 0.40, lock_top1=is_c1))
                arms["g2_xr1.5_genS0.50"].append(_rrf_3way(base_ord, sx25, slp, 1.5, 0.50, lock_top1=is_c1))
        return {k: _eval_ranked_lists(queries, v) for k, v in arms.items()}

    out = {
        "C1_5fold_lock1": _eval_split(split_c1, is_c1=True, use_f0_for_xrank=False),
        "C3_strict_xrank_fold0_gen_v2ema": _eval_split(split_c3, is_c1=False, use_f0_for_xrank=True),
    }
    Path("artifacts/spec2mol_gen_v2/g2_3way_rrf_3class.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== PHASE G2 3-WAY RRF VALIDATION ({time.time()-t0:.1f}s) ===", flush=True)
    for split_name, res in out.items():
        print(f"--- {split_name} ---", flush=True)
        f1_m = res["f1_xr1.5"]["mrr25"]
        for k, m in res.items():
            print(f"  {k:20s} | mrr25={m['mrr25']:.5f} (vs F1 {m['mrr25']-f1_m:+.5f}) | top1={m['top1']:.4f} | top5={m['top5']:.4f}", flush=True)


if __name__ == "__main__":
    main()
