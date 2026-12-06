"""100% Zero-Leakage Bench A (Unseen MSnLib Natural Products) Benchmark:
  Orthogonal Generative Likelihood Reranker `log P_gen(SMILES | MS2)` (`Spec2MolGen-v2-EMA`)
  fused with Contrastive `SpecCrossRanker-v1-full` on Stage-5 Post-VT Top-25!

Neither `SpecCrossRanker-v1-full` nor `Spec2MolGen-v2-EMA` EVER saw Bench A (unseen MSnLib)!
Evaluates:
  1. `base_0509_v1_v80` (Stage-4 0.509 baseline proxy)
  2. `xrank_full_post25` (Phase F1: Stage-5 Post-25 RRF with SpecCrossRanker-v1-full)
  3. `gen_mean_logp_standalone` & `gen_sum_logp_standalone` (Spec2MolGen-v2-EMA pure autoregressive!)
  4. `ortho_xrank_plus_gen_post25` (Stage-5 Post-25 RRF fusing BOTH contrastive SpecCrossRanker-v1-full
     AND autoregressive Spec2MolGen-v2-EMA log P(SMILES | MS2)!)
  5. Also checks `mass_only` vs `consensus_formula` conditioning for `log P_gen`!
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
from scripts.bench_scorers_leakfree import _build_isomer_cands


def _canon_stereo_free(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def _rrf_3way(base_ord: np.ndarray, s_x: np.ndarray, s_g: np.ndarray, w_x: float, w_g: float, k: float = 3.0) -> np.ndarray:
    m = len(base_ord)
    if m <= 1:
        return base_ord
    r_base = np.arange(1, m + 1, dtype=np.float64)
    ox = np.argsort(-s_x, kind="stable")
    rx = np.empty_like(r_base)
    rx[ox] = np.arange(1, m + 1, dtype=np.float64)
    og = np.argsort(-s_g, kind="stable")
    rg = np.empty_like(r_base)
    rg[og] = np.arange(1, m + 1, dtype=np.float64)
    fused = (1.0 / (k + r_base)) + w_x * (1.0 / (k + rx)) + w_g * (1.0 / (k + rg))
    return base_ord[np.argsort(-fused, kind="stable")]


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[logp-bench] Running 100% Zero-Leakage Bench A (unseen MSnLib) on {dev}...", flush=True)

    structures = pd.read_parquet(
        "data/external/casmi26_panel/casmi26-identity-disjoint-validation-folds/structures.parquet"
    ).drop_duplicates("inchikey14").reset_index(drop=True)
    tr_keys = set(structures["inchikey14"].astype(str))
    order = np.argsort(structures["mono_mass"].to_numpy(dtype=np.float64))
    st_masses = structures["mono_mass"].to_numpy(dtype=np.float64)[order]
    st_keys = structures["inchikey14"].astype(str).to_numpy()[order]
    st_smis = structures["smiles"].astype(str).to_numpy()[order]
    st_forms = structures["formula"].astype(str).to_numpy()[order]

    msn = pd.read_parquet("data/external/msnlib/msnlib_ms2.parquet")
    msn["ik14"] = msn["inchikey"].astype(str).str[:14]
    msn_unseen = msn.loc[~msn["ik14"].isin(tr_keys)].copy()
    assert len(set(msn_unseen["ik14"]) & tr_keys) == 0, "Leakage detected!"

    rng = np.random.default_rng(20261126)
    bench_a = []
    for ik14, grp in msn_unseen.groupby("ik14", sort=True):
        r0 = grp.iloc[0]
        smi = str(r0["smiles"])
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        from rdkit.Chem import Descriptors, rdMolDescriptors
        qm = float(Descriptors.ExactMolWt(mol))
        qf = rdMolDescriptors.CalcMolFormula(mol)
        built = _build_isomer_cands(rng, qm, qf, smi, str(ik14), st_masses, st_keys, st_smis, st_forms)
        if built is None:
            continue
        cands, t_pos = built
        specs = []
        for sr in grp.itertuples(index=False):
            mzs = np.fromstring(str(sr.mzs), sep=",", dtype=np.float64) if isinstance(sr.mzs, str) else np.asarray(sr.mzs, dtype=np.float64)
            its = np.fromstring(str(sr.intensities), sep=",", dtype=np.float64) if isinstance(sr.intensities, str) else np.asarray(sr.intensities, dtype=np.float64)
            if len(mzs) < 3:
                continue
            add = str(getattr(sr, "adduct", "[M+H]+"))
            pol = "negative" if add.endswith("-") else "positive"
            prec = float(sr.precursor_mz)
            specs.append({"mz": mzs, "it": its, "prec": prec, "nm": qm, "adduct": add, "mode": pol, "ce": None})
        if specs:
            bench_a.append({"key": str(ik14), "mass": qm, "formula": qf, "cands": cands, "true_pos": t_pos, "spectra": specs[:12]})
    print(f"[logp-bench] Loaded Bench A (100% unseen MSnLib): {len(bench_a)} mols ({time.time()-t0:.1f}s)", flush=True)

    all_smis = sorted({s for q in bench_a for s in q["cands"]})
    smi_to_id = {s: i for i, s in enumerate(all_smis)}
    canon_map = {s: _canon_stereo_free(s) for s in all_smis}

    # Featurize for kit (v1/v80) + SpecCrossRanker-v1-full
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
            cz = net.encode_molecules(t_kit_fps)
        kit_loaded[mname] = (kc, net, cz)

    xr = _sx.load_speccrossranker_v1("artifacts/speccrossranker_v1_full/speccrossranker_v1_full.pt", dev)
    gm = _gen.load_spec2mol_gen("artifacts/spec2mol_gen_v2/spec2mol_gen_v2_ema.pt", dev)

    mol_z, mol_s = {}, {}
    bm, ba, bn, bp, bs = [], [], [], [], []
    with torch.inference_mode():
        for smi in all_smis:
            mf, gf = _s3.featurize_molecule_v3(smi), _sg.featurize_graph_v1(smi)
            if mf is not None and gf is not None:
                bm.append(mf); ba.append(gf[0]); bn.append(gf[1]); bp.append(gf[2]); bs.append(smi)
            if len(bs) >= 256:
                zm, cs = xr.encode_molecules(torch.from_numpy(np.stack(bm)).to(dev), torch.from_numpy(np.stack(ba)).to(dev), torch.tensor(bn, dtype=torch.int32, device=dev), torch.from_numpy(np.stack(bp)).to(dev))
                for si, zi, ci in zip(bs, zm.cpu(), cs.cpu()):
                    mol_z[si] = zi; mol_s[si] = ci
                bm, ba, bn, bp, bs = [], [], [], [], []
        if bs:
            zm, cs = xr.encode_molecules(torch.from_numpy(np.stack(bm)).to(dev), torch.from_numpy(np.stack(ba)).to(dev), torch.tensor(bn, dtype=torch.int32, device=dev), torch.from_numpy(np.stack(bp)).to(dev))
            for si, zi, ci in zip(bs, zm.cpu(), cs.cpu()):
                mol_z[si] = zi; mol_s[si] = ci

    arms: dict[str, list[np.ndarray]] = {
        "base_0509_v1_v80": [],
        "xrank_full_standalone": [],
        "gen_v2ema_meanlp_form": [],
        "gen_v2ema_sumlp_form": [],
        "gen_v2ema_meanlp_mass": [],
        "gen_v2ema_sumlp_mass": [],
        "f1_post25_xrank_w1.5": [],
        "g2_post25_xr1.5_genM0.5_form": [],
        "g2_post25_xr1.5_genS0.5_form": [],
        "g2_post25_xr1.5_genS0.8_form": [],
        "g2_post25_xr1.5_genS1.0_form": [],
        "g2_post25_xr1.5_genM0.5_mass": [],
        "g2_post25_xr1.5_genS0.5_mass": [],
        "g2_post25_xr1.5_genS0.8_mass": [],
        "g2_zscore_xr0.75_genS0.25_post25": [],
        "g2_zscore_xr0.70_genS0.30_post25": [],
    }

    t_s = time.time()
    with torch.inference_mode():
        for q in bench_a:
            cidx = [smi_to_id[s] for s in q["cands"]]
            cidx_t = torch.tensor(cidx, dtype=torch.long, device=dev)
            sm = {}
            for mname, (kc, net, cz) in kit_loaded.items():
                recs = [kit_featurize_spectrum(s["mz"], s["it"], s["prec"], kc["max_peaks"]) + kit_metadata(s["prec"], s["adduct"], s["mode"], s["ce"]) for s in q["spectra"]]
                zq, pq = net.encode_spectra(torch.from_numpy(np.stack([r[0] for r in recs])).to(dev), torch.tensor([r[1] for r in recs], device=dev), torch.from_numpy(np.stack([r[2] for r in recs])).to(dev), torch.tensor([r[3] for r in recs], device=dev))
                zq, pq = zq.mean(0), pq.mean(0)
                sm[mname] = ((cz[cidx_t] @ zq) / kc["temperature"] + kc["fp_score_weight"] * (t_kit_fps[cidx_t] @ pq) / kc["fp_bits"]).cpu().numpy().astype(np.float64)
            base = 0.50 * _zs(sm["v1"]) + 0.50 * _zs(sm["v80"])
            base_ord = np.argsort(-base, kind="stable")[:25]

            recs = q["spectra"][:12]
            s_n = len(recs)
            mz = np.zeros((1, s_n, _s3.MAX_PEAKS), np.float32)
            it = np.zeros((1, s_n, _s3.MAX_PEAKS), np.int32)
            mt = np.zeros((1, s_n, _s3.META_DIM), np.float32)
            ad = np.zeros((1, s_n), np.int64)
            pl = np.ones((1, s_n), np.int64)
            sv = np.ones((1, s_n), bool)
            for si, s in enumerate(recs):
                f = _s3.featurize_spectrum_v3(s["mz"], s["it"], s["prec"], s["nm"], s["adduct"], ce_ev=s["ce"], polarity=s["mode"])
                mz[0, si], it[0, si], mt[0, si], ad[0, si], pl[0, si] = f["peaks_mz"], f["peaks_it_u16"].astype(np.int32), f["meta"], f["adduct_id"], max(1, f["peak_len"])
            t_mt, t_ad, t_pl, t_sv = torch.from_numpy(mt).to(dev), torch.from_numpy(ad).to(dev), torch.from_numpy(pl).to(dev), torch.from_numpy(sv).to(dev)
            pk = _s3.expand_peaks_v3_torch(torch.from_numpy(mz).to(dev), torch.from_numpy(it).to(dev), t_mt, t_pl)
            zs_q, qs_q, fp_q, el_q = xr.encode_spectra_with_cond(pk, t_mt, t_ad, t_pl, t_sv)

            cz_b = torch.stack([mol_z[s] for s in q["cands"]]).to(dev)
            cs_b = torch.stack([mol_s[s] for s in q["cands"]]).to(dev)
            sc_xr = xr.pair_head.score_query_candidates(qs_q[0], cs_b, zs_q[0], cz_b, chunk_size=256).cpu().numpy().astype(np.float64)

            c_smis_canon = [canon_map[s] for s in q["cands"]]
            fv_form = torch.from_numpy(_gen.encode_formula_vec(q["formula"], q["mass"])).to(dev)
            fv_zero = torch.zeros((_gen.FORMULA_DIM,), dtype=torch.float32, device=dev)
            ms_t = torch.tensor([q["mass"] / 1000.0], dtype=torch.float32, device=dev)

            mlp_f, slp_f = gm.score_smiles_logprob(qs_q[0], fp_q[0], zs_q[0], el_q[0], fv_form, ms_t, c_smis_canon, chunk_size=64)
            mlp_m, slp_m = gm.score_smiles_logprob(qs_q[0], fp_q[0], zs_q[0], el_q[0], fv_zero, ms_t, c_smis_canon, chunk_size=64)

            arms["base_0509_v1_v80"].append(base_ord)
            arms["xrank_full_standalone"].append(np.argsort(-sc_xr, kind="stable")[:25])
            arms["gen_v2ema_meanlp_form"].append(np.argsort(-mlp_f, kind="stable")[:25])
            arms["gen_v2ema_sumlp_form"].append(np.argsort(-slp_f, kind="stable")[:25])
            arms["gen_v2ema_meanlp_mass"].append(np.argsort(-mlp_m, kind="stable")[:25])
            arms["gen_v2ema_sumlp_mass"].append(np.argsort(-slp_m, kind="stable")[:25])

            sx25 = sc_xr[base_ord]
            arms["f1_post25_xrank_w1.5"].append(_rerank_top25_rrf(base_ord, sx25, w_x=1.5, k=3.0, lock_top1=False))
            arms["g2_post25_xr1.5_genM0.5_form"].append(_rrf_3way(base_ord, sx25, mlp_f[base_ord], 1.5, 0.5))
            arms["g2_post25_xr1.5_genS0.5_form"].append(_rrf_3way(base_ord, sx25, slp_f[base_ord], 1.5, 0.5))
            arms["g2_post25_xr1.5_genS0.8_form"].append(_rrf_3way(base_ord, sx25, slp_f[base_ord], 1.5, 0.8))
            arms["g2_post25_xr1.5_genS1.0_form"].append(_rrf_3way(base_ord, sx25, slp_f[base_ord], 1.5, 1.0))
            arms["g2_post25_xr1.5_genM0.5_mass"].append(_rrf_3way(base_ord, sx25, mlp_m[base_ord], 1.5, 0.5))
            arms["g2_post25_xr1.5_genS0.5_mass"].append(_rrf_3way(base_ord, sx25, slp_m[base_ord], 1.5, 0.5))
            arms["g2_post25_xr1.5_genS0.8_mass"].append(_rrf_3way(base_ord, sx25, slp_m[base_ord], 1.5, 0.8))

            comb75 = 0.75 * _zs(sx25) + 0.25 * _zs(slp_f[base_ord])
            comb70 = 0.70 * _zs(sx25) + 0.30 * _zs(slp_f[base_ord])
            arms["g2_zscore_xr0.75_genS0.25_post25"].append(_rerank_top25_rrf(base_ord, comb75, w_x=1.5, k=3.0, lock_top1=False))
            arms["g2_zscore_xr0.70_genS0.30_post25"].append(_rerank_top25_rrf(base_ord, comb70, w_x=1.5, k=3.0, lock_top1=False))

    res = {k: _eval_ranked_lists(bench_a, v) for k, v in arms.items()}
    print(f"\n=== 100% ZERO-LEAKAGE BENCH A (UNSEEN MSNLIB, n={len(bench_a)}, score={time.time()-t_s:.1f}s) ===", flush=True)
    f1_mrr = res["f1_post25_xrank_w1.5"]["mrr25"]
    for k, m in res.items():
        d_f1 = m["mrr25"] - f1_mrr
        print(f"  {k:34s} | mrr25={m['mrr25']:.5f} (vs F1 {d_f1:+.5f}) | top1={m['top1']:.4f} | top5={m['top5']:.4f}", flush=True)
    out_p = Path("artifacts/spec2mol_gen_v2/bench_a_logprob_rerank.json")
    out_p.write_text(json.dumps(res, indent=2))
    print(f"[logp-bench] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
