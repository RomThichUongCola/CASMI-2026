"""Leak-free 6-model orthogonal ensemble benchmark: v1 + v80 + sgn_v2 + sgn_v35 + specmolgnn_v1 + speccrossranker_v1 on Bench A/B/C."""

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

from casmi.specgraphnet import (
    MAX_PEAKS as V2_MAX_PEAKS,
    META_DIM as V2_META_DIM,
    MOL_FEAT_DIM,
    SpecGraphNet,
    expand_peaks_torch,
    featurize_spectrum_compact,
)
from casmi.specgraphnet_v3 import (
    MAX_PEAKS,
    META_DIM,
    SpecGraphNetV3,
    expand_mol_feat_v3_torch,
    expand_peaks_v3_torch,
    featurize_molecule_v3,
    featurize_spectrum_v3,
)
from casmi.specmolgnn import (
    MAX_ATOMS,
    PAIR_TRIU_LEN,
    SpecMolGNNV1,
    expand_graph_v1_torch,
    featurize_graph_v1,
)
from casmi.speccrossranker import SpecCrossRankerV1
from scripts.bench_scorers_h2h import (
    ADDUCT_DELTAS,
    SpectrumCandidateModel,
    _eval_scores,
    _featurize_cand_worker,
    _init_worker,
    _parse_ce,
    _zs,
    kit_featurize_spectrum,
    kit_metadata,
)
from scripts.bench_scorers_leakfree import _build_isomer_cands, _parse_csv_floats


def _mol_worker_all(smi: str):
    kfp, mf2, _ = _featurize_cand_worker(smi)
    r3 = featurize_molecule_v3(smi)
    g = featurize_graph_v1(smi)
    return (
        kfp,
        mf2,
        None if r3 is None else (r3["fp_r2_u8"], r3["fp_r3_pack"], r3["fp_ap_pack"], r3["maccs_desc_fp16"]),
        None if g is None else (g["atom_u8"], g["n_atoms"], g["pair_triu_u8"]),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xrank-ckpt", default="artifacts/speccrossranker_v1/speccrossranker_v1_fold0.pt")
    ap.add_argument("--gnn-ckpt", default="artifacts/specmolgnn_v1/specmolgnn_v1_fold0.pt")
    ap.add_argument("--v35-ckpt", default="artifacts/specgraphnet_v35/specgraphnet_v35_fold0.pt")
    ap.add_argument("--v2-ckpt", default="artifacts/specgraphnet_v2/specgraphnet_v2_fold0.pt")
    ap.add_argument("--out", default="artifacts/phase_a/speccrossranker_v1_ensemble_leakfree.json")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[bench-xrank] device={dev}", flush=True)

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
    print(f"[bench-xrank] Built A={len(bench_a)}, B={len(bench_b)}, C={len(bench_c)} in {time.time()-t0:.1f}s", flush=True)

    all_smis = sorted({s for q in bench_a + bench_b + bench_c for s in q["cands"]})
    smi_to_id = {s: i for i, s in enumerate(all_smis)}
    ns = len(all_smis)
    kit_fps = np.zeros((ns, 2048), dtype=np.float32)
    sgn2_feats = np.zeros((ns, MOL_FEAT_DIM), dtype=np.float32)
    r2_u8 = np.zeros((ns, 4096), dtype=np.uint8)
    r3_pk = np.zeros((ns, 256), dtype=np.uint8)
    ap_pk = np.zeros((ns, 256), dtype=np.uint8)
    md_fp16 = np.zeros((ns, 186), dtype=np.float16)
    atom_u8 = np.zeros((ns, MAX_ATOMS, 6), dtype=np.uint8)
    n_atoms = np.ones((ns,), dtype=np.uint8)
    pair_triu = np.full((ns, PAIR_TRIU_LEN), 15, dtype=np.uint8)

    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker) as ex:
        for i, (kfp, mf2, r3, g) in enumerate(ex.map(_mol_worker_all, all_smis, chunksize=128)):
            if kfp is not None:
                kit_fps[i], sgn2_feats[i] = kfp, mf2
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

    sgn2 = SpecGraphNet().to(dev)
    sgn2.load_state_dict({k: v.float() for k, v in torch.load(args.v2_ckpt, map_location=dev, weights_only=True)["state_dict"].items()}, strict=True)
    sgn2.eval()
    t_sgn2 = torch.from_numpy(sgn2_feats).to(dev)
    with torch.inference_mode():
        cand_z2 = torch.cat([sgn2.encode_molecules(t_sgn2[st : st + 512]) for st in range(0, ns, 512)], dim=0).cpu().numpy()

    sgn35 = SpecGraphNetV3().to(dev)
    sgn35.load_state_dict({k: v.float() for k, v in torch.load(args.v35_ckpt, map_location=dev, weights_only=True)["state_dict"].items()}, strict=True)
    sgn35.eval()
    with torch.inference_mode():
        cz35_l = []
        for st in range(0, ns, 512):
            ed = min(st + 512, ns)
            mf, _, _ = expand_mol_feat_v3_torch(
                torch.from_numpy(r2_u8[st:ed]).to(dev), torch.from_numpy(r3_pk[st:ed]).to(dev),
                torch.from_numpy(ap_pk[st:ed]).to(dev), torch.from_numpy(md_fp16[st:ed]).to(dev),
            )
            cz35_l.append(sgn35.encode_molecules(mf).cpu().numpy())
        cand_z35 = np.concatenate(cz35_l, axis=0)

    gnn = SpecMolGNNV1().to(dev)
    gnn.load_state_dict({k: v.float() for k, v in torch.load(args.gnn_ckpt, map_location=dev, weights_only=True)["state_dict"].items()}, strict=True)
    gnn.eval()
    with torch.inference_mode():
        czg_l = []
        for st in range(0, ns, 256):
            ed = min(st + 256, ns)
            af, _, _ = expand_graph_v1_torch(
                torch.from_numpy(atom_u8[st:ed]).to(dev),
                torch.from_numpy(n_atoms[st:ed]).to(dev),
                torch.from_numpy(pair_triu[st:ed]).to(dev),
            )
            czg_l.append(gnn.mol_encoder.forward_triu(af, torch.from_numpy(n_atoms[st:ed]).to(dev), torch.from_numpy(pair_triu[st:ed]).to(dev)).cpu().numpy())
        cand_zg = np.concatenate(czg_l, axis=0)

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
            t_a = torch.from_numpy(atom_u8[st:ed]).to(dev)
            t_n = torch.from_numpy(n_atoms[st:ed]).to(dev)
            t_p = torch.from_numpy(pair_triu[st:ed]).to(dev)
            af, _, _ = expand_graph_v1_torch(t_a, t_n, t_p, pair_lut=xrank.mol_encoder.pair_lut)
            mo = xrank.encode_molecules(mf, af, t_n, t_p)
            czx_l.append(mo["z_mol"].cpu())
            csx_l.append(mo["c_slots"].cpu())
        cand_zx_t = torch.cat(czx_l, dim=0)
        cand_sx_t = torch.cat(csx_l, dim=0)
        cand_zx = cand_zx_t.numpy()

    def _score_all(queries: list[dict[str, Any]]) -> dict[str, Any]:
        sc: dict[str, list[np.ndarray]] = {
            "v1": [], "v80": [], "sgn_v2_cos": [], "sgn_v35_cos": [], "specmolgnn_v1": [],
            "xrank_cos": [], "xrank_full": [],
        }
        with torch.inference_mode():
            for q in queries:
                cidx = [smi_to_id[s] for s in q["cands"]]
                cidx_t = torch.tensor(cidx, dtype=torch.long, device=dev)
                cidx_cpu = torch.tensor(cidx, dtype=torch.long)
                for mname, (kc, net, cz) in kit_loaded.items():
                    recs = [kit_featurize_spectrum(s["mz"], s["it"], s["prec"], kc["max_peaks"]) + kit_metadata(s["prec"], s["adduct"], s["mode"], s["ce"]) for s in q["spectra"]]
                    tx = torch.from_numpy(np.stack([r[0] for r in recs])).to(dev)
                    tl = torch.tensor([r[1] for r in recs], dtype=torch.long, device=dev)
                    tm = torch.from_numpy(np.stack([r[2] for r in recs])).to(dev)
                    ta = torch.tensor([r[3] for r in recs], dtype=torch.long, device=dev)
                    zq, pq = net.encode_spectra(tx, tl, tm, ta)
                    zq, pq = zq.mean(0), pq.mean(0)
                    cf = t_kit_fps[cidx_t]
                    sc[mname].append(((cz[cidx_t] @ zq) / kc["temperature"] + kc["fp_score_weight"] * (cf @ pq) / kc["fp_bits"]).cpu().numpy().astype(np.float64))

                recs2 = q["spectra"][:12]
                s2n = len(recs2)
                mz2 = np.zeros((1, s2n, V2_MAX_PEAKS, 2), dtype=np.float32)
                mt2 = np.zeros((1, s2n, V2_META_DIM), dtype=np.float32)
                ad2 = np.zeros((1, s2n), dtype=np.int64)
                pl2 = np.zeros((1, s2n), dtype=np.int64)
                sv2 = np.ones((1, s2n), dtype=bool)
                for si, s in enumerate(recs2):
                    f = featurize_spectrum_compact(s["mz"], s["it"], s["prec"], s["nm"], s["adduct"], ce_ev=s["ce"], polarity=s["mode"])
                    mz2[0, si], mt2[0, si], ad2[0, si], pl2[0, si] = f["peaks_mz_it"], f["meta"], f["adduct_id"], f["peak_len"]
                pk2 = expand_peaks_torch(torch.from_numpy(mz2).to(dev), torch.from_numpy(mt2).to(dev), torch.from_numpy(pl2).to(dev))
                z2 = sgn2.encode_spectra(pk2, torch.from_numpy(mt2).to(dev), torch.from_numpy(ad2).to(dev), torch.from_numpy(pl2).to(dev), torch.from_numpy(sv2).to(dev))["z_spec"][0].cpu().numpy()
                sc["sgn_v2_cos"].append((cand_z2[cidx] @ z2).astype(np.float64))

                mz3 = np.zeros((1, s2n, MAX_PEAKS), dtype=np.float32)
                it3 = np.zeros((1, s2n, MAX_PEAKS), dtype=np.int32)
                mt3 = np.zeros((1, s2n, META_DIM), dtype=np.float32)
                ad3 = np.zeros((1, s2n), dtype=np.int64)
                pl3 = np.zeros((1, s2n), dtype=np.int64)
                for si, s in enumerate(recs2):
                    f = featurize_spectrum_v3(s["mz"], s["it"], s["prec"], s["nm"], s["adduct"], ce_ev=s["ce"], polarity=s["mode"])
                    mz3[0, si], it3[0, si], mt3[0, si], ad3[0, si], pl3[0, si] = f["peaks_mz"], f["peaks_it_u16"].astype(np.int32), f["meta"], f["adduct_id"], f["peak_len"]
                t_mt3, t_ad3, t_pl3, t_sv3 = torch.from_numpy(mt3).to(dev), torch.from_numpy(ad3).to(dev), torch.from_numpy(pl3).to(dev), torch.from_numpy(sv2).to(dev)
                pk3 = expand_peaks_v3_torch(torch.from_numpy(mz3).to(dev), torch.from_numpy(it3).to(dev), t_mt3, t_pl3)
                z35 = sgn35.encode_spectra(pk3, t_mt3, t_ad3, t_pl3, t_sv3)["z_spec"][0].cpu().numpy()
                sc["sgn_v35_cos"].append((cand_z35[cidx] @ z35).astype(np.float64))
                zg = gnn.encode_spectra(pk3, t_mt3, t_ad3, t_pl3, t_sv3)["z_spec"][0].cpu().numpy()
                sc["specmolgnn_v1"].append((cand_zg[cidx] @ zg).astype(np.float64))

                xout = xrank.encode_spectra(pk3, t_mt3, t_ad3, t_pl3, t_sv3)
                zx = xout["z_spec"][0]
                qsx = xout["q_slots"][0]
                sc["xrank_cos"].append((cand_zx[cidx] @ zx.cpu().numpy()).astype(np.float64))
                sc_xf = xrank.pair_head.score_query_candidates(
                    qsx, cand_sx_t[cidx_cpu].to(dev), zx, cand_zx_t[cidx_cpu].to(dev), chunk_size=1024
                ).cpu().numpy().astype(np.float64)
                sc["xrank_full"].append(sc_xf)

        res: dict[str, Any] = {}
        for k, v in sc.items():
            res[k] = _eval_scores(queries, v)

        # Compare D1, D2, and Phase E 6-model ensembles (v1, v80, v2, v35, gnn, xrank_full)
        combos = {
            "stage4_d1_20_20_35_25_00_00": (0.20, 0.20, 0.35, 0.25, 0.00, 0.00),
            "stage4_d2_20_15_30_20_15_00": (0.20, 0.15, 0.30, 0.20, 0.15, 0.00),
            "stage4_e_15_15_25_15_10_20": (0.15, 0.15, 0.25, 0.15, 0.10, 0.20),
            "stage4_e_15_10_25_15_10_25": (0.15, 0.10, 0.25, 0.15, 0.10, 0.25),
            "stage4_e_15_10_25_10_10_30": (0.15, 0.10, 0.25, 0.10, 0.10, 0.30),
            "stage4_e_15_15_25_10_10_25": (0.15, 0.15, 0.25, 0.10, 0.10, 0.25),
            "stage4_e_12_12_24_12_10_30": (0.12, 0.12, 0.24, 0.12, 0.10, 0.30),
            "stage4_e_15_15_20_10_10_30": (0.15, 0.15, 0.20, 0.10, 0.10, 0.30),
            "stage4_e_10_10_25_10_10_35": (0.10, 0.10, 0.25, 0.10, 0.10, 0.35),
        }
        for cname, (w1, w80, w2, w35, wg, wx) in combos.items():
            ens = [
                w1 * _zs(a) + w80 * _zs(b) + w2 * _zs(c) + w35 * _zs(d) + wg * _zs(e) + wx * _zs(f)
                for a, b, c, d, e, f in zip(sc["v1"], sc["v80"], sc["sgn_v2_cos"], sc["sgn_v35_cos"], sc["specmolgnn_v1"], sc["xrank_full"])
            ]
            res[cname] = _eval_scores(queries, ens)
        return res

    report = {
        "benchA_unseen_msnlib": _score_all(bench_a),
        "benchB_c2_fold0_disjoint": _score_all(bench_b),
        "benchC_c3_scaffold_disjoint": _score_all(bench_c),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
