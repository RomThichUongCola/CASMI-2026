"""100% Leak-Free Head-to-Head Benchmark:
- Bench A: 56 unseen msnlib molecules (0% leakage for ALL 5 models incl. x1full & bgunshui_v2)
- Bench B: 300 Fold-0 Class-2 strict NP (0% leakage for SGN-v2, sanpier_v1, popwenman_v80)
- Bench C: 250 Class-3 scaffold-disjoint novel NP (0% leakage for SGN-v2, sanpier_v1, popwenman_v80)
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from casmi.specgraphnet import (
    FP_DIM,
    MAX_PEAKS,
    META_DIM,
    MOL_FEAT_DIM,
    SpecGraphNet,
    expand_peaks_torch,
    featurize_spectrum_compact,
)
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


def _parse_csv_floats(val: Any) -> np.ndarray:
    if isinstance(val, str):
        return np.fromstring(val, sep=",", dtype=np.float32)
    return np.asarray(val, dtype=np.float32)


def _build_isomer_cands(
    rng: np.random.Generator,
    qm: float,
    qf: str,
    truth_smi: str,
    truth_ik14: str,
    st_masses: np.ndarray,
    st_keys: np.ndarray,
    st_smis: np.ndarray,
    st_forms: np.ndarray,
    max_cands: int = 50,
) -> tuple[list[str], int] | None:
    tol = qm * 15e-6
    lo = int(np.searchsorted(st_masses, qm - tol, side="left"))
    hi = int(np.searchsorted(st_masses, qm + tol, side="right"))
    pool = [i for i in range(lo, hi) if st_keys[i] != truth_ik14 and st_forms[i] == qf]
    if len(pool) < 9:
        pool = [i for i in range(lo, hi) if st_keys[i] != truth_ik14]
    if len(pool) < 9:
        return None
    if len(pool) > max_cands - 1:
        pool = rng.choice(pool, size=max_cands - 1, replace=False).tolist()
    cands = [truth_smi] + [st_smis[i] for i in pool]
    idx = np.arange(len(cands))
    rng.shuffle(idx)
    cands = [cands[i] for i in idx]
    t_pos = int(np.flatnonzero(idx == 0)[0])
    return cands, t_pos


def main() -> None:
    t0 = time.time()
    out_dir = Path("artifacts/phase_a")
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    structures = pd.read_parquet(
        "data/external/casmi26_panel/casmi26-identity-disjoint-validation-folds/structures.parquet"
    ).drop_duplicates("inchikey14").reset_index(drop=True)
    tr_keys = set(structures["inchikey14"].astype(str))
    order = np.argsort(structures["mono_mass"].to_numpy(dtype=np.float64))
    st_masses = structures["mono_mass"].to_numpy(dtype=np.float64)[order]
    st_keys = structures["inchikey14"].astype(str).to_numpy()[order]
    st_smis = structures["smiles"].astype(str).to_numpy()[order]
    st_forms = structures["formula"].astype(str).to_numpy()[order]

    excl_df = pd.read_parquet("artifacts/np_benchmark/np_benchmark_exclude_keys.parquet")
    excl_mask = (excl_df["in_c2"] & (excl_df["fold_identity"] == 0)) | excl_df["in_c3"] | excl_df["in_c3_proxy"]
    excl_keys = set(excl_df.loc[excl_mask, "inchikey14"].astype(str))

    rng = np.random.default_rng(20261126)

    # Bench A: 56 unseen msnlib molecules
    msn = pd.read_parquet("data/external/msnlib/msnlib_ms2.parquet")
    msn["ik14"] = msn["inchikey"].astype(str).str[:14]
    msn_unseen = msn.loc[~msn["ik14"].isin(tr_keys)].copy()
    assert len(set(msn_unseen["ik14"]) & tr_keys) == 0, "Leakage in Bench A!"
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
            mzs = _parse_csv_floats(r.mzs)
            its = _parse_csv_floats(r.intensities)
            if len(mzs) < 3:
                continue
            ce_arr = _parse_csv_floats(r.collision_energy) if pd.notna(r.collision_energy) else np.array([])
            ce_v = float(ce_arr.mean()) if len(ce_arr) else None
            delta = ADDUCT_DELTAS.get(str(r.adduct), 1.007276 if str(r.ionmode).lower().startswith("p") else -1.007276)
            specs.append({
                "mz": mzs, "it": its, "prec": float(r.precursor_mz),
                "nm": float(r.precursor_mz) - delta, "adduct": str(r.adduct),
                "mode": str(r.ionmode), "ce": ce_v,
            })
        if specs:
            bench_a.append({"key": str(ik14), "cands": cands, "true_pos": t_pos, "spectra": specs[:12]})

    # Bench B (Fold-0 C2) & Bench C (Class-3 scaffold-disjoint)
    def _load_np_bench(mols_path: str, spec_path: str, limit: int, fold0_only: bool = False) -> list[dict[str, Any]]:
        mdf = pd.read_parquet(mols_path)
        if fold0_only:
            mdf = mdf.loc[mdf["fold_identity"] == 0]
        mdf = mdf.head(limit).reset_index(drop=True)
        assert set(mdf["inchikey14"].astype(str)).issubset(excl_keys), f"Non-excluded key in {mols_path}!"
        sdf = pd.read_parquet(spec_path)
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
            specs = [{
                "mz": sr.ms2_mzs, "it": sr.ms2_normalized_intensities, "prec": float(sr.precursor_mz),
                "nm": float(r.mono_mass), "adduct": str(sr.adduct), "mode": str(sr.ionization_mode),
                "ce": _parse_ce(sr.collision_energy_ev),
            } for sr in grp.itertuples(index=False)]
            if specs:
                out.append({"key": ik14, "cands": cands, "true_pos": t_pos, "spectra": specs})
        return out

    bench_b = _load_np_bench("artifacts/np_benchmark/np_class2_strict_mols.parquet", "artifacts/np_benchmark/np_class2_strict_spectra.parquet", 300, fold0_only=True)
    bench_c = _load_np_bench("artifacts/np_benchmark/np_class3_strict_mols.parquet", "artifacts/np_benchmark/np_class3_strict_spectra.parquet", 250, fold0_only=False)
    print(f"[leakfree] BenchA(unseen msnlib)={len(bench_a)}, BenchB(C2 fold0)={len(bench_b)}, BenchC(C3 disjoint)={len(bench_c)}", flush=True)

    all_smiles = sorted({s for q in bench_a + bench_b + bench_c for s in q["cands"]})
    smi_to_id = {s: i for i, s in enumerate(all_smiles)}
    n_smi = len(all_smiles)
    kit_fps = np.zeros((n_smi, 2048), dtype=np.float32)
    sgn_feats = np.zeros((n_smi, MOL_FEAT_DIM), dtype=np.float32)
    sgn_fps = np.zeros((n_smi, FP_DIM), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker) as ex:
        for i, (kfp, mf, sfp) in enumerate(ex.map(_featurize_cand_worker, all_smiles, chunksize=128)):
            if kfp is not None:
                kit_fps[i], sgn_feats[i], sgn_fps[i] = kfp, mf, sfp

    models = {
        "sanpier_v1": (
            "artifacts/public_scorers/sanpier_v1/casmi_spectrum_model_v1/config.json",
            "artifacts/public_scorers/sanpier_v1/casmi_spectrum_model_v1/best_validation_model.pt",
        ),
        "popwenman_v80_best": (
            "artifacts/scorer_v80_output/casmi_spectrum_model_ours_v80/config_used.json",
            "artifacts/scorer_v80_output/casmi_spectrum_model_ours_v80/best_validation_model.pt",
        ),
        "bgunshui_v2 [REFIT]": (
            "artifacts/public_scorers/bgunshui_v2/config_used.json",
            "artifacts/public_scorers/bgunshui_v2/final_model.pt",
        ),
        "x1full [REFIT]": (
            "artifacts/public_scorers/x1full/config_used.json",
            "artifacts/public_scorers/x1full/final_model.pt",
        ),
    }

    sgn = SpecGraphNet().to(dev)
    sgn.load_state_dict({k: v.float() for k, v in torch.load("artifacts/specgraphnet_v2/specgraphnet_v2_fold0.pt", map_location=dev, weights_only=True)["state_dict"].items()}, strict=True)
    sgn.eval()
    t_kit_fps = torch.from_numpy(kit_fps).to(dev)
    t_sgn_feats = torch.from_numpy(sgn_feats).to(dev)
    t_sgn_fps = torch.from_numpy(sgn_fps).to(dev)

    # Pre-encode all molecules once per model
    cand_z_kit: dict[str, torch.Tensor] = {}
    kit_nets: dict[str, tuple[SpectrumCandidateModel, dict[str, Any]]] = {}
    with torch.inference_mode():
        for mname, (cfg_p, pt_p) in models.items():
            kc = json.loads(Path(cfg_p).read_text())
            net = SpectrumCandidateModel(kc).to(dev)
            net.load_state_dict(torch.load(pt_p, map_location=dev, weights_only=True)["state_dict"])
            net.eval()
            kit_nets[mname] = (net, kc)
            cand_z_kit[mname] = torch.cat([net.encode_molecules(t_kit_fps[st : st + 1024]) for st in range(0, n_smi, 1024)], dim=0)
        cand_z_sgn = torch.cat([sgn.encode_molecules(t_sgn_feats[st : st + 512]) for st in range(0, n_smi, 512)], dim=0)

    def _run_bench(queries: list[dict[str, Any]]) -> dict[str, Any]:
        raw: dict[str, list[np.ndarray]] = {}
        with torch.inference_mode():
            for mname, (net, kc) in kit_nets.items():
                ql = []
                for q in queries:
                    recs = [kit_featurize_spectrum(s["mz"], s["it"], s["prec"], kc["max_peaks"]) + kit_metadata(s["prec"], s["adduct"], s["mode"], s["ce"]) for s in q["spectra"]]
                    tx = torch.from_numpy(np.stack([r[0] for r in recs])).to(dev)
                    tl = torch.tensor([r[1] for r in recs], dtype=torch.long, device=dev)
                    tm = torch.from_numpy(np.stack([r[2] for r in recs])).to(dev)
                    ta = torch.tensor([r[3] for r in recs], dtype=torch.long, device=dev)
                    zq, pq = net.encode_spectra(tx, tl, tm, ta)
                    zq, pq = zq.mean(0), pq.mean(0)
                    cidx = torch.tensor([smi_to_id[s] for s in q["cands"]], dtype=torch.long, device=dev)
                    cf = t_kit_fps[cidx]
                    sc = ((cand_z_kit[mname][cidx] @ zq) / kc["temperature"] + kc["fp_score_weight"] * (cf @ pq) / kc["fp_bits"]).cpu().numpy().astype(np.float64)
                    ql.append(sc)
                raw[mname] = ql
            sc_cos_l, sc_fp_l, sc_comb_l = [], [], []
            for q in queries:
                recs = q["spectra"][:16]
                ns = len(recs)
                mz_it = np.zeros((1, ns, MAX_PEAKS, 2), dtype=np.float32)
                meta = np.zeros((1, ns, META_DIM), dtype=np.float32)
                add_id = np.zeros((1, ns), dtype=np.int64)
                plen = np.zeros((1, ns), dtype=np.int64)
                sval = np.ones((1, ns), dtype=bool)
                for si, s in enumerate(recs):
                    f = featurize_spectrum_compact(s["mz"], s["it"], s["prec"], s["nm"], s["adduct"], ce_ev=s["ce"], polarity=s["mode"])
                    mz_it[0, si], meta[0, si], add_id[0, si], plen[0, si] = f["peaks_mz_it"], f["meta"], f["adduct_id"], f["peak_len"]
                t_pk = expand_peaks_torch(torch.from_numpy(mz_it).to(dev), torch.from_numpy(meta).to(dev), torch.from_numpy(plen).to(dev))
                out = sgn.encode_spectra(t_pk, torch.from_numpy(meta).to(dev), torch.from_numpy(add_id).to(dev), torch.from_numpy(plen).to(dev), torch.from_numpy(sval).to(dev))
                z_spec, fp_prob = out["z_spec"][0], torch.sigmoid(out["fp_logits"])[0:1]
                cidx = torch.tensor([smi_to_id[s] for s in q["cands"]], dtype=torch.long, device=dev)
                sc_cos = (cand_z_sgn[cidx] @ z_spec).cpu().numpy().astype(np.float64)
                cf = t_sgn_fps[cidx]
                inter = (cf * fp_prob).sum(dim=-1)
                sc_fp = (inter / (cf.sum(dim=-1) + fp_prob.sum() - inter + 1e-6)).cpu().numpy().astype(np.float64)
                sc_cos_l.append(sc_cos)
                sc_fp_l.append(sc_fp)
                sc_comb_l.append(_zs(sc_cos) + 0.5 * _zs(sc_fp))
            raw["sgn_v2_cos"] = sc_cos_l
            raw["sgn_v2_fp"] = sc_fp_l
            raw["sgn_v2_comb"] = sc_comb_l

        res = {"single": {k: _eval_scores(queries, v) for k, v in raw.items()}, "ensembles": {}}
        ens = {
            "x1full+sgn_v2_cos (50/50)": [("x1full [REFIT]", 0.5), ("sgn_v2_cos", 0.5)],
            "v1+v80 (50/50)": [("sanpier_v1", 0.5), ("popwenman_v80_best", 0.5)],
            "v1+v80+sgn_v2_cos": [("sanpier_v1", 0.25), ("popwenman_v80_best", 0.25), ("sgn_v2_cos", 0.5)],
        }
        for ename, terms in ens.items():
            ql = [sum(w * _zs(raw[m][qi]) for m, w in terms) for qi in range(len(queries))]
            res["ensembles"][ename] = _eval_scores(queries, ql)
        return res

    report = {
        "benchA_unseen_msnlib": _run_bench(bench_a),
        "benchB_c2_fold0_disjoint": _run_bench(bench_b),
        "benchC_c3_scaffold_disjoint": _run_bench(bench_c),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "h2h_leakfree.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
