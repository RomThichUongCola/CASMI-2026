"""Evaluate a SpecGraphNet-v3 checkpoint on the exact 3 leak-free benchmarks vs public scorers & SGN-v2."""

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
    SpecGraphNetV3,
    expand_mol_feat_v3_torch,
    expand_peaks_v3_torch,
    featurize_molecule_v3,
    featurize_spectrum_v3,
)
from scripts.bench_scorers_h2h import ADDUCT_DELTAS, SpectrumCandidateModel, _eval_scores, _parse_ce, _zs, kit_featurize_spectrum, kit_metadata
from scripts.bench_scorers_leakfree import _build_isomer_cands, _parse_csv_floats


def _v3_mol_worker(smi: str):
    r = featurize_molecule_v3(smi)
    if r is None:
        return None
    return r["fp_r2_u8"], r["fp_r3_pack"], r["fp_ap_pack"], r["maccs_desc_fp16"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="artifacts/specgraphnet_v3/specgraphnet_v3_fold0.pt")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="artifacts/phase_a/sgn_v3_leakfree.json")
    args = ap.parse_args()

    t0 = time.time()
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

    rng = np.random.default_rng(20261126)

    # Bench A: unseen msnlib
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
    if args.smoke:
        bench_a, bench_b, bench_c = bench_a[:5], bench_b[:5], bench_c[:5]

    all_smis = sorted({s for q in bench_a + bench_b + bench_c for s in q["cands"]})
    smi_to_id = {s: i for i, s in enumerate(all_smis)}
    ns = len(all_smis)
    r2_u8 = np.zeros((ns, 4096), dtype=np.uint8)
    r3_pk = np.zeros((ns, 256), dtype=np.uint8)
    ap_pk = np.zeros((ns, 256), dtype=np.uint8)
    md_fp16 = np.zeros((ns, 186), dtype=np.float16)
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, res in enumerate(ex.map(_v3_mol_worker, all_smis, chunksize=128)):
            if res is not None:
                r2_u8[i], r3_pk[i], ap_pk[i], md_fp16[i] = res

    sgn3 = SpecGraphNetV3().to(dev)
    if not args.smoke:
        ckpt = torch.load(args.ckpt, map_location=dev, weights_only=True)
        sgn3.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()}, strict=True)
    sgn3.eval()

    with torch.inference_mode():
        cz3_l = []
        for st in range(0, ns, 512):
            ed = min(st + 512, ns)
            mf, _, _ = expand_mol_feat_v3_torch(
                torch.from_numpy(r2_u8[st:ed]).to(dev), torch.from_numpy(r3_pk[st:ed]).to(dev),
                torch.from_numpy(ap_pk[st:ed]).to(dev), torch.from_numpy(md_fp16[st:ed]).to(dev),
            )
            cz3_l.append(sgn3.encode_molecules(mf).cpu().numpy())
        cand_z3 = np.concatenate(cz3_l, axis=0)

    def _score_v3(queries: list[dict[str, Any]]) -> list[np.ndarray]:
        ql = []
        with torch.inference_mode():
            for q in queries:
                recs = q["spectra"][:6]
                s_n = len(recs)
                mz = np.zeros((1, s_n, MAX_PEAKS), dtype=np.float32)
                it = np.zeros((1, s_n, MAX_PEAKS), dtype=np.int32)
                mt = np.zeros((1, s_n, META_DIM), dtype=np.float32)
                ad = np.zeros((1, s_n), dtype=np.int64)
                pl = np.zeros((1, s_n), dtype=np.int64)
                sv = np.ones((1, s_n), dtype=bool)
                for si, s in enumerate(recs):
                    f = featurize_spectrum_v3(s["mz"], s["it"], s["prec"], s["nm"], s["adduct"], ce_ev=s["ce"], polarity=s["mode"])
                    mz[0, si], it[0, si], mt[0, si], ad[0, si], pl[0, si] = f["peaks_mz"], f["peaks_it_u16"].astype(np.int32), f["meta"], f["adduct_id"], f["peak_len"]
                tpk = expand_peaks_v3_torch(torch.from_numpy(mz).to(dev), torch.from_numpy(it).to(dev), torch.from_numpy(mt).to(dev), torch.from_numpy(pl).to(dev))
                z_spec = sgn3.encode_spectra(tpk, torch.from_numpy(mt).to(dev), torch.from_numpy(ad).to(dev), torch.from_numpy(pl).to(dev), torch.from_numpy(sv).to(dev))["z_spec"][0].cpu().numpy()
                cidx = [smi_to_id[s] for s in q["cands"]]
                ql.append((cand_z3[cidx] @ z_spec).astype(np.float64))
        return ql

    out = {
        "benchA_unseen_msnlib": {"sgn_v3_cos": _eval_scores(bench_a, _score_v3(bench_a))},
        "benchB_c2_fold0_disjoint": {"sgn_v3_cos": _eval_scores(bench_b, _score_v3(bench_b))},
        "benchC_c3_scaffold_disjoint": {"sgn_v3_cos": _eval_scores(bench_c, _score_v3(bench_c))},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    if not args.smoke and Path("artifacts/phase_a/h2h_leakfree.json").is_file():
        prev = json.loads(Path("artifacts/phase_a/h2h_leakfree.json").read_text())
        for k in ("benchA_unseen_msnlib", "benchB_c2_fold0_disjoint", "benchC_c3_scaffold_disjoint"):
            out[k]["prev_sgn_v2_cos"] = prev[k]["single"]["sgn_v2_cos"]
            out[k]["prev_x1full"] = prev[k]["single"]["x1full [REFIT]"]
            out[k]["prev_v1_v80"] = prev[k]["ensembles"]["v1+v80 (50/50)"]
        Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
