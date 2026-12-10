#!/usr/bin/env python3
"""Score FPNet@101..200 on the 59 misses with NegGL, GL_ft soup5, ICE_ft soup5, and 5f-Contr FIORA."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/workspace/fiora_train")
from score_h21_neggl_and_100 import score_neggl


def main():
    t0 = time.time()
    dev = torch.device("cuda")
    test = pd.read_parquet("/workspace/fiora_train/val_test.parquet")
    spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test.groupby("molecule_id", sort=False)}
    spec_df_by_mid = {str(m): g for m, g in test.groupby("molecule_id", sort=False)}

    df200 = pd.read_parquet("/workspace/fiora_train/top200_59misses_v5.parquet")
    df_sub = df200[(df200["win"] == "[-3.5,+5.0]ppm") & (df200["form"] == False) & (df200["rank"] > 100) & (df200["rank"] <= 200)]
    c200 = {str(m): g.sort_values("rank")["smiles"].tolist() for m, g in df_sub.groupby("mid")}
    print(f"[H21-200] mols={len(c200)} pairs={sum(len(v) for v in c200.values())}", flush=True)

    out = {"ng": score_neggl(c200, spec_by_mid, dev), "gl_ft": {}, "ice_ft": {}, "f5_con": {}}
    print(f"[H21-200] NegGL scored={len(out['ng'])} in {time.time()-t0:.1f}s", flush=True)

    from finetune_glacier_infonce import init_glacier_env
    gl = init_glacier_env("/workspace/gl_pkg")
    gl.COV = ("[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+")
    ALIAS = {"[M-2H2O+H]+": "[M-H4O2+H]+"}
    plans, jobs, cmap = {}, set(), {}
    for mid, cs in c200.items():
        g = spec_df_by_mid.get(mid)
        if g is None:
            continue
        c_ok = []
        for s in cs:
            if s not in cmap:
                cmap[s] = s if gl.smiles_ok(s)[0] else None
            if cmap[s]:
                c_ok.append(s)
        sps = []
        for r in g.itertuples():
            ad = ALIAS.get(str(r.adduct), str(r.adduct))
            if ad not in gl.COV:
                continue
            sps.append({
                "mz": np.asarray(r.ms2_mzs, float).tolist(),
                "it": np.asarray(r.ms2_normalized_intensities, float).tolist(),
                "prec": float(r.precursor_mz), "adduct": ad, "mode": +1,
                "instrument": str(getattr(r, "instrument_type", "QTOF")),
                "ce_ev": np.atleast_1d(np.asarray(r.collision_energy_ev, float)).tolist(),
                "ce_orig": str(getattr(r, "collision_energy_orig", "")),
                "ce_units": str(getattr(r, "collision_energy_units", "eV")),
            })
        pl = gl.molecule_plan({"spectra": sps})
        if pl and c_ok:
            plans[mid] = (pl, cs, c_ok)
            jobs |= gl.molecule_jobs(pl, c_ok)
    m_gl = gl.load_model("/workspace/gl_pkg", "cuda", print)
    m_gl.load_state_dict(torch.load("/workspace/fiora_train/out/glacier_h20_soup5_inten_fp32.pt", map_location="cuda", weights_only=True), strict=False)
    m_gl.eval()
    pr_gl = gl.Predictor(m_gl, "cuda", 32, print)
    pr_gl.predict(sorted(jobs), time.time() + 1200)
    for mid, (pl, cs, c_ok) in plans.items():
        sc = gl.score_molecule(pl, c_ok, pr_gl.cache)
        out["gl_ft"][mid] = {s: sc.get(s) for s in cs}
    print(f"[H21-200] GL_ft scored={len(out['gl_ft'])} in {time.time()-t0:.1f}s", flush=True)
    del m_gl, pr_gl
    torch.cuda.empty_cache()

    for _k in [k for k in sys.modules if k.split(".")[0] == "ms_pred"]:
        del sys.modules[_k]
    from finetune_iceberg_infonce import init_iceberg_env
    ice = init_iceberg_env("/workspace/ice_pkg")
    ice.COV = ("[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+")
    plans_i, jobs_i, okm = {}, set(), {}
    for mid, cs in c200.items():
        g = spec_df_by_mid.get(mid)
        if g is None:
            continue
        c_ok = []
        for s in cs:
            if s not in okm:
                okm[s] = ice.smiles_ok(s)[0]
            if okm[s]:
                c_ok.append(s)
        sps = []
        for r in g.itertuples():
            ad = ALIAS.get(str(r.adduct), str(r.adduct))
            if ad not in ice.COV:
                continue
            sps.append({
                "mz": np.asarray(r.ms2_mzs, float).tolist(),
                "it": np.asarray(r.ms2_normalized_intensities, float).tolist(),
                "prec": float(r.precursor_mz), "adduct": ad, "mode": +1,
                "instrument": str(getattr(r, "instrument_type", "QTOF")),
                "ce_ev": np.atleast_1d(np.asarray(r.collision_energy_ev, float)).tolist(),
                "ce_orig": str(getattr(r, "collision_energy_orig", "")),
                "ce_units": str(getattr(r, "collision_energy_units", "eV")),
            })
        pl = ice.molecule_plan({"spectra": sps})
        if pl and c_ok:
            plans_i[mid] = (pl, cs, c_ok)
            jobs_i |= ice.molecule_jobs(pl, c_ok)
    m_ic = ice.load_model("/workspace/ice_pkg", "cuda", print)
    m_ic.inten_model_obj.load_state_dict(torch.load("/workspace/fiora_train/out/iceberg_h20_soup5_inten_fp32.pt", map_location="cuda", weights_only=True), strict=True)
    m_ic.eval()
    pr_ic = ice.Predictor(m_ic, "cuda", 32, print)
    pr_ic.predict(sorted(jobs_i), time.time() + 1200)
    for mid, (pl, cs, c_ok) in plans_i.items():
        sc = ice.score_molecule(pl, c_ok, pr_ic.cache)
        out["ice_ft"][mid] = {s: sc.get(s) for s in cs}
    print(f"[H21-200] ICE_ft scored={len(out['ice_ft'])} in {time.time()-t0:.1f}s", flush=True)
    del m_ic, pr_ic
    torch.cuda.empty_cache()

    sys.path.insert(0, "/workspace/fiora/source")
    sys.path.insert(0, "/workspace/fiora")
    sys.path.insert(0, "/workspace/fiora/scorer")
    sys.path.insert(0, "/workspace/fiora_site")
    import fiora_score as fs
    from fiora.GNN.FioraModel import FioraModel
    fs.setup(device="cuda")
    base_pt = str(list(Path("/workspace/fiora").rglob("fiora_OS_v1.0.0_state.pt"))[0]).replace("_state.pt", ".pt")
    f_mods = []
    for k in range(5):
        m = FioraModel.load_from_state_dict(base_pt).eval().to("cuda")
        m.load_state_dict(torch.load(f"/workspace/fiora_train/out/h20_5fold/fiora_h20_f{k}_contrastive_fp16.pt", map_location="cuda", weights_only=False), strict=False)
        f_mods.append(m)
    for gi, (mid, cs) in enumerate(c200.items()):
        g = spec_df_by_mid.get(mid)
        if g is None:
            continue
        out["f5_con"][mid] = {}
        specs = []
        for r in g.itertuples():
            if r.adduct not in fs.MODES:
                continue
            ev = fs.energy_ev(r.collision_energy_ev)
            if ev is None:
                continue
            mz, it = fs._clean(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
            if len(mz):
                specs.append((r.adduct, ev, mz, it))
        conds = sorted({(a, e) for a, e, _, _ in specs})
        if not conds:
            continue
        for smi in cs:
            m_obj = fs.make_metabolite(smi, *conds[0])
            if m_obj is None:
                continue
            try:
                sims = [[] for _ in range(5)]
                for adduct, ev in conds:
                    m_obj.add_metadata(fs._meta(adduct, ev), fs._S["setup_enc"], fs._S["rt_enc"])
                    preds = []
                    with torch.no_grad():
                        for mod in f_mods:
                            so = fs._S["sim"].simulate_and_score(m_obj, mod, "compiled_probsALL", query_peaks=None)["sim_peaks"]
                            pm, pi = np.asarray(so["mz"], float), np.asarray(so["intensity"], float)
                            o = np.argsort(pm)
                            preds.append((pm[o], pi[o]))
                    for a_s, e_s, mz_s, it_s in specs:
                        if a_s == adduct and e_s == ev:
                            for mi, (pm, pi) in enumerate(preds):
                                sims[mi].append(fs.entropy_sim(mz_s, it_s, pm, pi))
                out["f5_con"][mid][smi] = float(np.mean([np.mean(sims[k]) for k in range(5)]))
            except Exception:
                continue
        if (gi + 1) % 20 == 0:
            print(f"[H21-200] FIORA {gi+1}/{len(c200)} ({time.time()-t0:.1f}s)", flush=True)

    json.dump(out, open("/workspace/fiora_train/out/h21_fp101_200_scores.json", "w"))
    print(f"[H21-200] DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
