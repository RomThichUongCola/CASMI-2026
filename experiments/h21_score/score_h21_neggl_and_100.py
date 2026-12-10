#!/usr/bin/env python3
"""Score H21 (FPNet@50 + FPNet@51..100) with 4xNeg-GLACIER, and FPNet@51..100 with GL_ft, ICE_ft, and 5f-Contr FIORA."""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")


def _feat_ng_worker(smi):
    sys.path.insert(0, "/workspace/c2c3_dev/runtime")
    sys.path.insert(0, "/workspace/c2c3_dev")
    from casmi.neg_glacier import featurize_neg_glacier
    try:
        return smi, featurize_neg_glacier(smi)
    except Exception:
        return smi, None


def score_neggl(cands_dict, spec_by_mid, dev):
    sys.path.insert(0, "/workspace/c2c3_dev/runtime")
    sys.path.insert(0, "/workspace/c2c3_dev")
    from casmi.mol2spec import map_adduct_id, map_inst_id
    from casmi.neg_glacier import NegGLACIERNet, spectral_entropy_sim, channel_mzs_from_frag_mass

    def is_neg(r):
        a = str(r.adduct).strip()
        return a.endswith("-") or "neg" in str(getattr(r, "ionization_mode", "")).lower()

    ckpts = [
        ("/workspace/c2c3_dev/ckpts/neg_glacier_v1/neg_glacier_v1_ema.pt", 0.20),
        ("/workspace/c2c3_dev/ckpts/neg_glacier_v2/neg_glacier_v2_ext_ema.pt", 0.25),
        ("/workspace/c2c3_dev/ckpts/neg_glacier_v3/neg_glacier_v3_entropy_ema.pt", 0.35),
        ("/workspace/c2c3_dev/ckpts/neg_glacier_v4/neg_glacier_v4_physfix_ema.pt", 0.20),
    ]
    nets = []
    for path, w in ckpts:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd = {k.replace("_orig_mod.", ""): v for k, v in ck.get("state_dict", ck).items()}
        d_model = int(sd["sub_head.weight"].shape[1])
        d_cond = int(sd["nl_head.weight"].shape[1]) - d_model
        na = sum(1 for k in sd if k.startswith("atom_layers.") and k.endswith(".norm1.weight"))
        nfl = sum(1 for k in sd if k.startswith("frag_layers.") and k.endswith(".norm1.weight"))
        net = NegGLACIERNet(d_model=d_model, d_cond=d_cond, n_atom_layers=na, n_frag_layers=nfl, n_heads=8, dropout=0.10).to(dev)
        net.load_state_dict(sd, strict=True)
        net.eval()
        nets.append((net, w))

    rows_all = []
    for mid, cs in cands_dict.items():
        if any(is_neg(r) for r in spec_by_mid.get(mid, [])):
            for s in cs:
                rows_all.append((mid, s))
    df = pd.DataFrame(rows_all, columns=["molecule_id", "smiles"])
    if df.empty:
        return {}
    uniq = df["smiles"].unique().tolist()
    smi_to_f = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for s, f in ex.map(_feat_ng_worker, uniq, chunksize=64):
            if f is not None:
                smi_to_f[s] = f
    smi_list = list(smi_to_f.keys())
    smi_to_idx = {s: i for i, s in enumerate(smi_list)}
    n_m = len(smi_list)
    AMP = torch.float32
    H_F = {}
    with torch.inference_mode():
        for ni, (net, _) in enumerate(nets):
            d_model = int(net.sub_head.weight.shape[1])
            hf_all = torch.empty((n_m, 96, d_model), dtype=AMP, device=dev)
            fv_all = torch.empty((n_m, 96), dtype=torch.bool, device=dev)
            for st in range(0, n_m, 128):
                ch = [smi_to_f[s] for s in smi_list[st : st + 128]]
                az = torch.from_numpy(np.stack([x["atom_z"] for x in ch])).to(dev)
                af = torch.from_numpy(np.stack([x["atom_feat"] for x in ch])).to(dev)
                bm = torch.from_numpy(np.stack([x["bond_mat"] for x in ch])).to(dev)
                na_t = torch.tensor([int(x["n_atoms"]) for x in ch], dtype=torch.long, device=dev)
                fb = torch.from_numpy(np.stack([x["frag_bits"] for x in ch])).to(dev)
                fp = torch.from_numpy(np.stack([x["frag_phys"] for x in ch])).to(dev)
                nf_t = torch.tensor([int(x["n_frags"]) for x in ch], dtype=torch.long, device=dev)
                hf, fv = net.encode_graph_and_frags(az, af, bm, na_t, fb, fp, nf_t)
                hf_all[st : st + len(ch)] = hf.to(AMP)
                fv_all[st : st + len(ch)] = fv
            H_F[ni] = (hf_all, fv_all)

    out = {}
    with torch.inference_mode():
        for mid, grp in df.groupby("molecule_id", sort=False):
            mid_s = str(mid)
            ns = [r for r in spec_by_mid.get(mid_s, []) if is_neg(r)]
            if not ns:
                continue
            smis = grp["smiles"].tolist()
            vpos = [p for p, s in enumerate(smis) if s in smi_to_idx]
            if not vpos:
                continue
            mi_t = torch.tensor([smi_to_idx[smis[p]] for p in vpos], dtype=torch.long, device=dev)
            B = len(vpos)
            sim_sum = np.zeros(B, dtype=np.float64)
            sim_cnt = np.zeros(B, dtype=np.int32)
            for r in ns:
                q_mz = np.asarray(r.ms2_mzs, dtype=np.float64)
                q_it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
                pmz = float(r.precursor_mz)
                ok = np.isfinite(q_mz) & np.isfinite(q_it) & (q_it > 0.002) & (q_mz >= 40.0) & (q_mz <= pmz + 1.5)
                q_mz, q_it = q_mz[ok], q_it[ok]
                if len(q_mz) < 2:
                    continue
                ce_v = getattr(r, "collision_energy_ev", 25.0)
                ce_f = float(np.nanmean(ce_v)) if isinstance(ce_v, (list, np.ndarray)) and len(ce_v) > 0 else (float(ce_v) if np.isfinite(float(ce_v)) else 25.0)
                add_id = map_adduct_id(str(r.adduct))
                inst_id = map_inst_id(str(getattr(r, "instrument_type", "timsTOF")))
                preds = []
                wsum = 0.0
                for ni, (net, w) in enumerate(nets):
                    hf_all, fv_all = H_F[ni]
                    pr = net.forward_from_frags(
                        hf_all[mi_t], fv_all[mi_t],
                        torch.full((B,), add_id, dtype=torch.long, device=dev),
                        torch.full((B,), inst_id, dtype=torch.long, device=dev),
                        torch.full((B,), ce_f, dtype=torch.float32, device=dev),
                        torch.full((B,), pmz, dtype=torch.float32, device=dev),
                    ).float().cpu().numpy()
                    preds.append(w * pr)
                    wsum += w
                pred = sum(preds) / wsum
                for j, p in enumerate(vpos):
                    f = smi_to_f[smis[p]]
                    cmzs = channel_mzs_from_frag_mass(f["frag_mass"], float(f["prec_mass"]), pmz, int(f["n_frags"]))
                    p_int = pred[j] ** 2
                    keep = (cmzs >= 40.0) & (cmzs <= pmz + 1.5) & (p_int > 1e-4)
                    if keep.sum() < 2:
                        continue
                    pm_k, pi_k = cmzs[keep], p_int[keep]
                    if len(pm_k) > 100:
                        ti = np.argpartition(-pi_k, 100)[:100]
                        pm_k, pi_k = pm_k[ti], pi_k[ti]
                    sim_sum[j] += spectral_entropy_sim(q_mz, q_it, pm_k, pi_k, mz_tol=0.01, ppm_tol=20.0)
                    sim_cnt[j] += 1
            out[mid_s] = {smis[p]: float(sim_sum[j] / sim_cnt[j]) for j, p in enumerate(vpos) if sim_cnt[j] > 0}
    del nets, H_F
    torch.cuda.empty_cache()
    return out


def main():
    t0 = time.time()
    dev = torch.device("cuda")
    test = pd.read_parquet("/workspace/fiora_train/val_test.parquet")
    spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test.groupby("molecule_id", sort=False)}
    spec_df_by_mid = {str(m): g for m, g in test.groupby("molecule_id", sort=False)}

    c50 = json.load(open("/workspace/fiora_train/cands_h21_fp50.json"))
    df200 = pd.read_parquet("/workspace/fiora_train/top200_59misses_v5.parquet")
    df_51_100 = df200[(df200["win"] == "[-3.5,+5.0]ppm") & (df200["form"] == False) & (df200["rank"] > 50) & (df200["rank"] <= 100)]
    c100 = {str(m): g.sort_values("rank")["smiles"].tolist() for m, g in df_51_100.groupby("mid")}

    merged = {}
    for m in set(c50) | set(c100):
        merged[m] = list(dict.fromkeys(c50.get(m, []) + c100.get(m, [])))

    ng_out = score_neggl(merged, spec_by_mid, dev)
    json.dump(ng_out, open("/workspace/fiora_train/out/h21_neggl_scores.json", "w"))
    print(f"[H21-NegGL] scored={len(ng_out)} mols in {time.time()-t0:.1f}s", flush=True)

    # Score c100 (rank 51..100 of 59 misses) with GL_ft, ICE_ft, FIORA-Contr5f
    sys.path.insert(0, "/workspace/fiora_train")
    out100 = {"gl_ft": {}, "ice_ft": {}, "f5_con": {}}

    from finetune_glacier_infonce import init_glacier_env
    gl = init_glacier_env("/workspace/gl_pkg")
    gl.COV = ("[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+")
    ALIAS = {"[M-2H2O+H]+": "[M-H4O2+H]+"}
    plans, jobs, cmap = {}, set(), {}
    for mid, cs in c100.items():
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
        out100["gl_ft"][mid] = {s: sc.get(s) for s in cs}
    print(f"[H21-100] GL_ft scored={len(out100['gl_ft'])} in {time.time()-t0:.1f}s", flush=True)
    del m_gl, pr_gl
    torch.cuda.empty_cache()

    for _k in [k for k in sys.modules if k.split(".")[0] == "ms_pred"]:
        del sys.modules[_k]
    from finetune_iceberg_infonce import init_iceberg_env
    ice = init_iceberg_env("/workspace/ice_pkg")
    ice.COV = ("[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+")
    plans_i, jobs_i, okm = {}, set(), {}
    for mid, cs in c100.items():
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
        out100["ice_ft"][mid] = {s: sc.get(s) for s in cs}
    print(f"[H21-100] ICE_ft scored={len(out100['ice_ft'])} in {time.time()-t0:.1f}s", flush=True)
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
    for gi, (mid, cs) in enumerate(c100.items()):
        g = spec_df_by_mid.get(mid)
        if g is None:
            continue
        out100["f5_con"][mid] = {}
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
                out100["f5_con"][mid][smi] = float(np.mean([np.mean(sims[k]) for k in range(5)]))
            except Exception:
                continue
        if (gi + 1) % 20 == 0:
            print(f"[H21-100] FIORA {gi+1}/{len(c100)} ({time.time()-t0:.1f}s)", flush=True)

    json.dump(out100, open("/workspace/fiora_train/out/h21_fp51_100_scores.json", "w"))
    print(f"[H21-100] DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
