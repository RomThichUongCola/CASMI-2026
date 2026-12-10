#!/usr/bin/env python3
"""Build kaggle/phase-h21-0531-clean (0.531 base + clean H21 FPNet@50 Rank-2 rescue, ZERO changes to Rank 1 or R2-25)."""
import json
from pathlib import Path

P2_H21_SUB = '''import json, sys, time, types, torch
in_mols = json.load(open("/kaggle/working/h21_p2_in.json"))
gl_pkg, ice_pkg, gl_pt, ice_pt, site_dir = sys.argv[1:6]
dev = "cuda" if torch.cuda.is_available() else "cpu"
try:
    sys.path.insert(0, gl_pkg)
    import gl_runner as gl
    gl.setup_env(types.SimpleNamespace(pkg=gl_pkg, site=site_dir, wheels=None, any_rdkit=True), print)
    gl.COV = ("[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+")
    m_gl = gl.load_model(gl_pkg, dev, print)
    m_gl.load_state_dict(torch.load(gl_pt, map_location="cpu", weights_only=True), strict=False)
    m_gl.eval()
    plans, jobs, cmap = {}, set(), {}
    for mol in in_mols:
        mid, cs = mol["mid"], mol["cands"]
        c_ok = []
        for s in cs:
            if s not in cmap:
                cmap[s] = s if gl.smiles_ok(s)[0] else None
            if cmap[s]:
                c_ok.append(s)
        pl = gl.molecule_plan(mol)
        if pl and c_ok:
            plans[mid] = (pl, cs, c_ok)
            jobs |= gl.molecule_jobs(pl, c_ok)
    pr = gl.Predictor(m_gl, dev, 32, print)
    pr.predict(sorted(jobs), time.time() + 900)
    out_gl = {mid: {s: gl.score_molecule(pl, c_ok, pr.cache).get(s) for s in cs} for mid, (pl, cs, c_ok) in plans.items()}
    json.dump(out_gl, open("/kaggle/working/h21_gl_ft_out.json", "w"))
    print(f"[H21-P2] GLACIER-ft soup5 scored={len(out_gl)} mols", flush=True)
    del m_gl, pr
    torch.cuda.empty_cache()
except Exception as e:
    print("[H21-P2] GLACIER-ft warn:", e, flush=True)

try:
    sys.path.insert(0, ice_pkg)
    import ice_runner as ice
    ice.setup_env(types.SimpleNamespace(pkg=ice_pkg, site=site_dir, wheels=None, any_rdkit=True), print)
    ice.COV = ("[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+")
    m_ic = ice.load_model(ice_pkg, dev, print)
    m_ic.inten_model_obj.load_state_dict(torch.load(ice_pt, map_location="cpu", weights_only=True), strict=True)
    m_ic.eval()
    plans, jobs, okm = {}, set(), {}
    for mol in in_mols:
        mid, cs = mol["mid"], mol["cands"]
        c_ok = []
        for s in cs:
            if s not in okm:
                okm[s] = ice.smiles_ok(s)[0]
            if okm[s]:
                c_ok.append(s)
        pl = ice.molecule_plan(mol)
        if pl and c_ok:
            plans[mid] = (pl, cs, c_ok)
            jobs |= ice.molecule_jobs(pl, c_ok)
    pr = ice.Predictor(m_ic, dev, 32, print)
    pr.predict(sorted(jobs), time.time() + 900)
    out_ic = {mid: {s: ice.score_molecule(pl, c_ok, pr.cache).get(s) for s in cs} for mid, (pl, cs, c_ok) in plans.items()}
    json.dump(out_ic, open("/kaggle/working/h21_ice_ft_out.json", "w"))
    print(f"[H21-P2] ICEBERG-ft soup5 scored={len(out_ic)} mols", flush=True)
except Exception as e:
    print("[H21-P2] ICEBERG-ft warn:", e, flush=True)
'''

H21_CELL = f'''# ===== PHASE H21 (Clean on 0.531): FPNet@50 Rank-2 Rescue (H:L=2:0, ZERO changes to Rank 1 or R2-25) =====
import glob, json, os, subprocess, sys, time, traceback, warnings
from pathlib import Path
import numpy as np, pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi as Inchi

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")
t_h21_start = time.time()

try:
    sub_p = Path("/kaggle/working/submission.csv")
    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    nf_p = Path("/kaggle/working/frozen_candidate_evidence.parquet")
    assert nf_p.exists(), "frozen_candidate_evidence.parquet missing!"
    nf = pd.read_parquet(nf_p)
    LIB_MAX = nf.groupby("molecule_id")["library_max"].max().to_dict()

    _pre_apex_map = {{}}
    _apex_p = Path("/kaggle/working/submission_pre_apex_extlib.csv")
    if _apex_p.exists():
        _pre_df = pd.read_csv(_apex_p, dtype=str, keep_default_na=False)
        for r in _pre_df.itertuples(index=False):
            _pre_apex_map[str(r.molecule_id)] = [v for v in str(r.smiles).split(";") if v][0]

    unlocked_tops = {{}}
    for row in sub.itertuples(index=False):
        mid = str(row.molecule_id)
        top = [v for v in str(row.smiles).split(";") if v][:25]
        ll = float(LIB_MAX.get(mid, 0.0) or 0.0)
        apex_hit = (mid in _pre_apex_map and _pre_apex_map[mid] != top[0])
        if ll < 0.80 and not apex_hit and len(top) >= 3:
            unlocked_tops[mid] = top
    print(f"[H21] total={{len(sub)}} unlocked={{len(unlocked_tops)}}", flush=True)

    test_hits = sorted(glob.glob("/kaggle/input/**/test.parquet", recursive=True), key=lambda p: (len(p), p))
    test = pd.read_parquet(test_hits[0])
    spec_by_mid = {{str(m): list(g.itertuples(index=False)) for m, g in test.groupby("molecule_id", sort=False)}}

    # ---- Step 1: FPNet@50 retrieval ([-3.5, +5.0] ppm, form=False) on unlocked molecules ----
    tier_dir = os.path.dirname(glob.glob("/kaggle/input/**/pc_mass.npy", recursive=True)[0])
    pc_mass = np.load(os.path.join(tier_dir, "pc_mass.npy"), mmap_mode="r")
    pc_off = np.load(os.path.join(tier_dir, "pc_off.npy"), mmap_mode="r")
    pc_smiles = np.load(os.path.join(tier_dir, "pc_smiles.npy"), mmap_mode="r")
    def get_smi(r_idx):
        a, b = int(pc_off[r_idx]), int(pc_off[r_idx + 1])
        return bytes(pc_smiles[a:b]).decode("ascii", "ignore")

    fpi_code = os.path.dirname(glob.glob("/kaggle/input/**/fingerprint_index.py", recursive=True)[0])
    if fpi_code not in sys.path:
        sys.path.insert(0, fpi_code)
    from fingerprint_index import FingerprintIndex
    fpi_root = os.path.dirname(glob.glob("/kaggle/input/**/INDEX.json", recursive=True)[0])
    fpi = FingerprintIndex(fpi_root)

    fp_code = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/casmi/fpnet.py", recursive=True)[0]))
    if fp_code not in sys.path:
        sys.path.insert(0, fp_code)
    from casmi import fpnet, chem
    fp_ckpts = sorted(glob.glob("/kaggle/input/**/fpnet_fold*.pt", recursive=True))
    fp_models = []
    for p in fp_ckpts:
        m = fpnet.load_model(p, "cpu")
        if isinstance(m, tuple):
            m = m[0]
        m.eval()
        fp_models.append(m)

    _ik_memo = {{}}
    def ik14(s):
        if s not in _ik_memo:
            m = Chem.MolFromSmiles(s)
            _ik_memo[s] = Inchi.MolToInchiKey(m)[:14] if m else ""
        return _ik_memo[s]

    ADDUCT_MASS = {{"[M+H]+": 1.007276, "[M-H]-": -1.007276, "[M+Na]+": 22.989218, "[M+NH4]+": 18.033823,
                   "[M+K]+": 38.963158, "[M-H2O+H]+": -17.003288, "[M-2H2O+H]+": -35.013853,
                   "[M+HCOO]-": 44.998201, "[M+CH3COO]-": 59.013851, "[M-H2O-H]-": -19.018390}}

    new_cands_by_mid = {{}}
    with torch.no_grad():
        for mid, top in unlocked_tops.items():
            rows_g = spec_by_mid.get(mid, [])
            items, masses = [], []
            for r in rows_g:
                ad = str(r.adduct).strip()
                if ad in ADDUCT_MASS:
                    masses.append(float(r.precursor_mz) - ADDUCT_MASS[ad])
                pm, pi = fpnet.prep_peaks(np.array(r.ms2_mzs, np.float32), np.array(r.ms2_normalized_intensities, np.float32), float(r.precursor_mz))
                mode_v = -1.0 if (ad.endswith("-") or "neg" in str(getattr(r, "ionization_mode", "")).lower()) else 1.0
                items.append(dict(mz=pm, it=pi, prec=float(r.precursor_mz), adduct_ix=chem.adduct_index(ad),
                                  ce=35.0, ce_known=0.0, n_merged=1, mode=mode_v))
            if not items or not masses:
                continue
            inp = fpnet.collate(items, "cpu")
            z = torch.stack([mod(*inp)[0].float() for mod in fp_models]).mean(0).mean(0).numpy()
            m0 = float(np.median(masses))
            lo = int(np.searchsorted(pc_mass, m0 / (1.0 + 5.0e-6), "left"))
            hi = int(np.searchsorted(pc_mass, m0 / (1.0 - 3.5e-6), "right"))
            if hi <= lo:
                continue
            rows = np.arange(lo, hi, dtype=np.int64)
            fp_u8, _, _ = fpi.get(rows, view="public")
            bits = np.unpackbits(fp_u8, axis=1)[:, :len(z)].astype(np.float32)
            sc = bits @ z
            order = np.argsort(-sc)[:50]
            cur_iks = {{ik14(s) for s in top}}
            added = []
            for r_idx in rows[order]:
                smi_s = get_smi(r_idx)
                k14 = ik14(smi_s)
                if k14 and k14 not in cur_iks:
                    cur_iks.add(k14)
                    added.append(smi_s)
                if len(added) >= 25:
                    break
            if added:
                new_cands_by_mid[mid] = added
    del fp_models
    print(f"[H21] FPNet@50 new cands for {{len(new_cands_by_mid)}} mols in {{time.time()-t_h21_start:.1f}}s", flush=True)

    # ---- Step 2: Score (top[:3] + new FPNet@50 cands) with GLACIER-ft soup5 & ICEBERG-ft soup5 ----
    gl_ft_scores, ice_ft_scores = {{}}, {{}}
    try:
        _gl_pkg = str(Path(sorted(glob.glob("/kaggle/input/**/gl_runner.py", recursive=True))[0]).parent)
        _ice_pkg = str(Path(sorted(glob.glob("/kaggle/input/**/ice_runner.py", recursive=True))[0]).parent)
        _gl_ft_pt = sorted(glob.glob("/kaggle/input/**/glacier_h20_soup5_inten_fp32.pt", recursive=True))[0]
        _ice_ft_pt = sorted(glob.glob("/kaggle/input/**/iceberg_h20_soup5_inten_fp32.pt", recursive=True))[0]
        _site_p2 = "/kaggle/working/ice_site" if Path("/kaggle/working/ice_site/.ice_site_ok").exists() else "/kaggle/working/p2_site"
        _COV6 = {{"[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+"}}
        _ALIAS = {{"[M-2H2O+H]+": "[M-H4O2+H]+"}}
        _p2_in = []
        for mid, added in new_cands_by_mid.items():
            sps = []
            for r in spec_by_mid.get(mid, []):
                ad = _ALIAS.get(str(r.adduct), str(r.adduct))
                if ad not in _COV6:
                    continue
                sps.append({{
                    "mz": np.asarray(r.ms2_mzs, float).tolist(),
                    "it": np.asarray(r.ms2_normalized_intensities, float).tolist(),
                    "prec": float(r.precursor_mz), "adduct": ad, "mode": +1,
                    "instrument": str(getattr(r, "instrument_type", "QTOF")),
                    "ce_ev": np.atleast_1d(np.asarray(r.collision_energy_ev, float)).tolist(),
                    "ce_orig": str(getattr(r, "collision_energy_orig", "")),
                    "ce_units": str(getattr(r, "collision_energy_units", "eV")),
                }})
            if sps:
                _p2_in.append({{"mid": mid, "cands": unlocked_tops[mid][:3] + added, "spectra": sps}})
        Path("/kaggle/working/h21_p2_in.json").write_text(json.dumps(_p2_in))
        _sub_py = Path("/kaggle/working/run_h21_p2.py")
        _sub_py.write_text({P2_H21_SUB!r})
        subprocess.run([sys.executable, str(_sub_py), _gl_pkg, _ice_pkg, _gl_ft_pt, _ice_ft_pt, _site_p2], timeout=1800)
        if Path("/kaggle/working/h21_gl_ft_out.json").exists():
            gl_ft_scores = json.load(open("/kaggle/working/h21_gl_ft_out.json"))
        if Path("/kaggle/working/h21_ice_ft_out.json").exists():
            ice_ft_scores = json.load(open("/kaggle/working/h21_ice_ft_out.json"))
    except Exception as _p2e:
        print("[H21] Pillar2 subprocess warn:", _p2e, flush=True)

    # ---- Step 3: Score (top[:3] + new FPNet@50 cands) with 5-Fold Contrastive FIORA ----
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _fio_hits = sorted(glob.glob("/kaggle/input/**/casmi26-fiora-os-v1", recursive=True))
    _fio = _fio_hits[0]
    _site = "/kaggle/working/fiora_site"
    os.makedirs(_site, exist_ok=True)
    _whls = sorted(glob.glob(os.path.join(_fio, "**", "*.whl"), recursive=True))
    if _whls:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", _site] + _whls, capture_output=True)
    if _site not in sys.path:
        sys.path.insert(0, _site)
    _src = glob.glob(os.path.join(_fio, "**", "fiora", "GNN", "FioraModel.py"), recursive=True)
    if _src:
        _sp = os.path.dirname(os.path.dirname(os.path.dirname(_src[0])))
        if _sp not in sys.path:
            sys.path.insert(0, _sp)
    sys.path.insert(0, os.path.join(_fio, "scorer"))
    import fiora_score as fs
    fs.setup(device="cuda" if dev.type == "cuda" else "cpu")
    from fiora.GNN.FioraModel import FioraModel
    fiora_base_pt = glob.glob(os.path.join(_fio, "**", "fiora_OS_v1.0.0_state.pt"), recursive=True)[0].replace("_state.pt", ".pt")
    h20_ckpts = sorted(glob.glob("/kaggle/input/**/fiora_h20_f*_contrastive_fp16.pt", recursive=True))
    assert len(h20_ckpts) == 5, f"Expected 5 contrastive heads, got {{len(h20_ckpts)}}"
    F_MODELS = []
    for hp in h20_ckpts:
        m = FioraModel.load_from_state_dict(fiora_base_pt).eval().to(dev)
        m.load_state_dict(torch.load(hp, map_location=dev, weights_only=False), strict=False)
        F_MODELS.append(m)

    f5_scores = {{}}
    deadline = time.time() + 1800
    for mid, added in new_cands_by_mid.items():
        if time.time() >= deadline:
            break
        f5_scores[mid] = {{}}
        rows_g = spec_by_mid.get(mid, [])
        specs = []
        for r in rows_g:
            if r.adduct not in fs.MODES:
                continue
            ev = fs.energy_ev(r.collision_energy_ev)
            if ev is None:
                continue
            mz, it = fs._clean(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
            if len(mz):
                specs.append((r.adduct, ev, mz, it))
        conds = sorted({{(a, e) for a, e, _, _ in specs}})
        if not conds:
            continue
        for smi in unlocked_tops[mid][:3] + added:
            if time.time() >= deadline:
                break
            m_obj = fs.make_metabolite(smi, *conds[0])
            if m_obj is None:
                continue
            try:
                sims = [[] for _ in F_MODELS]
                for adduct, ev in conds:
                    m_obj.add_metadata(fs._meta(adduct, ev), fs._S["setup_enc"], fs._S["rt_enc"])
                    preds = []
                    with torch.no_grad():
                        for mod in F_MODELS:
                            so = fs._S["sim"].simulate_and_score(m_obj, mod, "compiled_probsALL", query_peaks=None)["sim_peaks"]
                            pm, pi = np.asarray(so["mz"], float), np.asarray(so["intensity"], float)
                            o = np.argsort(pm)
                            preds.append((pm[o], pi[o]))
                    for a_s, e_s, mz_s, it_s in specs:
                        if a_s == adduct and e_s == ev:
                            for mi, (pm, pi) in enumerate(preds):
                                sims[mi].append(fs.entropy_sim(mz_s, it_s, pm, pi))
                f5_scores[mid][smi] = float(np.mean([np.mean(sims[k]) for k in range(5)]))
            except Exception:
                continue
    print(f"[H21] FIORA 5-fold Contrastive scored={{len(f5_scores)}} mols in {{time.time()-t_h21_start:.1f}}s", flush=True)

    # ---- Step 4: Clean Rank-2 Injection (max3 rv=2 d=0.05, H:L=2:0, NEVER touch Rank 1 or R2-25) ----
    n_inj = 0
    new_rows = []
    for row in sub.itertuples(index=False):
        mid = str(row.molecule_id)
        lst = [v for v in str(row.smiles).split(";") if v]
        top = lst[:25]; tail = lst[25:]
        if mid not in new_cands_by_mid or len(top) < 3:
            new_rows.append((mid, ";".join(lst)))
            continue
        gl_ref = max([x for x in (gl_ft_scores.get(mid, {{}}).get(s) for s in top[:3]) if x is not None], default=None)
        ic_ref = max([x for x in (ice_ft_scores.get(mid, {{}}).get(s) for s in top[:3]) if x is not None], default=None)
        f5_ref = max([x for x in (f5_scores.get(mid, {{}}).get(s) for s in top[:3]) if x is not None], default=None)

        best_s, best_sc = None, -1e9
        for s in new_cands_by_mid[mid]:
            v = 0; diffs = []
            g = gl_ft_scores.get(mid, {{}}).get(s)
            ic = ice_ft_scores.get(mid, {{}}).get(s)
            f5 = f5_scores.get(mid, {{}}).get(s)
            if g is not None and gl_ref is not None:
                diffs.append(g - gl_ref); v += int((g - gl_ref) >= 0.05)
            if ic is not None and ic_ref is not None:
                diffs.append(ic - ic_ref); v += int((ic - ic_ref) >= 0.05)
            if f5 is not None and f5_ref is not None:
                diffs.append(f5 - f5_ref); v += int((f5 - f5_ref) >= 0.05)
            if v >= 2 and diffs and np.mean(diffs) >= 0.05:
                sc = float(np.mean(diffs))
                if sc > best_sc:
                    best_sc = sc; best_s = s

        if best_s is not None and best_s not in top:
            res = [top[0], best_s] + top[1:24]
            assert res[0] == top[0] and len(res) <= 25
            n_inj += 1
            new_rows.append((mid, ";".join(res + tail)))
        else:
            new_rows.append((mid, ";".join(lst)))

    pd.DataFrame(new_rows, columns=["molecule_id", "smiles"]).to_csv(sub_p, index=False)
    print(f"[H21] DONE injected={{n_inj}} Rank-2 rescues in {{time.time()-t_h21_start:.1f}}s", flush=True)
except Exception as exc:
    print("[H21] ERROR:", exc, flush=True)
    traceback.print_exc()
    raise
'''


def main():
    out_dir = Path("kaggle/phase-h21-0531-clean")
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = json.load(open("/tmp/sanpier_0531/casmi26-lb-0-531-neural-rank-1-swap.ipynb"))
    nbh20d = json.load(open("kaggle/phase-h20d-0531-pillar2/notebook.ipynb"))

    # Pre-Flight from H20d Cell 4 (verified working on Kaggle Py 3.13)
    pf_cell = dict(nbh20d["cells"][4])
    h21_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": H21_CELL.splitlines(keepends=True),
    }

    cells = nb["cells"]
    nb["cells"] = cells[:4] + [pf_cell] + cells[4:42] + [h21_cell] + cells[42:]
    json.dump(nb, open(out_dir / "notebook.ipynb", "w"), indent=1)

    meta = json.load(open("/tmp/sanpier_0531/kernel-metadata.json"))
    extra_ds = [
        "ahmedberatozer/casmi26-fiora-os-v1",
        "nguynhucng/casmi26-fiora-h20-5fold",
        "ahmedberatozer/casmi26-pubchem-tier",
    ]
    ds = list(dict.fromkeys(meta["dataset_sources"] + extra_ds))
    meta_out = {
        "id": "nguynhucng/casmi26-h21-0531-clean",
        "title": "Casmi26 H21 0531 Clean",
        "code_file": "notebook.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "dataset_sources": ds,
        "kernel_sources": meta.get("kernel_sources", []),
        "competition_sources": meta.get("competition_sources", ["enveda-CASMI26-molecule-id-mass-spectra"]),
        "model_sources": [],
        "docker_image": meta.get("docker_image", ""),
        "machine_shape": "NvidiaTeslaT4",
    }
    json.dump(meta_out, open(out_dir / "kernel-metadata.json", "w"), indent=1)
    print("Built kaggle/phase-h21-0531-clean with", len(nb["cells"]), "cells and", len(ds), "datasets")


if __name__ == "__main__":
    main()
