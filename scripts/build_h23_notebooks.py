"""Build H23a (0.532 + Surgical Neg/Dual Rank-1 Swap + Pillar 2 R2-25 KEEP1)
and H23b (0.532 + Pillar 2 R2-25 KEEP1 + H21b FPNet@100 Rank-2 Rescue)
from the verified public 0.532 base (cosmorin/how-to-reach-silver-casmi26-0-532-reproduction).

Every base cell (0..41) and proof cell (42) is preserved byte-for-byte;
our single fail-closed cell is inserted right before the final proof cell.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import lzma
from pathlib import Path

BASE_NB = Path(
    "/home/nguyenhuucong/.gemini/antigravity-cli/brain/"
    "2479bb06-4bd3-4bf8-9cd6-30189077951b/scratch/public_nbs/"
    "cosmorin532/how-to-reach-silver-casmi26-0-532-reproduction.ipynb"
)
BASE_META = BASE_NB.parent / "kernel-metadata.json"

EXTRA_DATASETS_COMMON = [
    "ahmedberatozer/casmi26-fiora-os-v1",
    "nguynhucng/casmi26-fiora-h20-5fold",
    "nguynhucng/casmi26-h2-posiso-runtime",
    "nguynhucng/casmi26-neg-glacier-v1-ckpt",
    "nguynhucng/casmi26-neg-glacier-v2-ext-ckpt",
    "nguynhucng/casmi26-neg-glacier-v3-entropy-ckpt",
    "nguynhucng/casmi26-neg-glacier-v4-physfix-ckpt",
]

EXTRA_DATASETS_H23B = EXTRA_DATASETS_COMMON + [
    "ahmedberatozer/casmi26-pubchem-tier",
]

H23A_CELL = r'''# ===== PHASE H23a (on 0.532): Surgical Neg/Dual Rank-1 Swap (AND-Gated, Cap=12) + Pillar 2 R2-25 KEEP1 =====
# Design:
#   1. ZERO OOF stacker / ZERO LGBM meta-reranker / ZERO Positive Rank-1 swaps (fixes H20d/H22 -0.030 drop).
#   2. Strict Class-1 & APEX shield (lib_max >= 0.80 or apex_hit locked untouched).
#   3. Component A (Surgical Neg/Dual Rank-1 Swap, same-formula only, cap <= 12):
#      - Dual mols: Neg_ens(c) - Neg_ens(leader) >= 0.10 AND GL_ft(c) >= GL_ft(leader) AND GL_ft(leader) < 0.70.
#      - Pure-Neg mols: BOTH NegGL(c) - NegGL(leader) >= 0.12 AND FIORA_neg(c) - FIORA_neg(leader) >= 0.08.
#      - Swap-only ([c, leader] + rest); never reorders rest during swap.
#   4. Component B (Pillar 2 R2-25 KEEP1, same-formula slots 1..24 only):
#      - Gentle z-score fusion (-log(1+i) + 0.20 * mean_z_available, floor_std=0.05) across
#        GLACIER-ft soup5 + ICEBERG-ft soup5 + FIORA-5f-soup + Neg-GLACIER 4-model.
#      - Preserves Rank-1 (for non-swapped mols) and cross-formula AN2 at Rank-2.
#   5. Fail-closed: any error or timeout leaves 0.532 submission.csv untouched. Commit mode runs 4-mol CUDA self-test.
import glob, json, math, os, subprocess, sys, time, traceback, types, warnings
from pathlib import Path
import numpy as np, pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi as Inchi, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

H23_ON = True
H23_DO_NEG_R1_SWAP = True
H23_DO_P2_R2_25 = True
H23_LIB_LOCK_TAU = 0.80
H23_CAP_NEG_SWAP = 12
H23_DUAL_NEG_MARGIN = 0.10
H23_DUAL_GL_LEADER_MAX = 0.70
H23_PURENEG_NG_MARGIN = 0.12
H23_PURENEG_FI_MARGIN = 0.08
H23_R2_W = 0.20
H23_END_HOURS = 8.40

t_h23 = time.time()
_nb_t0 = float(globals().get("NB_T0", t_h23))

def _h23_time_left_s():
    return max(0.0, H23_END_HOURS * 3600.0 - (time.time() - _nb_t0))

if H23_ON:
    try:
        sub_p = Path("/kaggle/working/submission.csv")
        assert sub_p.exists(), "submission.csv missing"
        sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
        orig_bytes = sub_p.read_bytes()

        nf_p = Path("/kaggle/working/frozen_candidate_evidence.parquet")
        assert nf_p.exists(), "frozen_candidate_evidence.parquet missing"
        nf = pd.read_parquet(nf_p, columns=["molecule_id", "library_max"])
        LIB_MAX = nf.groupby("molecule_id")["library_max"].max().to_dict()
        assert len(LIB_MAX) > 0, "LIB_MAX empty"

        _pre_apex_map = {}
        _apex_p = Path("/kaggle/working/submission_pre_apex_extlib.csv")
        if _apex_p.exists():
            _pre_df = pd.read_csv(_apex_p, dtype=str, keep_default_na=False)
            for _r in _pre_df.itertuples(index=False):
                _xs = [v for v in str(_r.smiles).split(";") if v]
                if _xs:
                    _pre_apex_map[str(_r.molecule_id)] = _xs[0]

        unlocked = {}
        n_lock_lib = 0
        n_lock_apex = 0
        for row in sub.itertuples(index=False):
            mid = str(row.molecule_id)
            top = [v for v in str(row.smiles).split(";") if v][:25]
            if len(top) < 2:
                continue
            ll = float(LIB_MAX.get(mid, 0.0) or 0.0)
            apex_hit = (mid in _pre_apex_map and _pre_apex_map[mid] != top[0])
            if ll >= H23_LIB_LOCK_TAU:
                n_lock_lib += 1
            elif apex_hit:
                n_lock_apex += 1
            else:
                unlocked[mid] = top

        _is_dryrun = (not globals().get("IS_RERUN", False)) and (len(unlocked) == 0)
        if _is_dryrun:
            for row in sub.itertuples(index=False):
                mid = str(row.molecule_id)
                top = [v for v in str(row.smiles).split(";") if v][:25]
                if len(top) >= 3:
                    unlocked[mid] = top
                if len(unlocked) >= 4:
                    break
            print(f"[H23a] Commit dry-run: 4-mol CUDA self-test on {list(unlocked.keys())}", flush=True)
        else:
            print(f"[H23a] total={len(sub)} locked_lib80={n_lock_lib} locked_apex={n_lock_apex} unlocked={len(unlocked)}", flush=True)

        test_hits = sorted(glob.glob("/kaggle/input/**/test.parquet", recursive=True), key=lambda p: (len(p), p))
        test_df = pd.read_parquet(test_hits[0])
        spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test_df.groupby("molecule_id", sort=False)}

        def _is_neg(r):
            a = str(r.adduct).strip()
            return a.endswith("-") or "neg" in str(getattr(r, "ionization_mode", "")).lower()

        def _is_pos(r):
            return not _is_neg(r)

        neg_mids = {m for m in unlocked if any(_is_neg(r) for r in spec_by_mid.get(m, []))}
        pos_mids = {m for m in unlocked if any(_is_pos(r) for r in spec_by_mid.get(m, []))}
        dual_mids = neg_mids & pos_mids
        pure_neg_mids = neg_mids - pos_mids
        print(f"[H23a] unlocked polarity: pos_only={len(pos_mids - neg_mids)} dual={len(dual_mids)} pure_neg={len(pure_neg_mids)} time_left={_h23_time_left_s():.0f}s", flush=True)

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ---- Step 1: GLACIER-ft soup5 + ICEBERG-ft soup5 subprocess on unlocked Pos/Dual mols ----
        gl_ft_scores, ice_ft_scores = {}, {}
        if pos_mids and _h23_time_left_s() > 600:
            try:
                _gl_pkg = str(Path(sorted(glob.glob("/kaggle/input/**/gl_runner.py", recursive=True))[0]).parent)
                _ice_pkg = str(Path(sorted(glob.glob("/kaggle/input/**/ice_runner.py", recursive=True))[0]).parent)
                _gl_ft_pt = sorted(glob.glob("/kaggle/input/**/glacier_h20_soup5_inten_fp32.pt", recursive=True))[0]
                _ice_ft_pt = sorted(glob.glob("/kaggle/input/**/iceberg_h20_soup5_inten_fp32.pt", recursive=True))[0]
                _site_p2 = "/kaggle/working/ice_site" if Path("/kaggle/working/ice_site/.ice_site_ok").exists() else "/kaggle/working/p2_site"
                _COV6 = {"[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+"}
                _ALIAS = {"[M-2H2O+H]+": "[M-H4O2+H]+"}
                _p2_in = []
                for mid in pos_mids:
                    cs = unlocked[mid]
                    sps = []
                    for r in spec_by_mid.get(mid, []):
                        ad = _ALIAS.get(str(r.adduct), str(r.adduct))
                        if ad not in _COV6:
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
                    if sps:
                        _p2_in.append({"mid": mid, "cands": cs, "spectra": sps})
                if _p2_in:
                    Path("/kaggle/working/h23_p2_in.json").write_text(json.dumps(_p2_in))
                    _sub_py = Path("/kaggle/working/run_h23_p2.py")
                    _sub_py.write_text(
                        'import glob as _g, json, pathlib as _pl, subprocess as _sp2, sys, time, types, torch\n'
                        'in_mols = json.load(open("/kaggle/working/h23_p2_in.json"))\n'
                        'gl_pkg, ice_pkg, gl_pt, ice_pt, site_dir = sys.argv[1:6]\n'
                        'dev = "cuda" if torch.cuda.is_available() else "cpu"\n'
                        'try:\n'
                        '    sys.path.insert(0, gl_pkg)\n'
                        '    import gl_runner as gl\n'
                        '    _use_site = site_dir if _pl.Path(site_dir, ".ice_site_ok").exists() else "none"\n'
                        '    if _use_site == "none":\n'
                        '        _pl.Path(site_dir).mkdir(parents=True, exist_ok=True)\n'
                        '        _wh = sorted(_g.glob(ice_pkg + "/wheels/*-none-any.whl"))\n'
                        '        if _wh: _sp2.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", site_dir] + _wh, check=True)\n'
                        '        if site_dir not in sys.path: sys.path.insert(0, site_dir)\n'
                        '    gl.setup_env(types.SimpleNamespace(pkg=gl_pkg, site=_use_site, wheels=None, any_rdkit=True), print)\n'
                        '    gl.COV = ("[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+")\n'
                        '    m_gl = gl.load_model(gl_pkg, dev, print)\n'
                        '    m_gl.load_state_dict(torch.load(gl_pt, map_location="cpu", weights_only=True), strict=False)\n'
                        '    m_gl.eval()\n'
                        '    plans, jobs, cmap = {}, set(), {}\n'
                        '    for mol in in_mols:\n'
                        '        mid, cs = mol["mid"], mol["cands"]\n'
                        '        c_ok = []\n'
                        '        for s in cs:\n'
                        '            if s not in cmap: cmap[s] = s if gl.smiles_ok(s)[0] else None\n'
                        '            if cmap[s]: c_ok.append(s)\n'
                        '        pl = gl.molecule_plan(mol)\n'
                        '        if pl and c_ok:\n'
                        '            plans[mid] = (pl, cs, c_ok)\n'
                        '            jobs |= gl.molecule_jobs(pl, c_ok)\n'
                        '    pr = gl.Predictor(m_gl, dev, 32, print)\n'
                        '    pr.predict(sorted(jobs), time.time() + 720)\n'
                        '    out_gl = {mid: {s: gl.score_molecule(pl, c_ok, pr.cache).get(s) for s in cs} for mid, (pl, cs, c_ok) in plans.items()}\n'
                        '    json.dump(out_gl, open("/kaggle/working/h23_gl_ft_out.json", "w"))\n'
                        '    print(f"[H23-P2] GLACIER-ft soup5 scored={len(out_gl)} mols", flush=True)\n'
                        '    del m_gl, pr\n'
                        '    torch.cuda.empty_cache()\n'
                        'except Exception as e:\n'
                        '    print("[H23-P2] GLACIER-ft warn:", e, flush=True)\n'
                        'try:\n'
                        '    sys.path.insert(0, ice_pkg)\n'
                        '    import ice_runner as ice\n'
                        '    _use_site2 = site_dir if _pl.Path(site_dir, ".ice_site_ok").exists() else "none"\n'
                        '    if _use_site2 == "none" and site_dir not in sys.path: sys.path.insert(0, site_dir)\n'
                        '    ice.setup_env(types.SimpleNamespace(pkg=ice_pkg, site=_use_site2, wheels=None, any_rdkit=True), print)\n'
                        '    ice.COV = ("[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+")\n'
                        '    m_ic = ice.load_model(ice_pkg, dev, print)\n'
                        '    m_ic.inten_model_obj.load_state_dict(torch.load(ice_pt, map_location="cpu", weights_only=True), strict=True)\n'
                        '    m_ic.eval()\n'
                        '    plans, jobs, okm = {}, set(), {}\n'
                        '    for mol in in_mols:\n'
                        '        mid, cs = mol["mid"], mol["cands"]\n'
                        '        c_ok = []\n'
                        '        for s in cs:\n'
                        '            if s not in okm: okm[s] = ice.smiles_ok(s)[0]\n'
                        '            if okm[s]: c_ok.append(s)\n'
                        '        pl = ice.molecule_plan(mol)\n'
                        '        if pl and c_ok:\n'
                        '            plans[mid] = (pl, cs, c_ok)\n'
                        '            jobs |= ice.molecule_jobs(pl, c_ok)\n'
                        '    pr = ice.Predictor(m_ic, dev, 32, print)\n'
                        '    pr.predict(sorted(jobs), time.time() + 720)\n'
                        '    out_ic = {mid: {s: ice.score_molecule(pl, c_ok, pr.cache).get(s) for s in cs} for mid, (pl, cs, c_ok) in plans.items()}\n'
                        '    json.dump(out_ic, open("/kaggle/working/h23_ice_ft_out.json", "w"))\n'
                        '    print(f"[H23-P2] ICEBERG-ft soup5 scored={len(out_ic)} mols", flush=True)\n'
                        'except Exception as e:\n'
                        '    print("[H23-P2] ICEBERG-ft warn:", e, flush=True)\n'
                    )
                    subprocess.run([sys.executable, str(_sub_py), _gl_pkg, _ice_pkg, _gl_ft_pt, _ice_ft_pt, _site_p2], timeout=1500)
                    if Path("/kaggle/working/h23_gl_ft_out.json").exists():
                        gl_ft_scores = json.load(open("/kaggle/working/h23_gl_ft_out.json"))
                    if Path("/kaggle/working/h23_ice_ft_out.json").exists():
                        ice_ft_scores = json.load(open("/kaggle/working/h23_ice_ft_out.json"))
            except Exception as _p2e:
                print("[H23a] Pillar2 warn:", _p2e, flush=True)

        # ---- Step 2: 5-Fold Contrastive FIORA Soup (Pos + Neg separately tracked!) ----
        f5_all_scores, f5_neg_scores = {}, {}
        if unlocked and _h23_time_left_s() > 400:
            try:
                _fio = sorted(glob.glob("/kaggle/input/**/casmi26-fiora-os-v1", recursive=True))[0]
                _site = "/kaggle/working/fiora_site"
                os.makedirs(_site, exist_ok=True)
                _whls = [w for w in sorted(glob.glob(os.path.join(_fio, "**", "*.whl"), recursive=True)) if "none-any.whl" in w]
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
                for _stub in ("fastobo", "fiora.visualization", "fiora.visualization.spectrum_visualizer"):
                    if _stub not in sys.modules:
                        sys.modules[_stub] = types.ModuleType(_stub)
                _shim = sorted(glob.glob("/kaggle/input/**/casmi26-glacier/shim", recursive=True))
                if _shim and _shim[0] not in sys.path:
                    sys.path.insert(0, _shim[0])
                _orig_run = fs.subprocess.run
                fs.subprocess.run = lambda *a, **k: type("R", (), {"returncode": 0, "stderr": ""})()
                try:
                    fs.setup(device="cuda" if dev.type == "cuda" else "cpu")
                finally:
                    fs.subprocess.run = _orig_run
                from fiora.GNN.FioraModel import FioraModel
                fiora_base_pt = glob.glob(os.path.join(_fio, "**", "fiora_OS_v1.0.0_state.pt"), recursive=True)[0].replace("_state.pt", ".pt")
                _h20_hps = sorted(glob.glob("/kaggle/input/**/fiora_h20_f*_contrastive_fp16.pt", recursive=True))
                assert len(_h20_hps) == 5, f"Expected 5 FIORA contrastive heads, got {len(_h20_hps)}"
                _sds = [torch.load(hp, map_location="cpu", weights_only=False) for hp in _h20_hps]
                _soup_sd = {k: (sum(sd[k].float() for sd in _sds) / len(_sds)).to(_sds[0][k].dtype) if _sds[0][k].is_floating_point() else _sds[0][k] for k in _sds[0].keys()}
                F_SOUP = FioraModel.load_from_state_dict(fiora_base_pt).eval().to(dev)
                F_SOUP.load_state_dict(_soup_sd, strict=False)
                del _sds, _soup_sd

                # Prioritize neg/dual mols first so surgical Neg swap always gets full FIORA coverage
                ordered_mids = sorted(unlocked.keys(), key=lambda m: (0 if m in neg_mids else 1, m))
                fi_deadline = min(time.time() + 1800.0, _nb_t0 + H23_END_HOURS * 3600.0 - 300.0)
                for mid in ordered_mids:
                    if time.time() >= fi_deadline:
                        break
                    cs = unlocked[mid]
                    specs = []
                    for r in spec_by_mid.get(mid, []):
                        ad_s = str(r.adduct).strip()
                        if ad_s not in fs.MODES:
                            continue
                        ev = fs.energy_ev(r.collision_energy_ev)
                        if ev is None:
                            continue
                        mz, it = fs._clean(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
                        if len(mz):
                            specs.append((ad_s, ev, mz, it, _is_neg(r)))
                    conds = sorted({(a, e) for a, e, _, _, _ in specs})
                    if not conds:
                        continue
                    f5_all_scores[mid] = {}
                    f5_neg_scores[mid] = {}
                    for smi in cs:
                        if time.time() >= fi_deadline:
                            break
                        m_obj = fs.make_metabolite(smi, *conds[0])
                        if m_obj is None:
                            continue
                        try:
                            sims_all, sims_neg = [], []
                            for adduct, ev in conds:
                                m_obj.add_metadata(fs._meta(adduct, ev), fs._S["setup_enc"], fs._S["rt_enc"])
                                with torch.no_grad():
                                    so = fs._S["sim"].simulate_and_score(m_obj, F_SOUP, "compiled_probsALL", query_peaks=None)["sim_peaks"]
                                pm, pi = np.asarray(so["mz"], float), np.asarray(so["intensity"], float)
                                o = np.argsort(pm); pm, pi = pm[o], pi[o]
                                for a_s, e_s, mz_s, it_s, is_n in specs:
                                    if a_s == adduct and e_s == ev:
                                        sv = float(fs.entropy_sim(mz_s, it_s, pm, pi))
                                        sims_all.append(sv)
                                        if is_n:
                                            sims_neg.append(sv)
                            if sims_all:
                                f5_all_scores[mid][smi] = float(np.mean(sims_all))
                            if sims_neg:
                                f5_neg_scores[mid][smi] = float(np.mean(sims_neg))
                        except Exception:
                            continue
                del F_SOUP
                torch.cuda.empty_cache()
                print(f"[H23a] FIORA soup5 scored all={len(f5_all_scores)} neg={sum(1 for d in f5_neg_scores.values() if d)} in {time.time()-t_h23:.1f}s", flush=True)
            except Exception as _fe:
                print("[H23a] FIORA warn:", _fe, flush=True)

        # ---- Step 3: Neg-GLACIER 4-Model Ensemble on Unlocked Neg/Dual Mols (float32 on T4) ----
        ng_scores = {}
        if neg_mids and _h23_time_left_s() > 180:
            try:
                from concurrent.futures import ProcessPoolExecutor
                rt_hits = sorted(glob.glob("/kaggle/input/**/phase_h13_overlay.py", recursive=True)) or \
                          sorted(glob.glob("/kaggle/input/**/neg_glacier.py", recursive=True))
                rt_dir = Path(rt_hits[0]).parent
                for cand in (rt_dir, rt_dir / "casmi", rt_dir / "casmi" / "casmi"):
                    _cs = str(cand)
                    if _cs in sys.path:
                        sys.path.remove(_cs)
                    sys.path.insert(0, _cs)
                for _k in [k for k in sys.modules if k == "casmi" or k.startswith("casmi.")]:
                    del sys.modules[_k]
                from casmi.neg_glacier import NegGLACIERNet, featurize_neg_glacier, spectral_entropy_sim, channel_mzs_from_frag_mass
                from casmi.mol2spec import map_adduct_id, map_inst_id

                ck_paths = []
                for tag in ["neg_glacier_v1_ema", "neg_glacier_v2_ext_ema", "neg_glacier_v3_entropy_ema", "neg_glacier_v4_physfix_ema"]:
                    hits = sorted(glob.glob(f"/kaggle/input/**/{tag}.pt", recursive=True))
                    if hits:
                        ck_paths.append((Path(hits[0]), 0.2 if "v1" in tag else 0.25 if "v2" in tag else 0.35 if "v3" in tag else 0.2))
                assert len(ck_paths) == 4, f"neg ckpts found {len(ck_paths)}/4"

                NETS = []
                for path, w in ck_paths:
                    ck = torch.load(str(path), map_location="cpu", weights_only=False)
                    sd = {k.replace("_orig_mod.", ""): v for k, v in ck.get("state_dict", ck).items()}
                    d_model = int(sd["sub_head.weight"].shape[1])
                    d_cond = int(sd["nl_head.weight"].shape[1]) - d_model
                    na = sum(1 for k in sd if k.startswith("atom_layers.") and k.endswith(".norm1.weight"))
                    nfl = sum(1 for k in sd if k.startswith("frag_layers.") and k.endswith(".norm1.weight"))
                    net = NegGLACIERNet(d_model=d_model, d_cond=d_cond, n_atom_layers=na, n_frag_layers=nfl, n_heads=8, dropout=0.10).to(dev)
                    net.load_state_dict(sd, strict=True)
                    net.eval()
                    NETS.append((net, w))

                def _feat_ng_h23(smi):
                    try:
                        return smi, featurize_neg_glacier(smi)
                    except Exception:
                        return smi, None

                rows_ng = [(mid, s) for mid in neg_mids for s in unlocked[mid]]
                df_ng = pd.DataFrame(rows_ng, columns=["molecule_id", "smiles"])
                uniq_ng = df_ng["smiles"].unique().tolist() if len(df_ng) else []
                smi_to_f = {}
                if uniq_ng:
                    try:
                        with ProcessPoolExecutor(max_workers=4) as ex:
                            for s, f in ex.map(_feat_ng_h23, uniq_ng, chunksize=32):
                                if f is not None:
                                    smi_to_f[s] = f
                    except Exception:
                        for s in uniq_ng:
                            _, f = _feat_ng_h23(s)
                            if f is not None:
                                smi_to_f[s] = f
                smi_list = list(smi_to_f.keys())
                smi_to_idx = {s: i for i, s in enumerate(smi_list)}
                n_m = len(smi_list)
                H_F = {}
                if n_m > 0:
                    with torch.inference_mode():
                        for ni, (net, _) in enumerate(NETS):
                            d_model = int(net.sub_head.weight.shape[1])
                            hf_all = torch.empty((n_m, 96, d_model), dtype=torch.float32, device=dev)
                            fv_all = torch.empty((n_m, 96), dtype=torch.bool, device=dev)
                            for st in range(0, n_m, 128):
                                ch = [smi_to_f[s] for s in smi_list[st:st+128]]
                                az = torch.from_numpy(np.stack([x["atom_z"] for x in ch])).to(dev)
                                af = torch.from_numpy(np.stack([x["atom_feat"] for x in ch])).to(dev)
                                bm = torch.from_numpy(np.stack([x["bond_mat"] for x in ch])).to(dev)
                                na_t = torch.tensor([int(x["n_atoms"]) for x in ch], dtype=torch.long, device=dev)
                                fb = torch.from_numpy(np.stack([x["frag_bits"] for x in ch])).to(dev)
                                fp = torch.from_numpy(np.stack([x["frag_phys"] for x in ch])).to(dev)
                                nf_t = torch.tensor([int(x["n_frags"]) for x in ch], dtype=torch.long, device=dev)
                                hf, fv = net.encode_graph_and_frags(az, af, bm, na_t, fb, fp, nf_t)
                                hf_all[st:st+len(ch)] = hf.float()
                                fv_all[st:st+len(ch)] = fv
                            H_F[ni] = (hf_all, fv_all)
                        for mid, grp in df_ng.groupby("molecule_id", sort=False):
                            mid_s = str(mid)
                            ns = [r for r in spec_by_mid.get(mid_s, []) if _is_neg(r)]
                            smis = grp["smiles"].tolist()
                            vpos = [p for p, s in enumerate(smis) if s in smi_to_idx]
                            if not ns or not vpos:
                                continue
                            mi_t = torch.tensor([smi_to_idx[smis[p]] for p in vpos], dtype=torch.long, device=dev)
                            B = len(vpos)
                            sim_sum = np.zeros(B, dtype=np.float64); sim_cnt = np.zeros(B, dtype=np.int32)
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
                                add_id = map_adduct_id(str(r.adduct)); inst_id = map_inst_id(str(getattr(r, "instrument_type", "timsTOF")))
                                preds = []; wsum = 0.0
                                for ni, (net, w) in enumerate(NETS):
                                    hf_all, fv_all = H_F[ni]
                                    pr = net.forward_from_frags(
                                        hf_all[mi_t], fv_all[mi_t],
                                        torch.full((B,), add_id, dtype=torch.long, device=dev),
                                        torch.full((B,), inst_id, dtype=torch.long, device=dev),
                                        torch.full((B,), ce_f, dtype=torch.float32, device=dev),
                                        torch.full((B,), pmz, dtype=torch.float32, device=dev),
                                    ).float().cpu().numpy()
                                    preds.append(w * pr); wsum += w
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
                            ng_scores[mid_s] = {smis[p]: float(sim_sum[j] / sim_cnt[j]) for j, p in enumerate(vpos) if sim_cnt[j] > 0}
                del NETS, H_F
                torch.cuda.empty_cache()
                print(f"[H23a] NegGL scored={len(ng_scores)} mols in {time.time()-t_h23:.1f}s", flush=True)
            except Exception as _nge:
                print("[H23a] NegGL warn:", _nge, flush=True)

        # ---- Step 4: Apply Component B (P2 R2-25 KEEP1) + Component A (Surgical Neg/Dual Rank-1 Swap, cap=12) ----
        _fmemo, _ikmemo = {}, {}
        def _formu(s):
            if s not in _fmemo:
                m = Chem.MolFromSmiles(s)
                _fmemo[s] = rdMolDescriptors.CalcMolFormula(m) if m else ""
            return _fmemo[s]

        def _ik14(s):
            if s not in _ikmemo:
                m = Chem.MolFromSmiles(s)
                _ikmemo[s] = Inchi.MolToInchiKey(m)[:14] if m else ""
            return _ikmemo[s]

        def _z_arr(vals, floor_std=0.05):
            arr = np.asarray([np.nan if x is None else float(x) for x in vals], dtype=np.float64)
            valid = np.isfinite(arr)
            if valid.sum() < 2:
                return None
            mu = float(arr[valid].mean())
            sd = max(float(arr[valid].std()), floor_std)
            out = np.zeros(len(arr), dtype=np.float64)
            out[valid] = (arr[valid] - mu) / sd
            return out

        # First evaluate all eligible Neg/Dual surgical Rank-1 swaps so we can rank & cap at H23_CAP_NEG_SWAP
        swap_candidates = []  # (margin, mid, best_alt_smi, kind)
        if H23_DO_NEG_R1_SWAP:
            for mid in neg_mids:
                top = unlocked[mid]
                if len(top) < 2:
                    continue
                leader = top[0]
                l_fm = _formu(leader)
                l_ik = _ik14(leader)
                if not l_fm:
                    continue
                ng_d = ng_scores.get(mid, {})
                fi_d = f5_neg_scores.get(mid, {})
                gl_d = gl_ft_scores.get(mid, {})
                is_dual = mid in dual_mids

                best_m, best_c, best_k = -1e9, None, ""
                if is_dual:
                    gl_0 = gl_d.get(leader)
                    if gl_0 is None or gl_0 >= H23_DUAL_GL_LEADER_MAX:
                        continue
                    ng_0 = ng_d.get(leader)
                    fi_0 = fi_d.get(leader)
                    if ng_0 is None and fi_0 is None:
                        continue
                    for c in top[1:]:
                        if _formu(c) != l_fm or _ik14(c) == l_ik:
                            continue
                        gl_c = gl_d.get(c)
                        if gl_c is None or gl_c < gl_0:
                            continue
                        ng_c = ng_d.get(c)
                        fi_c = fi_d.get(c)
                        if ng_c is not None and ng_0 is not None and fi_c is not None and fi_0 is not None:
                            d_neg = 0.5 * (ng_c - ng_0) + 0.5 * (fi_c - fi_0)
                        elif ng_c is not None and ng_0 is not None:
                            d_neg = ng_c - ng_0
                        else:
                            continue
                        if d_neg >= H23_DUAL_NEG_MARGIN and d_neg > best_m:
                            best_m, best_c, best_k = float(d_neg), c, "dual"
                else:
                    # Pure-Neg: strict 2-family AND agreement (NegGL + FIORA_neg)
                    ng_0 = ng_d.get(leader)
                    fi_0 = fi_d.get(leader)
                    if ng_0 is None or fi_0 is None:
                        continue
                    for c in top[1:]:
                        if _formu(c) != l_fm or _ik14(c) == l_ik:
                            continue
                        ng_c = ng_d.get(c)
                        fi_c = fi_d.get(c)
                        if ng_c is None or fi_c is None:
                            continue
                        d_ng = ng_c - ng_0
                        d_fi = fi_c - fi_0
                        if d_ng >= H23_PURENEG_NG_MARGIN and d_fi >= H23_PURENEG_FI_MARGIN:
                            m_val = 0.5 * d_ng + 0.5 * d_fi
                            if m_val > best_m:
                                best_m, best_c, best_k = float(m_val), c, "pure_neg"
                if best_c is not None:
                    swap_candidates.append((best_m, mid, best_c, best_k))

        swap_candidates.sort(key=lambda x: -x[0])
        chosen_swaps = {mid: (c, k, m) for m, mid, c, k in swap_candidates[:H23_CAP_NEG_SWAP]}

        n_r2_changed = 0
        n_r1_swapped = 0
        new_rows = []
        for row in sub.itertuples(index=False):
            mid = str(row.molecule_id)
            lst = [v for v in str(row.smiles).split(";") if v]
            top = lst[:25]; tail = lst[25:]
            if mid not in unlocked or len(top) < 2:
                new_rows.append((mid, ";".join(lst)))
                continue

            res = list(top)
            # Component A: if chosen for surgical Neg/Dual Rank-1 swap, SWAP-ONLY (preserve rest order!)
            if mid in chosen_swaps:
                cand_s, kind, margin = chosen_swaps[mid]
                if cand_s in res[1:]:
                    idx_c = res.index(cand_s)
                    res = [cand_s, res[0]] + [x for j, x in enumerate(res) if j not in (0, idx_c)]
                    n_r1_swapped += 1
            elif H23_DO_P2_R2_25 and len(top) >= 3:
                # Component B: Pillar 2 R2-25 KEEP1 (same-formula slots 1..24 only, Rank-1 strictly locked!)
                l_fm = _formu(top[0])
                sf_slots = [i for i in range(1, len(top)) if l_fm and _formu(top[i]) == l_fm]
                if len(sf_slots) >= 2:
                    zs = []
                    for d_src in (gl_ft_scores, ice_ft_scores, f5_all_scores, ng_scores):
                        d_m = d_src.get(mid)
                        if d_m:
                            za = _z_arr([d_m.get(s) for s in top], floor_std=0.05)
                            if za is not None:
                                zs.append(za)
                    if zs:
                        mean_z = np.mean(np.stack(zs, axis=0), axis=0)
                        sc = np.array([-math.log(1.0 + i) + H23_R2_W * float(mean_z[i]) for i in range(len(top))], dtype=np.float64)
                        sf_sorted = sorted(sf_slots, key=lambda i: (-sc[i], i))
                        for slot_pos, src_i in zip(sf_slots, sf_sorted):
                            res[slot_pos] = top[src_i]
                        assert res[0] == top[0], f"KEEP1 violated on {mid}"
                        if res[1:] != top[1:]:
                            n_r2_changed += 1

            assert len(res) == len(top) and set(res) == set(top), f"Integrity error on {mid}"
            new_rows.append((mid, ";".join(res + tail)))

        if _is_dryrun:
            # Verify byte-identity on commit dry-run
            assert sub_p.read_bytes() == orig_bytes
            print(
                f"[H23a-DRYRUN] PASS | would_swap_r1={n_r1_swapped} (eligible={len(swap_candidates)}) "
                f"| would_r2_change={n_r2_changed} | submission.csv untouched | elapsed={time.time()-t_h23:.1f}s",
                flush=True,
            )
        else:
            out_df = pd.DataFrame(new_rows, columns=["molecule_id", "smiles"])
            assert len(out_df) == len(sub), "Row count mismatch"
            tmp_p = Path("/kaggle/working/submission_h23a.tmp.csv")
            out_df.to_csv(tmp_p, index=False)
            tmp_p.replace(sub_p)
            print(
                f"[H23a] DONE | r1_swapped={n_r1_swapped}/{len(swap_candidates)} (cap={H23_CAP_NEG_SWAP}) "
                f"| r2_25_changed={n_r2_changed} | elapsed={time.time()-t_h23:.1f}s",
                flush=True,
            )
    except Exception as _exc:
        print("[H23a] FAIL-CLOSED (0.532 submission.csv preserved):", _exc, flush=True)
        traceback.print_exc()
'''

H23B_CELL = r'''# ===== PHASE H23b (on 0.532): Ultra-Safe ZERO-Rank1-Touch Pillar 2 R2-25 KEEP1 + H21b FPNet@100 Rank-2 Rescue =====
# Design:
#   1. STRICTLY ZERO Rank-1 changes on every single molecule (assert res[0] == top[0]).
#   2. Strict Class-1 & APEX shield (lib_max >= 0.80 or apex_hit untouched).
#   3. Step A: FPNet@100 PubChem candidate retrieval ([-3.5, +5.0] ppm) on unlocked mols.
#   4. Step B: Score top-25 + new FPNet@100 candidates with GLACIER-ft soup5 + ICEBERG-ft soup5 +
#      FIORA-5f-soup + Neg-GLACIER 4-model.
#   5. Step C: Pillar 2 R2-25 KEEP1 (same-formula slots 1..24, gentle w=0.20) + H21b Rank-2 Rescue
#      (injects outside candidate at Rank-2 ONLY when >=2 independent Pillar-2 families agree with d>=0.05
#       AND rank it #1 among outside candidates; Rank-1 is NEVER touched!).
#   6. Fail-closed: any error leaves 0.532 submission.csv untouched. Commit mode runs 4-mol CUDA self-test.
import glob, json, math, os, subprocess, sys, time, traceback, types, warnings
from pathlib import Path
import numpy as np, pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi as Inchi, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

H23B_ON = True
H23B_LIB_LOCK_TAU = 0.80
H23B_R2_W = 0.20
H23B_END_HOURS = 8.40

t_h23b = time.time()
_nb_t0 = float(globals().get("NB_T0", t_h23b))

def _h23b_time_left_s():
    return max(0.0, H23B_END_HOURS * 3600.0 - (time.time() - _nb_t0))

if H23B_ON:
    try:
        sub_p = Path("/kaggle/working/submission.csv")
        assert sub_p.exists(), "submission.csv missing"
        sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
        orig_bytes = sub_p.read_bytes()

        nf_p = Path("/kaggle/working/frozen_candidate_evidence.parquet")
        assert nf_p.exists(), "frozen_candidate_evidence.parquet missing"
        nf = pd.read_parquet(nf_p, columns=["molecule_id", "library_max"])
        LIB_MAX = nf.groupby("molecule_id")["library_max"].max().to_dict()
        assert len(LIB_MAX) > 0, "LIB_MAX empty"

        _pre_apex_map = {}
        _apex_p = Path("/kaggle/working/submission_pre_apex_extlib.csv")
        if _apex_p.exists():
            _pre_df = pd.read_csv(_apex_p, dtype=str, keep_default_na=False)
            for _r in _pre_df.itertuples(index=False):
                _xs = [v for v in str(_r.smiles).split(";") if v]
                if _xs:
                    _pre_apex_map[str(_r.molecule_id)] = _xs[0]

        unlocked = {}
        for row in sub.itertuples(index=False):
            mid = str(row.molecule_id)
            top = [v for v in str(row.smiles).split(";") if v][:25]
            if len(top) < 3:
                continue
            ll = float(LIB_MAX.get(mid, 0.0) or 0.0)
            apex_hit = (mid in _pre_apex_map and _pre_apex_map[mid] != top[0])
            if ll < H23B_LIB_LOCK_TAU and not apex_hit:
                unlocked[mid] = top

        _is_dryrun = (not globals().get("IS_RERUN", False)) and (len(unlocked) == 0)
        if _is_dryrun:
            for row in sub.itertuples(index=False):
                mid = str(row.molecule_id)
                top = [v for v in str(row.smiles).split(";") if v][:25]
                if len(top) >= 3:
                    unlocked[mid] = top
                if len(unlocked) >= 4:
                    break
            print(f"[H23b] Commit dry-run: 4-mol CUDA self-test on {list(unlocked.keys())}", flush=True)
        else:
            print(f"[H23b] total={len(sub)} unlocked={len(unlocked)}", flush=True)

        test_hits = sorted(glob.glob("/kaggle/input/**/test.parquet", recursive=True), key=lambda p: (len(p), p))
        test_df = pd.read_parquet(test_hits[0])
        spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test_df.groupby("molecule_id", sort=False)}

        def _is_neg(r):
            a = str(r.adduct).strip()
            return a.endswith("-") or "neg" in str(getattr(r, "ionization_mode", "")).lower()

        _ik_memo, _fm_memo = {}, {}
        def _ik14(s):
            if s not in _ik_memo:
                m = Chem.MolFromSmiles(s)
                _ik_memo[s] = Inchi.MolToInchiKey(m)[:14] if m else ""
            return _ik_memo[s]

        def _formu(s):
            if s not in _fm_memo:
                m = Chem.MolFromSmiles(s)
                _fm_memo[s] = rdMolDescriptors.CalcMolFormula(m) if m else ""
            return _fm_memo[s]

        # ---- Step 1: FPNet@100 PubChem Retrieval on Unlocked Mols ----
        new_cands_by_mid = {}
        try:
            tier_dir = os.path.dirname(glob.glob("/kaggle/input/**/pc_mass.npy", recursive=True)[0])
            pc_mass = np.load(os.path.join(tier_dir, "pc_mass.npy"), mmap_mode="r")
            pc_off = np.load(os.path.join(tier_dir, "pc_off.npy"), mmap_mode="r")
            pc_smiles = np.load(os.path.join(tier_dir, "pc_smiles.npy"), mmap_mode="r")
            def _get_smi(r_idx):
                a, b = int(pc_off[r_idx]), int(pc_off[r_idx + 1])
                return bytes(pc_smiles[a:b]).decode("ascii", "ignore")

            fpi_code = os.path.dirname(glob.glob("/kaggle/input/**/fingerprint_index.py", recursive=True)[0])
            if fpi_code not in sys.path:
                sys.path.insert(0, fpi_code)
            from fingerprint_index import FingerprintIndex
            fpi_root = os.path.dirname(glob.glob("/kaggle/input/**/INDEX.json", recursive=True)[0])
            fpi = FingerprintIndex(fpi_root)

            _fp_hits_c = sorted(glob.glob("/kaggle/input/**/casmi/fpnet.py", recursive=True))
            _fp_code_c = os.path.dirname(os.path.dirname(_fp_hits_c[0]))
            if _fp_code_c in sys.path:
                sys.path.remove(_fp_code_c)
            sys.path.insert(0, _fp_code_c)
            for _k in [k for k in sys.modules if k == "casmi" or k.startswith("casmi.")]:
                del sys.modules[_k]
            from casmi import fpnet, chem
            fp_ckpts = sorted(glob.glob("/kaggle/input/**/fpnet_fold*.pt", recursive=True))
            fp_models = []
            for p in fp_ckpts:
                m = fpnet.load_model(p, "cpu")
                if isinstance(m, tuple):
                    m = m[0]
                m.eval()
                fp_models.append(m)

            ADDUCT_MASS = {
                "[M+H]+": 1.007276, "[M-H]-": -1.007276, "[M+Na]+": 22.989218, "[M+NH4]+": 18.033823,
                "[M+K]+": 38.963158, "[M-H2O+H]+": -17.003288, "[M-2H2O+H]+": -35.013853,
                "[M+HCOO]-": 44.998201, "[M+CH3COO]-": 59.013851, "[M-H2O-H]-": -19.018390,
            }
            with torch.no_grad():
                for mid, top in unlocked.items():
                    rows_g = spec_by_mid.get(mid, [])
                    items, masses = [], []
                    for r in rows_g:
                        ad = str(r.adduct).strip()
                        if ad in ADDUCT_MASS:
                            masses.append(float(r.precursor_mz) - ADDUCT_MASS[ad])
                        pm, pi = fpnet.prep_peaks(
                            np.array(r.ms2_mzs, np.float32),
                            np.array(r.ms2_normalized_intensities, np.float32),
                            float(r.precursor_mz),
                        )
                        mode_v = -1.0 if _is_neg(r) else 1.0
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
                    order = np.argsort(-sc)[:100]
                    cur_iks = {_ik14(s) for s in top}
                    added = []
                    for r_idx in rows[order]:
                        smi_s = _get_smi(r_idx)
                        k14 = _ik14(smi_s)
                        if k14 and k14 not in cur_iks:
                            cur_iks.add(k14)
                            added.append(smi_s)
                        if len(added) >= 30:
                            break
                    if added:
                        new_cands_by_mid[mid] = added
            del fp_models
            print(f"[H23b] FPNet@100 new cands for {len(new_cands_by_mid)} mols in {time.time()-t_h23b:.1f}s", flush=True)
        except Exception as _fpe:
            print("[H23b] FPNet@100 warn:", _fpe, flush=True)

        all_cands_by_mid = {mid: list(dict.fromkeys(unlocked[mid] + new_cands_by_mid.get(mid, []))) for mid in unlocked}
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ---- Step 2: GLACIER-ft soup5 + ICEBERG-ft soup5 subprocess ----
        gl_ft_scores, ice_ft_scores = {}, {}
        if _h23b_time_left_s() > 600:
            try:
                _gl_pkg = str(Path(sorted(glob.glob("/kaggle/input/**/gl_runner.py", recursive=True))[0]).parent)
                _ice_pkg = str(Path(sorted(glob.glob("/kaggle/input/**/ice_runner.py", recursive=True))[0]).parent)
                _gl_ft_pt = sorted(glob.glob("/kaggle/input/**/glacier_h20_soup5_inten_fp32.pt", recursive=True))[0]
                _ice_ft_pt = sorted(glob.glob("/kaggle/input/**/iceberg_h20_soup5_inten_fp32.pt", recursive=True))[0]
                _site_p2 = "/kaggle/working/ice_site" if Path("/kaggle/working/ice_site/.ice_site_ok").exists() else "/kaggle/working/p2_site"
                _COV6 = {"[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+"}
                _ALIAS = {"[M-2H2O+H]+": "[M-H4O2+H]+"}
                _p2_in = []
                for mid, _all_cs in all_cands_by_mid.items():
                    sps = []
                    for r in spec_by_mid.get(mid, []):
                        ad = _ALIAS.get(str(r.adduct), str(r.adduct))
                        if ad not in _COV6:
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
                    if sps:
                        _p2_in.append({"mid": mid, "cands": _all_cs, "spectra": sps})
                if _p2_in:
                    Path("/kaggle/working/h23b_p2_in.json").write_text(json.dumps(_p2_in))
                    _sub_py = Path("/kaggle/working/run_h23b_p2.py")
                    _sub_py.write_text(
                        'import glob as _g, json, pathlib as _pl, subprocess as _sp2, sys, time, types, torch\n'
                        'in_mols = json.load(open("/kaggle/working/h23b_p2_in.json"))\n'
                        'gl_pkg, ice_pkg, gl_pt, ice_pt, site_dir = sys.argv[1:6]\n'
                        'dev = "cuda" if torch.cuda.is_available() else "cpu"\n'
                        'try:\n'
                        '    sys.path.insert(0, gl_pkg)\n'
                        '    import gl_runner as gl\n'
                        '    _use_site = site_dir if _pl.Path(site_dir, ".ice_site_ok").exists() else "none"\n'
                        '    if _use_site == "none":\n'
                        '        _pl.Path(site_dir).mkdir(parents=True, exist_ok=True)\n'
                        '        _wh = sorted(_g.glob(ice_pkg + "/wheels/*-none-any.whl"))\n'
                        '        if _wh: _sp2.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", site_dir] + _wh, check=True)\n'
                        '        if site_dir not in sys.path: sys.path.insert(0, site_dir)\n'
                        '    gl.setup_env(types.SimpleNamespace(pkg=gl_pkg, site=_use_site, wheels=None, any_rdkit=True), print)\n'
                        '    gl.COV = ("[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+")\n'
                        '    m_gl = gl.load_model(gl_pkg, dev, print)\n'
                        '    m_gl.load_state_dict(torch.load(gl_pt, map_location="cpu", weights_only=True), strict=False)\n'
                        '    m_gl.eval()\n'
                        '    plans, jobs, cmap = {}, set(), {}\n'
                        '    for mol in in_mols:\n'
                        '        mid, cs = mol["mid"], mol["cands"]\n'
                        '        c_ok = []\n'
                        '        for s in cs:\n'
                        '            if s not in cmap: cmap[s] = s if gl.smiles_ok(s)[0] else None\n'
                        '            if cmap[s]: c_ok.append(s)\n'
                        '        pl = gl.molecule_plan(mol)\n'
                        '        if pl and c_ok:\n'
                        '            plans[mid] = (pl, cs, c_ok)\n'
                        '            jobs |= gl.molecule_jobs(pl, c_ok)\n'
                        '    pr = gl.Predictor(m_gl, dev, 32, print)\n'
                        '    pr.predict(sorted(jobs), time.time() + 900)\n'
                        '    out_gl = {mid: {s: gl.score_molecule(pl, c_ok, pr.cache).get(s) for s in cs} for mid, (pl, cs, c_ok) in plans.items()}\n'
                        '    json.dump(out_gl, open("/kaggle/working/h23b_gl_ft_out.json", "w"))\n'
                        '    print(f"[H23b-P2] GLACIER-ft soup5 scored={len(out_gl)} mols", flush=True)\n'
                        '    del m_gl, pr\n'
                        '    torch.cuda.empty_cache()\n'
                        'except Exception as e:\n'
                        '    print("[H23b-P2] GLACIER-ft warn:", e, flush=True)\n'
                        'try:\n'
                        '    sys.path.insert(0, ice_pkg)\n'
                        '    import ice_runner as ice\n'
                        '    _use_site2 = site_dir if _pl.Path(site_dir, ".ice_site_ok").exists() else "none"\n'
                        '    if _use_site2 == "none" and site_dir not in sys.path: sys.path.insert(0, site_dir)\n'
                        '    ice.setup_env(types.SimpleNamespace(pkg=ice_pkg, site=_use_site2, wheels=None, any_rdkit=True), print)\n'
                        '    ice.COV = ("[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+")\n'
                        '    m_ic = ice.load_model(ice_pkg, dev, print)\n'
                        '    m_ic.inten_model_obj.load_state_dict(torch.load(ice_pt, map_location="cpu", weights_only=True), strict=True)\n'
                        '    m_ic.eval()\n'
                        '    plans, jobs, okm = {}, set(), {}\n'
                        '    for mol in in_mols:\n'
                        '        mid, cs = mol["mid"], mol["cands"]\n'
                        '        c_ok = []\n'
                        '        for s in cs:\n'
                        '            if s not in okm: okm[s] = ice.smiles_ok(s)[0]\n'
                        '            if okm[s]: c_ok.append(s)\n'
                        '        pl = ice.molecule_plan(mol)\n'
                        '        if pl and c_ok:\n'
                        '            plans[mid] = (pl, cs, c_ok)\n'
                        '            jobs |= ice.molecule_jobs(pl, c_ok)\n'
                        '    pr = ice.Predictor(m_ic, dev, 32, print)\n'
                        '    pr.predict(sorted(jobs), time.time() + 900)\n'
                        '    out_ic = {mid: {s: ice.score_molecule(pl, c_ok, pr.cache).get(s) for s in cs} for mid, (pl, cs, c_ok) in plans.items()}\n'
                        '    json.dump(out_ic, open("/kaggle/working/h23b_ice_ft_out.json", "w"))\n'
                        '    print(f"[H23b-P2] ICEBERG-ft soup5 scored={len(out_ic)} mols", flush=True)\n'
                        'except Exception as e:\n'
                        '    print("[H23b-P2] ICEBERG-ft warn:", e, flush=True)\n'
                    )
                    subprocess.run([sys.executable, str(_sub_py), _gl_pkg, _ice_pkg, _gl_ft_pt, _ice_ft_pt, _site_p2], timeout=1800)
                    if Path("/kaggle/working/h23b_gl_ft_out.json").exists():
                        gl_ft_scores = json.load(open("/kaggle/working/h23b_gl_ft_out.json"))
                    if Path("/kaggle/working/h23b_ice_ft_out.json").exists():
                        ice_ft_scores = json.load(open("/kaggle/working/h23b_ice_ft_out.json"))
            except Exception as _p2e:
                print("[H23b] Pillar2 warn:", _p2e, flush=True)

        # ---- Step 3: 5-Fold Contrastive FIORA Soup ----
        f5_scores = {}
        if _h23b_time_left_s() > 400:
            try:
                _fio = sorted(glob.glob("/kaggle/input/**/casmi26-fiora-os-v1", recursive=True))[0]
                _site = "/kaggle/working/fiora_site"
                os.makedirs(_site, exist_ok=True)
                _whls = [w for w in sorted(glob.glob(os.path.join(_fio, "**", "*.whl"), recursive=True)) if "none-any.whl" in w]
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
                for _stub in ("fastobo", "fiora.visualization", "fiora.visualization.spectrum_visualizer"):
                    if _stub not in sys.modules:
                        sys.modules[_stub] = types.ModuleType(_stub)
                _shim = sorted(glob.glob("/kaggle/input/**/casmi26-glacier/shim", recursive=True))
                if _shim and _shim[0] not in sys.path:
                    sys.path.insert(0, _shim[0])
                _orig_run = fs.subprocess.run
                fs.subprocess.run = lambda *a, **k: type("R", (), {"returncode": 0, "stderr": ""})()
                try:
                    fs.setup(device="cuda" if dev.type == "cuda" else "cpu")
                finally:
                    fs.subprocess.run = _orig_run
                from fiora.GNN.FioraModel import FioraModel
                fiora_base_pt = glob.glob(os.path.join(_fio, "**", "fiora_OS_v1.0.0_state.pt"), recursive=True)[0].replace("_state.pt", ".pt")
                _h20_hps = sorted(glob.glob("/kaggle/input/**/fiora_h20_f*_contrastive_fp16.pt", recursive=True))
                _sds = [torch.load(hp, map_location="cpu", weights_only=False) for hp in _h20_hps]
                _soup_sd = {k: (sum(sd[k].float() for sd in _sds) / len(_sds)).to(_sds[0][k].dtype) if _sds[0][k].is_floating_point() else _sds[0][k] for k in _sds[0].keys()}
                F_SOUP = FioraModel.load_from_state_dict(fiora_base_pt).eval().to(dev)
                F_SOUP.load_state_dict(_soup_sd, strict=False)
                del _sds, _soup_sd

                fi_deadline = min(time.time() + 1800.0, _nb_t0 + H23B_END_HOURS * 3600.0 - 300.0)
                for mid, _all_cs in all_cands_by_mid.items():
                    if time.time() >= fi_deadline:
                        break
                    specs = []
                    for r in spec_by_mid.get(mid, []):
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
                    f5_scores[mid] = {}
                    for smi in _all_cs:
                        if time.time() >= fi_deadline:
                            break
                        m_obj = fs.make_metabolite(smi, *conds[0])
                        if m_obj is None:
                            continue
                        try:
                            sims = []
                            for adduct, ev in conds:
                                m_obj.add_metadata(fs._meta(adduct, ev), fs._S["setup_enc"], fs._S["rt_enc"])
                                with torch.no_grad():
                                    so = fs._S["sim"].simulate_and_score(m_obj, F_SOUP, "compiled_probsALL", query_peaks=None)["sim_peaks"]
                                pm, pi = np.asarray(so["mz"], float), np.asarray(so["intensity"], float)
                                o = np.argsort(pm); pm, pi = pm[o], pi[o]
                                for a_s, e_s, mz_s, it_s in specs:
                                    if a_s == adduct and e_s == ev:
                                        sims.append(float(fs.entropy_sim(mz_s, it_s, pm, pi)))
                            if sims:
                                f5_scores[mid][smi] = float(np.mean(sims))
                        except Exception:
                            continue
                del F_SOUP
                torch.cuda.empty_cache()
                print(f"[H23b] FIORA soup5 scored={len(f5_scores)} mols in {time.time()-t_h23b:.1f}s", flush=True)
            except Exception as _fe:
                print("[H23b] FIORA warn:", _fe, flush=True)

        # ---- Step 4: Neg-GLACIER 4-Model Ensemble ----
        ng_scores = {}
        if _h23b_time_left_s() > 180:
            try:
                from concurrent.futures import ProcessPoolExecutor
                rt_hits = sorted(glob.glob("/kaggle/input/**/phase_h13_overlay.py", recursive=True)) or \
                          sorted(glob.glob("/kaggle/input/**/neg_glacier.py", recursive=True))
                rt_dir = Path(rt_hits[0]).parent
                for cand in (rt_dir, rt_dir / "casmi", rt_dir / "casmi" / "casmi"):
                    _cs = str(cand)
                    if _cs in sys.path:
                        sys.path.remove(_cs)
                    sys.path.insert(0, _cs)
                for _k in [k for k in sys.modules if k == "casmi" or k.startswith("casmi.")]:
                    del sys.modules[_k]
                from casmi.neg_glacier import NegGLACIERNet, featurize_neg_glacier, spectral_entropy_sim, channel_mzs_from_frag_mass
                from casmi.mol2spec import map_adduct_id, map_inst_id

                ck_paths = []
                for tag in ["neg_glacier_v1_ema", "neg_glacier_v2_ext_ema", "neg_glacier_v3_entropy_ema", "neg_glacier_v4_physfix_ema"]:
                    hits = sorted(glob.glob(f"/kaggle/input/**/{tag}.pt", recursive=True))
                    if hits:
                        ck_paths.append((Path(hits[0]), 0.2 if "v1" in tag else 0.25 if "v2" in tag else 0.35 if "v3" in tag else 0.2))
                NETS = []
                for path, w in ck_paths:
                    ck = torch.load(str(path), map_location="cpu", weights_only=False)
                    sd = {k.replace("_orig_mod.", ""): v for k, v in ck.get("state_dict", ck).items()}
                    d_model = int(sd["sub_head.weight"].shape[1])
                    d_cond = int(sd["nl_head.weight"].shape[1]) - d_model
                    na = sum(1 for k in sd if k.startswith("atom_layers.") and k.endswith(".norm1.weight"))
                    nfl = sum(1 for k in sd if k.startswith("frag_layers.") and k.endswith(".norm1.weight"))
                    net = NegGLACIERNet(d_model=d_model, d_cond=d_cond, n_atom_layers=na, n_frag_layers=nfl, n_heads=8, dropout=0.10).to(dev)
                    net.load_state_dict(sd, strict=True)
                    net.eval()
                    NETS.append((net, w))

                def _feat_ng_h23b(smi):
                    try:
                        return smi, featurize_neg_glacier(smi)
                    except Exception:
                        return smi, None

                rows_ng = [(mid, s) for mid, _all_cs in all_cands_by_mid.items()
                           if any(_is_neg(r) for r in spec_by_mid.get(mid, []))
                           for s in _all_cs]
                df_ng = pd.DataFrame(rows_ng, columns=["molecule_id", "smiles"])
                uniq_ng = df_ng["smiles"].unique().tolist() if len(df_ng) else []
                smi_to_f = {}
                if uniq_ng:
                    try:
                        with ProcessPoolExecutor(max_workers=4) as ex:
                            for s, f in ex.map(_feat_ng_h23b, uniq_ng, chunksize=32):
                                if f is not None:
                                    smi_to_f[s] = f
                    except Exception:
                        for s in uniq_ng:
                            _, f = _feat_ng_h23b(s)
                            if f is not None:
                                smi_to_f[s] = f
                smi_list = list(smi_to_f.keys())
                smi_to_idx = {s: i for i, s in enumerate(smi_list)}
                n_m = len(smi_list)
                H_F = {}
                if n_m > 0:
                    with torch.inference_mode():
                        for ni, (net, _) in enumerate(NETS):
                            d_model = int(net.sub_head.weight.shape[1])
                            hf_all = torch.empty((n_m, 96, d_model), dtype=torch.float32, device=dev)
                            fv_all = torch.empty((n_m, 96), dtype=torch.bool, device=dev)
                            for st in range(0, n_m, 128):
                                ch = [smi_to_f[s] for s in smi_list[st:st+128]]
                                az = torch.from_numpy(np.stack([x["atom_z"] for x in ch])).to(dev)
                                af = torch.from_numpy(np.stack([x["atom_feat"] for x in ch])).to(dev)
                                bm = torch.from_numpy(np.stack([x["bond_mat"] for x in ch])).to(dev)
                                na_t = torch.tensor([int(x["n_atoms"]) for x in ch], dtype=torch.long, device=dev)
                                fb = torch.from_numpy(np.stack([x["frag_bits"] for x in ch])).to(dev)
                                fp = torch.from_numpy(np.stack([x["frag_phys"] for x in ch])).to(dev)
                                nf_t = torch.tensor([int(x["n_frags"]) for x in ch], dtype=torch.long, device=dev)
                                hf, fv = net.encode_graph_and_frags(az, af, bm, na_t, fb, fp, nf_t)
                                hf_all[st:st+len(ch)] = hf.float()
                                fv_all[st:st+len(ch)] = fv
                            H_F[ni] = (hf_all, fv_all)
                        for mid, grp in df_ng.groupby("molecule_id", sort=False):
                            mid_s = str(mid)
                            ns = [r for r in spec_by_mid.get(mid_s, []) if _is_neg(r)]
                            smis = grp["smiles"].tolist()
                            vpos = [p for p, s in enumerate(smis) if s in smi_to_idx]
                            if not ns or not vpos:
                                continue
                            mi_t = torch.tensor([smi_to_idx[smis[p]] for p in vpos], dtype=torch.long, device=dev)
                            B = len(vpos)
                            sim_sum = np.zeros(B, dtype=np.float64); sim_cnt = np.zeros(B, dtype=np.int32)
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
                                add_id = map_adduct_id(str(r.adduct)); inst_id = map_inst_id(str(getattr(r, "instrument_type", "timsTOF")))
                                preds = []; wsum = 0.0
                                for ni, (net, w) in enumerate(NETS):
                                    hf_all, fv_all = H_F[ni]
                                    pr = net.forward_from_frags(
                                        hf_all[mi_t], fv_all[mi_t],
                                        torch.full((B,), add_id, dtype=torch.long, device=dev),
                                        torch.full((B,), inst_id, dtype=torch.long, device=dev),
                                        torch.full((B,), ce_f, dtype=torch.float32, device=dev),
                                        torch.full((B,), pmz, dtype=torch.float32, device=dev),
                                    ).float().cpu().numpy()
                                    preds.append(w * pr); wsum += w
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
                            ng_scores[mid_s] = {smis[p]: float(sim_sum[j] / sim_cnt[j]) for j, p in enumerate(vpos) if sim_cnt[j] > 0}
                del NETS, H_F
                torch.cuda.empty_cache()
                print(f"[H23b] NegGL scored={len(ng_scores)} mols in {time.time()-t_h23b:.1f}s", flush=True)
            except Exception as _nge:
                print("[H23b] NegGL warn:", _nge, flush=True)

        # ---- Step 5: Pillar 2 R2-25 KEEP1 + H21b Rank-2 Rescue (STRICT ZERO Rank-1 touch!) ----
        def _z_arr(vals, floor_std=0.05):
            arr = np.asarray([np.nan if x is None else float(x) for x in vals], dtype=np.float64)
            valid = np.isfinite(arr)
            if valid.sum() < 2:
                return None
            mu = float(arr[valid].mean())
            sd = max(float(arr[valid].std()), floor_std)
            out = np.zeros(len(arr), dtype=np.float64)
            out[valid] = (arr[valid] - mu) / sd
            return out

        n_r2_changed = 0
        n_inj = 0
        new_rows = []
        for row in sub.itertuples(index=False):
            mid = str(row.molecule_id)
            lst = [v for v in str(row.smiles).split(";") if v]
            top = lst[:25]; tail = lst[25:]
            if mid not in unlocked or len(top) < 3:
                new_rows.append((mid, ";".join(lst)))
                continue

            res = list(top)
            # 5a: Pillar 2 R2-25 KEEP1 (same-formula slots 1..24 only)
            l_fm = _formu(top[0])
            sf_slots = [i for i in range(1, len(top)) if l_fm and _formu(top[i]) == l_fm]
            if len(sf_slots) >= 2:
                zs = []
                for d_src in (gl_ft_scores, ice_ft_scores, f5_scores, ng_scores):
                    d_m = d_src.get(mid)
                    if d_m:
                        za = _z_arr([d_m.get(s) for s in top], floor_std=0.05)
                        if za is not None:
                            zs.append(za)
                if zs:
                    mean_z = np.mean(np.stack(zs, axis=0), axis=0)
                    sc = np.array([-math.log(1.0 + i) + H23B_R2_W * float(mean_z[i]) for i in range(len(top))], dtype=np.float64)
                    sf_sorted = sorted(sf_slots, key=lambda i: (-sc[i], i))
                    for slot_pos, src_i in zip(sf_slots, sf_sorted):
                        res[slot_pos] = top[src_i]
                    if res[1:] != top[1:]:
                        n_r2_changed += 1

            # 5b: H21b FPNet@100 Rank-2 Rescue (strictly inserts at index 1, Rank-1 NEVER touched!)
            if mid in new_cands_by_mid:
                gl_ref = max([x for x in (gl_ft_scores.get(mid, {}).get(s) for s in res[1:3]) if x is not None], default=None)
                ic_ref = max([x for x in (ice_ft_scores.get(mid, {}).get(s) for s in res[1:3]) if x is not None], default=None)
                f5_ref = max([x for x in (f5_scores.get(mid, {}).get(s) for s in res[1:3]) if x is not None], default=None)
                ng_ref = max([x for x in (ng_scores.get(mid, {}).get(s) for s in res[1:3]) if x is not None], default=None)

                top1_fams = {}
                for fam, d_src in (("gl_ft", gl_ft_scores), ("ice_ft", ice_ft_scores), ("f5_con", f5_scores), ("ng", ng_scores)):
                    vs = [(d_src.get(mid, {}).get(s), s) for s in new_cands_by_mid[mid] if d_src.get(mid, {}).get(s) is not None]
                    if vs:
                        top1_fams[fam] = max(vs, key=lambda x: x[0])[1]

                best_s, best_sc = None, -1e9
                for s in new_cands_by_mid[mid]:
                    if s in res:
                        continue
                    v = 0; diffs = []; top1_cnt = 0
                    for fam, d_src, r_val in (("gl_ft", gl_ft_scores, gl_ref), ("ice_ft", ice_ft_scores, ic_ref),
                                              ("f5_con", f5_scores, f5_ref), ("ng", ng_scores, ng_ref)):
                        val = d_src.get(mid, {}).get(s)
                        if val is not None and r_val is not None:
                            diffs.append(val - r_val)
                            if (val - r_val) >= 0.05:
                                v += 1
                            if top1_fams.get(fam) == s:
                                top1_cnt += 1
                    if v >= 2 and diffs and np.mean(diffs) >= 0.05 and top1_cnt >= 2:
                        sc = float(np.mean(diffs))
                        if sc > best_sc:
                            best_sc = sc; best_s = s
                if best_s is not None and best_s not in res:
                    res = [res[0], best_s] + res[1:24]
                    n_inj += 1

            assert res[0] == top[0] and len(res) <= 25, f"KEEP1 violated on {mid}"
            new_rows.append((mid, ";".join(res + tail)))

        if _is_dryrun:
            assert sub_p.read_bytes() == orig_bytes
            print(
                f"[H23b-DRYRUN] PASS | would_r2_change={n_r2_changed} | would_inj_r2={n_inj} "
                f"| r1_moved=0 | submission.csv untouched | elapsed={time.time()-t_h23b:.1f}s",
                flush=True,
            )
        else:
            out_df = pd.DataFrame(new_rows, columns=["molecule_id", "smiles"])
            assert len(out_df) == len(sub), "Row count mismatch"
            tmp_p = Path("/kaggle/working/submission_h23b.tmp.csv")
            out_df.to_csv(tmp_p, index=False)
            tmp_p.replace(sub_p)
            print(
                f"[H23b] DONE | r2_25_changed={n_r2_changed} | r2_rescued={n_inj} | r1_moved=0 "
                f"| elapsed={time.time()-t_h23b:.1f}s",
                flush=True,
            )
    except Exception as _exc:
        print("[H23b] FAIL-CLOSED (0.532 submission.csv preserved):", _exc, flush=True)
        traceback.print_exc()
'''


H23C_CELL = r'''# ===== PHASE H23c (on 0.532): Generalized Multi-Physics 0.532 =====
# Combines ALL 4 zero-overfit, physics-grounded generalization upgrades on verified 0.532:
#   1. FIORA Adduct Proxy: maps [M+NH4]+/[M-H2O+H]+/[M-2H2O+H]+ -> [M+H]+ and
#      [M+HCOO]-/[M+CH3COO]-/[M-H2O-H]- -> [M-H]- ONLY when direct mode is absent (closes ~21% NH4/formate blind spot).
#   2. Scale-Invariant Hybrid Z-RRF (0.75*z + 0.25*RRF_k4, w=0.25, ZERO learned weights) across 4 independent
#      forward-MS2 physics families (GLACIER-ft soup5, ICEBERG-ft soup5, FIORA-5f-soup+Proxy, Neg-GLACIER 4-model)
#      on same-formula Ranks 2-25 (reduces PubChem popularity-prior overfitting for 69% Private LB).
#   3. Surgical Neg/Dual Rank-1 Swap (same-formula only, strict AND-gate, cap=12, swap-only, ZERO Pos R1 swaps).
#   4. H21b FPNet@100 Rank-2 Rescue (inserts outside PubChem candidate at Rank-2 when >=2 Pillar-2 families agree
#      with d>=0.05 and rank it #1; NEVER touches Rank-1) + Tautomer-Canonical InChIKey14 dedup check.
#   5. Fail-closed: any error preserves 0.532 submission.csv untouched; commit mode runs 4-mol CUDA self-test.
import glob, json, math, os, subprocess, sys, time, traceback, types, warnings
from pathlib import Path
import numpy as np, pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi as Inchi, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

H23C_ON = True
H23C_LIB_LOCK_TAU = 0.80
H23C_CAP_NEG_SWAP = 12
H23C_DUAL_NEG_MARGIN = 0.10
H23C_DUAL_GL_LEADER_MAX = 0.70
H23C_PURENEG_NG_MARGIN = 0.12
H23C_PURENEG_FI_MARGIN = 0.08
H23C_R2_W = 0.25
H23C_RRF_ALPHA = 0.25
H23C_END_HOURS = 8.40

FIORA_POS_PROXY = {"[M+NH4]+": "[M+H]+", "[M-H2O+H]+": "[M+H]+", "[M-2H2O+H]+": "[M+H]+"}
FIORA_NEG_PROXY = {
    "[M+HCOO]-": "[M-H]-", "[M+CH2O2-H]-": "[M-H]-",
    "[M+CH3COO]-": "[M-H]-", "[M+C2H4O2-H]-": "[M-H]-",
    "[M-H2O-H]-": "[M-H]-",
}

t_h23c = time.time()
_nb_t0 = float(globals().get("NB_T0", t_h23c))

def _h23c_time_left_s():
    return max(0.0, H23C_END_HOURS * 3600.0 - (time.time() - _nb_t0))

if H23C_ON:
    try:
        sub_p = Path("/kaggle/working/submission.csv")
        assert sub_p.exists(), "submission.csv missing"
        sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
        orig_bytes = sub_p.read_bytes()

        nf_p = Path("/kaggle/working/frozen_candidate_evidence.parquet")
        assert nf_p.exists(), "frozen_candidate_evidence.parquet missing"
        nf = pd.read_parquet(nf_p, columns=["molecule_id", "library_max"])
        LIB_MAX = nf.groupby("molecule_id")["library_max"].max().to_dict()
        assert len(LIB_MAX) > 0, "LIB_MAX empty"

        _pre_apex_map = {}
        _apex_p = Path("/kaggle/working/submission_pre_apex_extlib.csv")
        if _apex_p.exists():
            _pre_df = pd.read_csv(_apex_p, dtype=str, keep_default_na=False)
            for _r in _pre_df.itertuples(index=False):
                _xs = [v for v in str(_r.smiles).split(";") if v]
                if _xs:
                    _pre_apex_map[str(_r.molecule_id)] = _xs[0]

        unlocked = {}
        for row in sub.itertuples(index=False):
            mid = str(row.molecule_id)
            top = [v for v in str(row.smiles).split(";") if v][:25]
            if len(top) < 3:
                continue
            ll = float(LIB_MAX.get(mid, 0.0) or 0.0)
            apex_hit = (mid in _pre_apex_map and _pre_apex_map[mid] != top[0])
            if ll < H23C_LIB_LOCK_TAU and not apex_hit:
                unlocked[mid] = top

        _is_dryrun = (not globals().get("IS_RERUN", False)) and (len(unlocked) == 0)
        if _is_dryrun:
            for row in sub.itertuples(index=False):
                mid = str(row.molecule_id)
                top = [v for v in str(row.smiles).split(";") if v][:25]
                if len(top) >= 3:
                    unlocked[mid] = top
                if len(unlocked) >= 4:
                    break
            print(f"[H23c] Commit dry-run: 4-mol CUDA self-test on {list(unlocked.keys())}", flush=True)
        else:
            print(f"[H23c] total={len(sub)} unlocked={len(unlocked)}", flush=True)

        test_hits = sorted(glob.glob("/kaggle/input/**/test.parquet", recursive=True), key=lambda p: (len(p), p))
        test_df = pd.read_parquet(test_hits[0])
        spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test_df.groupby("molecule_id", sort=False)}

        def _is_neg(r):
            a = str(r.adduct).strip()
            return a.endswith("-") or "neg" in str(getattr(r, "ionization_mode", "")).lower()

        neg_mids = {m for m in unlocked if any(_is_neg(r) for r in spec_by_mid.get(m, []))}
        pos_mids = {m for m in unlocked if any(not _is_neg(r) for r in spec_by_mid.get(m, []))}
        dual_mids = neg_mids & pos_mids

        _taut_enum = rdMolStandardize.TautomerEnumerator()
        _ik_memo, _tik_memo, _fm_memo = {}, {}, {}
        def _ik14(s):
            if s not in _ik_memo:
                m = Chem.MolFromSmiles(s)
                _ik_memo[s] = Inchi.MolToInchiKey(m)[:14] if m else ""
            return _ik_memo[s]

        def _taut_ik14(s):
            if s not in _tik_memo:
                try:
                    m = Chem.MolFromSmiles(s)
                    if m is None:
                        _tik_memo[s] = ""
                    else:
                        cm = _taut_enum.Canonicalize(m)
                        _tik_memo[s] = Inchi.MolToInchiKey(cm)[:14]
                except Exception:
                    _tik_memo[s] = _ik14(s)
            return _tik_memo[s]

        def _formu(s):
            if s not in _fm_memo:
                m = Chem.MolFromSmiles(s)
                _fm_memo[s] = rdMolDescriptors.CalcMolFormula(m) if m else ""
            return _fm_memo[s]

        # ---- Step 1: FPNet@100 PubChem Retrieval ----
        new_cands_by_mid = {}
        try:
            tier_dir = os.path.dirname(glob.glob("/kaggle/input/**/pc_mass.npy", recursive=True)[0])
            pc_mass = np.load(os.path.join(tier_dir, "pc_mass.npy"), mmap_mode="r")
            pc_off = np.load(os.path.join(tier_dir, "pc_off.npy"), mmap_mode="r")
            pc_smiles = np.load(os.path.join(tier_dir, "pc_smiles.npy"), mmap_mode="r")
            def _get_smi(r_idx):
                a, b = int(pc_off[r_idx]), int(pc_off[r_idx + 1])
                return bytes(pc_smiles[a:b]).decode("ascii", "ignore")

            fpi_code = os.path.dirname(glob.glob("/kaggle/input/**/fingerprint_index.py", recursive=True)[0])
            if fpi_code not in sys.path:
                sys.path.insert(0, fpi_code)
            from fingerprint_index import FingerprintIndex
            fpi_root = os.path.dirname(glob.glob("/kaggle/input/**/INDEX.json", recursive=True)[0])
            fpi = FingerprintIndex(fpi_root)

            _fp_hits_c = sorted(glob.glob("/kaggle/input/**/casmi/fpnet.py", recursive=True))
            _fp_code_c = os.path.dirname(os.path.dirname(_fp_hits_c[0]))
            if _fp_code_c in sys.path:
                sys.path.remove(_fp_code_c)
            sys.path.insert(0, _fp_code_c)
            for _k in [k for k in sys.modules if k == "casmi" or k.startswith("casmi.")]:
                del sys.modules[_k]
            from casmi import fpnet, chem
            fp_ckpts = sorted(glob.glob("/kaggle/input/**/fpnet_fold*.pt", recursive=True))
            fp_models = []
            for p in fp_ckpts:
                m = fpnet.load_model(p, "cpu")
                if isinstance(m, tuple):
                    m = m[0]
                m.eval()
                fp_models.append(m)

            ADDUCT_MASS = {
                "[M+H]+": 1.007276, "[M-H]-": -1.007276, "[M+Na]+": 22.989218, "[M+NH4]+": 18.033823,
                "[M+K]+": 38.963158, "[M-H2O+H]+": -17.003288, "[M-2H2O+H]+": -35.013853,
                "[M+HCOO]-": 44.998201, "[M+CH3COO]-": 59.013851, "[M-H2O-H]-": -19.018390,
            }
            with torch.no_grad():
                for mid, top in unlocked.items():
                    rows_g = spec_by_mid.get(mid, [])
                    items, masses = [], []
                    for r in rows_g:
                        ad = str(r.adduct).strip()
                        if ad in ADDUCT_MASS:
                            masses.append(float(r.precursor_mz) - ADDUCT_MASS[ad])
                        pm, pi = fpnet.prep_peaks(
                            np.array(r.ms2_mzs, np.float32),
                            np.array(r.ms2_normalized_intensities, np.float32),
                            float(r.precursor_mz),
                        )
                        mode_v = -1.0 if _is_neg(r) else 1.0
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
                    order = np.argsort(-sc)[:100]
                    cur_tiks = {_taut_ik14(s) for s in top}
                    added = []
                    for r_idx in rows[order]:
                        smi_s = _get_smi(r_idx)
                        tk = _taut_ik14(smi_s)
                        if tk and tk not in cur_tiks:
                            cur_tiks.add(tk)
                            added.append(smi_s)
                        if len(added) >= 30:
                            break
                    if added:
                        new_cands_by_mid[mid] = added
            del fp_models
            print(f"[H23c] FPNet@100 new cands for {len(new_cands_by_mid)} mols in {time.time()-t_h23c:.1f}s", flush=True)
        except Exception as _fpe:
            print("[H23c] FPNet@100 warn:", _fpe, flush=True)

        all_cands_by_mid = {mid: list(dict.fromkeys(unlocked[mid] + new_cands_by_mid.get(mid, []))) for mid in unlocked}
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ---- Step 2: GLACIER-ft soup5 + ICEBERG-ft soup5 subprocess ----
        gl_ft_scores, ice_ft_scores = {}, {}
        if pos_mids and _h23c_time_left_s() > 600:
            try:
                _gl_pkg = str(Path(sorted(glob.glob("/kaggle/input/**/gl_runner.py", recursive=True))[0]).parent)
                _ice_pkg = str(Path(sorted(glob.glob("/kaggle/input/**/ice_runner.py", recursive=True))[0]).parent)
                _gl_ft_pt = sorted(glob.glob("/kaggle/input/**/glacier_h20_soup5_inten_fp32.pt", recursive=True))[0]
                _ice_ft_pt = sorted(glob.glob("/kaggle/input/**/iceberg_h20_soup5_inten_fp32.pt", recursive=True))[0]
                _site_p2 = "/kaggle/working/ice_site" if Path("/kaggle/working/ice_site/.ice_site_ok").exists() else "/kaggle/working/p2_site"
                _COV6 = {"[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+"}
                _ALIAS = {"[M-2H2O+H]+": "[M-H4O2+H]+"}
                _p2_in = []
                for mid in pos_mids:
                    sps = []
                    for r in spec_by_mid.get(mid, []):
                        ad = _ALIAS.get(str(r.adduct), str(r.adduct))
                        if ad not in _COV6:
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
                    if sps:
                        _p2_in.append({"mid": mid, "cands": all_cands_by_mid[mid], "spectra": sps})
                if _p2_in:
                    Path("/kaggle/working/h23c_p2_in.json").write_text(json.dumps(_p2_in))
                    _sub_py = Path("/kaggle/working/run_h23c_p2.py")
                    _sub_py.write_text(
                        'import glob as _g, json, pathlib as _pl, subprocess as _sp2, sys, time, types, torch\n'
                        'in_mols = json.load(open("/kaggle/working/h23c_p2_in.json"))\n'
                        'gl_pkg, ice_pkg, gl_pt, ice_pt, site_dir = sys.argv[1:6]\n'
                        'dev = "cuda" if torch.cuda.is_available() else "cpu"\n'
                        'try:\n'
                        '    sys.path.insert(0, gl_pkg)\n'
                        '    import gl_runner as gl\n'
                        '    _use_site = site_dir if _pl.Path(site_dir, ".ice_site_ok").exists() else "none"\n'
                        '    if _use_site == "none":\n'
                        '        _pl.Path(site_dir).mkdir(parents=True, exist_ok=True)\n'
                        '        _wh = sorted(_g.glob(ice_pkg + "/wheels/*-none-any.whl"))\n'
                        '        if _wh: _sp2.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", site_dir] + _wh, check=True)\n'
                        '        if site_dir not in sys.path: sys.path.insert(0, site_dir)\n'
                        '    gl.setup_env(types.SimpleNamespace(pkg=gl_pkg, site=_use_site, wheels=None, any_rdkit=True), print)\n'
                        '    gl.COV = ("[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+")\n'
                        '    m_gl = gl.load_model(gl_pkg, dev, print)\n'
                        '    m_gl.load_state_dict(torch.load(gl_pt, map_location="cpu", weights_only=True), strict=False)\n'
                        '    m_gl.eval()\n'
                        '    plans, jobs, cmap = {}, set(), {}\n'
                        '    for mol in in_mols:\n'
                        '        mid, cs = mol["mid"], mol["cands"]\n'
                        '        c_ok = []\n'
                        '        for s in cs:\n'
                        '            if s not in cmap: cmap[s] = s if gl.smiles_ok(s)[0] else None\n'
                        '            if cmap[s]: c_ok.append(s)\n'
                        '        pl = gl.molecule_plan(mol)\n'
                        '        if pl and c_ok:\n'
                        '            plans[mid] = (pl, cs, c_ok)\n'
                        '            jobs |= gl.molecule_jobs(pl, c_ok)\n'
                        '    pr = gl.Predictor(m_gl, dev, 32, print)\n'
                        '    pr.predict(sorted(jobs), time.time() + 900)\n'
                        '    out_gl = {mid: {s: gl.score_molecule(pl, c_ok, pr.cache).get(s) for s in cs} for mid, (pl, cs, c_ok) in plans.items()}\n'
                        '    json.dump(out_gl, open("/kaggle/working/h23c_gl_ft_out.json", "w"))\n'
                        '    print(f"[H23c-P2] GLACIER-ft soup5 scored={len(out_gl)} mols", flush=True)\n'
                        '    del m_gl, pr\n'
                        '    torch.cuda.empty_cache()\n'
                        'except Exception as e:\n'
                        '    print("[H23c-P2] GLACIER-ft warn:", e, flush=True)\n'
                        'try:\n'
                        '    sys.path.insert(0, ice_pkg)\n'
                        '    import ice_runner as ice\n'
                        '    _use_site2 = site_dir if _pl.Path(site_dir, ".ice_site_ok").exists() else "none"\n'
                        '    if _use_site2 == "none" and site_dir not in sys.path: sys.path.insert(0, site_dir)\n'
                        '    ice.setup_env(types.SimpleNamespace(pkg=ice_pkg, site=_use_site2, wheels=None, any_rdkit=True), print)\n'
                        '    ice.COV = ("[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+")\n'
                        '    m_ic = ice.load_model(ice_pkg, dev, print)\n'
                        '    m_ic.inten_model_obj.load_state_dict(torch.load(ice_pt, map_location="cpu", weights_only=True), strict=True)\n'
                        '    m_ic.eval()\n'
                        '    plans, jobs, okm = {}, set(), {}\n'
                        '    for mol in in_mols:\n'
                        '        mid, cs = mol["mid"], mol["cands"]\n'
                        '        c_ok = []\n'
                        '        for s in cs:\n'
                        '            if s not in okm: okm[s] = ice.smiles_ok(s)[0]\n'
                        '            if okm[s]: c_ok.append(s)\n'
                        '        pl = ice.molecule_plan(mol)\n'
                        '        if pl and c_ok:\n'
                        '            plans[mid] = (pl, cs, c_ok)\n'
                        '            jobs |= ice.molecule_jobs(pl, c_ok)\n'
                        '    pr = ice.Predictor(m_ic, dev, 32, print)\n'
                        '    pr.predict(sorted(jobs), time.time() + 900)\n'
                        '    out_ic = {mid: {s: ice.score_molecule(pl, c_ok, pr.cache).get(s) for s in cs} for mid, (pl, cs, c_ok) in plans.items()}\n'
                        '    json.dump(out_ic, open("/kaggle/working/h23c_ice_ft_out.json", "w"))\n'
                        '    print(f"[H23c-P2] ICEBERG-ft soup5 scored={len(out_ic)} mols", flush=True)\n'
                        'except Exception as e:\n'
                        '    print("[H23c-P2] ICEBERG-ft warn:", e, flush=True)\n'
                    )
                    subprocess.run([sys.executable, str(_sub_py), _gl_pkg, _ice_pkg, _gl_ft_pt, _ice_ft_pt, _site_p2], timeout=1800)
                    if Path("/kaggle/working/h23c_gl_ft_out.json").exists():
                        gl_ft_scores = json.load(open("/kaggle/working/h23c_gl_ft_out.json"))
                    if Path("/kaggle/working/h23c_ice_ft_out.json").exists():
                        ice_ft_scores = json.load(open("/kaggle/working/h23c_ice_ft_out.json"))
            except Exception as _p2e:
                print("[H23c] Pillar2 warn:", _p2e, flush=True)

        # ---- Step 3: 5-Fold Contrastive FIORA Soup + Adduct Proxy (NH4/H2O/Formate/Acetate) ----
        f5_all_scores, f5_neg_scores = {}, {}
        n_proxy_mols = 0
        if unlocked and _h23c_time_left_s() > 400:
            try:
                _fio = sorted(glob.glob("/kaggle/input/**/casmi26-fiora-os-v1", recursive=True))[0]
                _site = "/kaggle/working/fiora_site"
                os.makedirs(_site, exist_ok=True)
                _whls = [w for w in sorted(glob.glob(os.path.join(_fio, "**", "*.whl"), recursive=True)) if "none-any.whl" in w]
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
                for _stub in ("fastobo", "fiora.visualization", "fiora.visualization.spectrum_visualizer"):
                    if _stub not in sys.modules:
                        sys.modules[_stub] = types.ModuleType(_stub)
                _shim = sorted(glob.glob("/kaggle/input/**/casmi26-glacier/shim", recursive=True))
                if _shim and _shim[0] not in sys.path:
                    sys.path.insert(0, _shim[0])
                _orig_run = fs.subprocess.run
                fs.subprocess.run = lambda *a, **k: type("R", (), {"returncode": 0, "stderr": ""})()
                try:
                    fs.setup(device="cuda" if dev.type == "cuda" else "cpu")
                finally:
                    fs.subprocess.run = _orig_run
                from fiora.GNN.FioraModel import FioraModel
                fiora_base_pt = glob.glob(os.path.join(_fio, "**", "fiora_OS_v1.0.0_state.pt"), recursive=True)[0].replace("_state.pt", ".pt")
                _h20_hps = sorted(glob.glob("/kaggle/input/**/fiora_h20_f*_contrastive_fp16.pt", recursive=True))
                _sds = [torch.load(hp, map_location="cpu", weights_only=False) for hp in _h20_hps]
                _soup_sd = {k: (sum(sd[k].float() for sd in _sds) / len(_sds)).to(_sds[0][k].dtype) if _sds[0][k].is_floating_point() else _sds[0][k] for k in _sds[0].keys()}
                F_SOUP = FioraModel.load_from_state_dict(fiora_base_pt).eval().to(dev)
                F_SOUP.load_state_dict(_soup_sd, strict=False)
                del _sds, _soup_sd

                ordered_mids = sorted(unlocked.keys(), key=lambda m: (0 if m in neg_mids else 1, m))
                fi_deadline = min(time.time() + 1800.0, _nb_t0 + H23C_END_HOURS * 3600.0 - 300.0)
                for mid in ordered_mids:
                    if time.time() >= fi_deadline:
                        break
                    rows_g = spec_by_mid.get(mid, [])
                    direct_specs, proxy_specs = [], []
                    for r in rows_g:
                        ad_s = str(r.adduct).strip()
                        ev = fs.energy_ev(r.collision_energy_ev)
                        if ev is None:
                            continue
                        mz, it = fs._clean(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
                        if not len(mz):
                            continue
                        if ad_s in fs.MODES:
                            direct_specs.append((ad_s, ev, mz, it, _is_neg(r)))
                        elif ad_s in FIORA_POS_PROXY:
                            proxy_specs.append((FIORA_POS_PROXY[ad_s], ev, mz, it, False))
                        elif ad_s in FIORA_NEG_PROXY:
                            proxy_specs.append((FIORA_NEG_PROXY[ad_s], ev, mz, it, True))
                    # Use direct specs if present; fall back to adduct-proxy ONLY for blind adducts!
                    specs = direct_specs if direct_specs else proxy_specs
                    if not direct_specs and proxy_specs:
                        n_proxy_mols += 1
                    conds = sorted({(a, e) for a, e, _, _, _ in specs})
                    if not conds:
                        continue
                    f5_all_scores[mid] = {}
                    f5_neg_scores[mid] = {}
                    for smi in all_cands_by_mid[mid]:
                        if time.time() >= fi_deadline:
                            break
                        m_obj = fs.make_metabolite(smi, *conds[0])
                        if m_obj is None:
                            continue
                        try:
                            sims_all, sims_neg = [], []
                            for adduct, ev in conds:
                                m_obj.add_metadata(fs._meta(adduct, ev), fs._S["setup_enc"], fs._S["rt_enc"])
                                with torch.no_grad():
                                    so = fs._S["sim"].simulate_and_score(m_obj, F_SOUP, "compiled_probsALL", query_peaks=None)["sim_peaks"]
                                pm, pi = np.asarray(so["mz"], float), np.asarray(so["intensity"], float)
                                o = np.argsort(pm); pm, pi = pm[o], pi[o]
                                for a_s, e_s, mz_s, it_s, is_n in specs:
                                    if a_s == adduct and e_s == ev:
                                        sv = float(fs.entropy_sim(mz_s, it_s, pm, pi))
                                        sims_all.append(sv)
                                        if is_n:
                                            sims_neg.append(sv)
                            if sims_all:
                                f5_all_scores[mid][smi] = float(np.mean(sims_all))
                            if sims_neg:
                                f5_neg_scores[mid][smi] = float(np.mean(sims_neg))
                        except Exception:
                            continue
                del F_SOUP
                torch.cuda.empty_cache()
                print(f"[H23c] FIORA soup5 scored all={len(f5_all_scores)} (proxy_mols={n_proxy_mols}) in {time.time()-t_h23c:.1f}s", flush=True)
            except Exception as _fe:
                print("[H23c] FIORA warn:", _fe, flush=True)

        # ---- Step 4: Neg-GLACIER 4-Model Ensemble ----
        ng_scores = {}
        if neg_mids and _h23c_time_left_s() > 180:
            try:
                from concurrent.futures import ProcessPoolExecutor
                rt_hits = sorted(glob.glob("/kaggle/input/**/phase_h13_overlay.py", recursive=True)) or \
                          sorted(glob.glob("/kaggle/input/**/neg_glacier.py", recursive=True))
                rt_dir = Path(rt_hits[0]).parent
                for cand in (rt_dir, rt_dir / "casmi", rt_dir / "casmi" / "casmi"):
                    _cs = str(cand)
                    if _cs in sys.path:
                        sys.path.remove(_cs)
                    sys.path.insert(0, _cs)
                for _k in [k for k in sys.modules if k == "casmi" or k.startswith("casmi.")]:
                    del sys.modules[_k]
                from casmi.neg_glacier import NegGLACIERNet, featurize_neg_glacier, spectral_entropy_sim, channel_mzs_from_frag_mass
                from casmi.mol2spec import map_adduct_id, map_inst_id

                ck_paths = []
                for tag in ["neg_glacier_v1_ema", "neg_glacier_v2_ext_ema", "neg_glacier_v3_entropy_ema", "neg_glacier_v4_physfix_ema"]:
                    hits = sorted(glob.glob(f"/kaggle/input/**/{tag}.pt", recursive=True))
                    if hits:
                        ck_paths.append((Path(hits[0]), 0.2 if "v1" in tag else 0.25 if "v2" in tag else 0.35 if "v3" in tag else 0.2))
                NETS = []
                for path, w in ck_paths:
                    ck = torch.load(str(path), map_location="cpu", weights_only=False)
                    sd = {k.replace("_orig_mod.", ""): v for k, v in ck.get("state_dict", ck).items()}
                    d_model = int(sd["sub_head.weight"].shape[1])
                    d_cond = int(sd["nl_head.weight"].shape[1]) - d_model
                    na = sum(1 for k in sd if k.startswith("atom_layers.") and k.endswith(".norm1.weight"))
                    nfl = sum(1 for k in sd if k.startswith("frag_layers.") and k.endswith(".norm1.weight"))
                    net = NegGLACIERNet(d_model=d_model, d_cond=d_cond, n_atom_layers=na, n_frag_layers=nfl, n_heads=8, dropout=0.10).to(dev)
                    net.load_state_dict(sd, strict=True)
                    net.eval()
                    NETS.append((net, w))

                def _feat_ng_h23c(smi):
                    try:
                        return smi, featurize_neg_glacier(smi)
                    except Exception:
                        return smi, None

                rows_ng = [(mid, s) for mid in neg_mids for s in all_cands_by_mid[mid]]
                df_ng = pd.DataFrame(rows_ng, columns=["molecule_id", "smiles"])
                uniq_ng = df_ng["smiles"].unique().tolist() if len(df_ng) else []
                smi_to_f = {}
                if uniq_ng:
                    try:
                        with ProcessPoolExecutor(max_workers=4) as ex:
                            for s, f in ex.map(_feat_ng_h23c, uniq_ng, chunksize=32):
                                if f is not None:
                                    smi_to_f[s] = f
                    except Exception:
                        for s in uniq_ng:
                            _, f = _feat_ng_h23c(s)
                            if f is not None:
                                smi_to_f[s] = f
                smi_list = list(smi_to_f.keys())
                smi_to_idx = {s: i for i, s in enumerate(smi_list)}
                n_m = len(smi_list)
                H_F = {}
                if n_m > 0:
                    with torch.inference_mode():
                        for ni, (net, _) in enumerate(NETS):
                            d_model = int(net.sub_head.weight.shape[1])
                            hf_all = torch.empty((n_m, 96, d_model), dtype=torch.float32, device=dev)
                            fv_all = torch.empty((n_m, 96), dtype=torch.bool, device=dev)
                            for st in range(0, n_m, 128):
                                ch = [smi_to_f[s] for s in smi_list[st:st+128]]
                                az = torch.from_numpy(np.stack([x["atom_z"] for x in ch])).to(dev)
                                af = torch.from_numpy(np.stack([x["atom_feat"] for x in ch])).to(dev)
                                bm = torch.from_numpy(np.stack([x["bond_mat"] for x in ch])).to(dev)
                                na_t = torch.tensor([int(x["n_atoms"]) for x in ch], dtype=torch.long, device=dev)
                                fb = torch.from_numpy(np.stack([x["frag_bits"] for x in ch])).to(dev)
                                fp = torch.from_numpy(np.stack([x["frag_phys"] for x in ch])).to(dev)
                                nf_t = torch.tensor([int(x["n_frags"]) for x in ch], dtype=torch.long, device=dev)
                                hf, fv = net.encode_graph_and_frags(az, af, bm, na_t, fb, fp, nf_t)
                                hf_all[st:st+len(ch)] = hf.float()
                                fv_all[st:st+len(ch)] = fv
                            H_F[ni] = (hf_all, fv_all)
                        for mid, grp in df_ng.groupby("molecule_id", sort=False):
                            mid_s = str(mid)
                            ns = [r for r in spec_by_mid.get(mid_s, []) if _is_neg(r)]
                            smis = grp["smiles"].tolist()
                            vpos = [p for p, s in enumerate(smis) if s in smi_to_idx]
                            if not ns or not vpos:
                                continue
                            mi_t = torch.tensor([smi_to_idx[smis[p]] for p in vpos], dtype=torch.long, device=dev)
                            B = len(vpos)
                            sim_sum = np.zeros(B, dtype=np.float64); sim_cnt = np.zeros(B, dtype=np.int32)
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
                                add_id = map_adduct_id(str(r.adduct)); inst_id = map_inst_id(str(getattr(r, "instrument_type", "timsTOF")))
                                preds = []; wsum = 0.0
                                for ni, (net, w) in enumerate(NETS):
                                    hf_all, fv_all = H_F[ni]
                                    pr = net.forward_from_frags(
                                        hf_all[mi_t], fv_all[mi_t],
                                        torch.full((B,), add_id, dtype=torch.long, device=dev),
                                        torch.full((B,), inst_id, dtype=torch.long, device=dev),
                                        torch.full((B,), ce_f, dtype=torch.float32, device=dev),
                                        torch.full((B,), pmz, dtype=torch.float32, device=dev),
                                    ).float().cpu().numpy()
                                    preds.append(w * pr); wsum += w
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
                            ng_scores[mid_s] = {smis[p]: float(sim_sum[j] / sim_cnt[j]) for j, p in enumerate(vpos) if sim_cnt[j] > 0}
                del NETS, H_F
                torch.cuda.empty_cache()
                print(f"[H23c] NegGL scored={len(ng_scores)} mols in {time.time()-t_h23c:.1f}s", flush=True)
            except Exception as _nge:
                print("[H23c] NegGL warn:", _nge, flush=True)

        # ---- Step 5: Hybrid Z-RRF Pillar-2 R2-25 + Surgical Neg/Dual R1 Swap + H21b Rank-2 Rescue ----
        def _z_rrf(vals, floor_std=0.05):
            arr = np.asarray([np.nan if x is None else float(x) for x in vals], dtype=np.float64)
            valid = np.isfinite(arr)
            if valid.sum() < 2:
                return None
            mu = float(arr[valid].mean())
            sd = max(float(arr[valid].std()), floor_std)
            z = np.zeros(len(arr), dtype=np.float64)
            z[valid] = (arr[valid] - mu) / sd
            # Scale-invariant RRF_k4 component over valid entries
            v_idx = np.where(valid)[0]
            order = v_idx[np.argsort(-arr[v_idx])]
            rrf = np.zeros(len(arr), dtype=np.float64)
            for rk, idx in enumerate(order):
                rrf[idx] = 1.0 / (4.0 + rk)
            rrf_v = rrf[valid]
            r_sd = max(float(rrf_v.std()), 1e-6)
            rrf_z = np.zeros(len(arr), dtype=np.float64)
            rrf_z[valid] = (rrf[valid] - float(rrf_v.mean())) / r_sd
            return (1.0 - H23C_RRF_ALPHA) * z + H23C_RRF_ALPHA * rrf_z

        swap_candidates = []
        for mid in neg_mids:
            top = unlocked[mid]
            leader = top[0]
            l_fm = _formu(leader)
            l_tik = _taut_ik14(leader)
            if not l_fm:
                continue
            ng_d = ng_scores.get(mid, {})
            fi_d = f5_neg_scores.get(mid, {})
            gl_d = gl_ft_scores.get(mid, {})
            is_dual = mid in dual_mids

            best_m, best_c = -1e9, None
            if is_dual:
                gl_0 = gl_d.get(leader)
                if gl_0 is None or gl_0 >= H23C_DUAL_GL_LEADER_MAX:
                    continue
                ng_0, fi_0 = ng_d.get(leader), fi_d.get(leader)
                if ng_0 is None and fi_0 is None:
                    continue
                for c in top[1:]:
                    if _formu(c) != l_fm or _taut_ik14(c) == l_tik:
                        continue
                    gl_c = gl_d.get(c)
                    if gl_c is None or gl_c < gl_0:
                        continue
                    ng_c, fi_c = ng_d.get(c), fi_d.get(c)
                    if ng_c is not None and ng_0 is not None and fi_c is not None and fi_0 is not None:
                        d_neg = 0.5 * (ng_c - ng_0) + 0.5 * (fi_c - fi_0)
                    elif ng_c is not None and ng_0 is not None:
                        d_neg = ng_c - ng_0
                    else:
                        continue
                    if d_neg >= H23C_DUAL_NEG_MARGIN and d_neg > best_m:
                        best_m, best_c = float(d_neg), c
            else:
                ng_0, fi_0 = ng_d.get(leader), fi_d.get(leader)
                if ng_0 is None or fi_0 is None:
                    continue
                for c in top[1:]:
                    if _formu(c) != l_fm or _taut_ik14(c) == l_tik:
                        continue
                    ng_c, fi_c = ng_d.get(c), fi_d.get(c)
                    if ng_c is None or fi_c is None:
                        continue
                    if (ng_c - ng_0) >= H23C_PURENEG_NG_MARGIN and (fi_c - fi_0) >= H23C_PURENEG_FI_MARGIN:
                        m_val = 0.5 * (ng_c - ng_0) + 0.5 * (fi_c - fi_0)
                        if m_val > best_m:
                            best_m, best_c = float(m_val), c
            if best_c is not None:
                swap_candidates.append((best_m, mid, best_c))

        swap_candidates.sort(key=lambda x: -x[0])
        chosen_swaps = {mid: c for _, mid, c in swap_candidates[:H23C_CAP_NEG_SWAP]}

        n_r1_swapped = 0
        n_r2_changed = 0
        n_inj = 0
        new_rows = []
        for row in sub.itertuples(index=False):
            mid = str(row.molecule_id)
            lst = [v for v in str(row.smiles).split(";") if v]
            top = lst[:25]; tail = lst[25:]
            if mid not in unlocked or len(top) < 3:
                new_rows.append((mid, ";".join(lst)))
                continue

            res = list(top)
            if mid in chosen_swaps:
                cand_s = chosen_swaps[mid]
                if cand_s in res[1:]:
                    idx_c = res.index(cand_s)
                    res = [cand_s, res[0]] + [x for j, x in enumerate(res) if j not in (0, idx_c)]
                    n_r1_swapped += 1
            else:
                # Hybrid Z-RRF Pillar-2 R2-25 KEEP1 (same-formula slots 1..24 only)
                l_fm = _formu(top[0])
                sf_slots = [i for i in range(1, len(top)) if l_fm and _formu(top[i]) == l_fm]
                if len(sf_slots) >= 2:
                    zs = []
                    for d_src in (gl_ft_scores, ice_ft_scores, f5_all_scores, ng_scores):
                        d_m = d_src.get(mid)
                        if d_m:
                            za = _z_rrf([d_m.get(s) for s in top], floor_std=0.05)
                            if za is not None:
                                zs.append(za)
                    if zs:
                        mean_z = np.mean(np.stack(zs, axis=0), axis=0)
                        sc = np.array([-math.log(1.0 + i) + H23C_R2_W * float(mean_z[i]) for i in range(len(top))], dtype=np.float64)
                        sf_sorted = sorted(sf_slots, key=lambda i: (-sc[i], i))
                        for slot_pos, src_i in zip(sf_slots, sf_sorted):
                            res[slot_pos] = top[src_i]
                        if res[1:] != top[1:]:
                            n_r2_changed += 1

                # H21b FPNet@100 Rank-2 Rescue (only on non-swapped mols, strictly Rank-2, never touches Rank-1)
                if mid in new_cands_by_mid:
                    gl_ref = max([x for x in (gl_ft_scores.get(mid, {}).get(s) for s in res[1:3]) if x is not None], default=None)
                    ic_ref = max([x for x in (ice_ft_scores.get(mid, {}).get(s) for s in res[1:3]) if x is not None], default=None)
                    f5_ref = max([x for x in (f5_all_scores.get(mid, {}).get(s) for s in res[1:3]) if x is not None], default=None)
                    ng_ref = max([x for x in (ng_scores.get(mid, {}).get(s) for s in res[1:3]) if x is not None], default=None)

                    top1_fams = {}
                    for fam, d_src in (("gl_ft", gl_ft_scores), ("ice_ft", ice_ft_scores), ("f5_con", f5_all_scores), ("ng", ng_scores)):
                        vs = [(d_src.get(mid, {}).get(s), s) for s in new_cands_by_mid[mid] if d_src.get(mid, {}).get(s) is not None]
                        if vs:
                            top1_fams[fam] = max(vs, key=lambda x: x[0])[1]

                    best_s, best_sc = None, -1e9
                    for s in new_cands_by_mid[mid]:
                        if s in res:
                            continue
                        v = 0; diffs = []; top1_cnt = 0
                        for fam, d_src, r_val in (("gl_ft", gl_ft_scores, gl_ref), ("ice_ft", ice_ft_scores, ic_ref),
                                                  ("f5_con", f5_all_scores, f5_ref), ("ng", ng_scores, ng_ref)):
                            val = d_src.get(mid, {}).get(s)
                            if val is not None and r_val is not None:
                                diffs.append(val - r_val)
                                if (val - r_val) >= 0.05:
                                    v += 1
                                if top1_fams.get(fam) == s:
                                    top1_cnt += 1
                        if v >= 2 and diffs and np.mean(diffs) >= 0.05 and top1_cnt >= 2:
                            sc_v = float(np.mean(diffs))
                            if sc_v > best_sc:
                                best_sc = sc_v; best_s = s
                    if best_s is not None and best_s not in res:
                        res = [res[0], best_s] + res[1:24]
                        n_inj += 1
                assert res[0] == top[0], f"KEEP1 violated on {mid}"

            assert len(res) <= 25
            new_rows.append((mid, ";".join(res + tail)))

        if _is_dryrun:
            assert sub_p.read_bytes() == orig_bytes
            print(
                f"[H23c-DRYRUN] PASS | would_r1_swap={n_r1_swapped}/{len(swap_candidates)} "
                f"| would_r2_change={n_r2_changed} | would_inj_r2={n_inj} | proxy_mols={n_proxy_mols} "
                f"| submission.csv untouched | elapsed={time.time()-t_h23c:.1f}s",
                flush=True,
            )
        else:
            out_df = pd.DataFrame(new_rows, columns=["molecule_id", "smiles"])
            assert len(out_df) == len(sub), "Row count mismatch"
            tmp_p = Path("/kaggle/working/submission_h23c.tmp.csv")
            out_df.to_csv(tmp_p, index=False)
            tmp_p.replace(sub_p)
            print(
                f"[H23c] DONE | r1_swapped={n_r1_swapped}/{len(swap_candidates)} "
                f"| r2_25_changed={n_r2_changed} | r2_rescued={n_inj} | proxy_mols={n_proxy_mols} "
                f"| elapsed={time.time()-t_h23c:.1f}s",
                flush=True,
            )
    except Exception as _exc:
        print("[H23c] FAIL-CLOSED (0.532 submission.csv preserved):", _exc, flush=True)
        traceback.print_exc()
'''


H23D_CELL = H23C_CELL.replace(
    "# ===== PHASE H23c (on 0.532): Generalized Multi-Physics 0.532 =====",
    "# ===== PHASE H23d (on 0.532): Prize Shot — Full Surgical Pos (3-Fam Unanimous) + Neg/Dual R1 Swap + H23c =====",
).replace(
    "H23C_CAP_NEG_SWAP = 12",
    "H23C_CAP_NEG_SWAP = 12\nH23D_CAP_POS_SWAP = 15\nH23D_POS_FI_LMAX = 0.30\nH23D_POS_GL_LMAX = 0.55\nH23D_POS_D_FI = 0.10\nH23D_POS_D_GL = 0.05\nH23D_POS_D_IC = 0.05",
).replace(
    "        swap_candidates.sort(key=lambda x: -x[0])\n        chosen_swaps = {mid: c for _, mid, c in swap_candidates[:H23C_CAP_NEG_SWAP]}",
    """        swap_candidates.sort(key=lambda x: -x[0])
        chosen_swaps = {mid: c for _, mid, c in swap_candidates[:H23C_CAP_NEG_SWAP]}

        # Surgical Positive 3-Family Unanimous Rank-1 Swap (verified W:L=5:3 +0.00583 even before lib80 lock)
        pos_swap_cands = []
        for mid in pos_mids:
            if mid in chosen_swaps:
                continue
            top = unlocked[mid]
            leader = top[0]
            l_fm = _formu(leader)
            l_tik = _taut_ik14(leader)
            if not l_fm:
                continue
            fi_d = f5_all_scores.get(mid, {})
            gl_d = gl_ft_scores.get(mid, {})
            ic_d = ice_ft_scores.get(mid, {})
            f0, g0, i0 = fi_d.get(leader), gl_d.get(leader), ic_d.get(leader)
            if f0 is None or g0 is None or i0 is None:
                continue
            if f0 >= H23D_POS_FI_LMAX or g0 >= H23D_POS_GL_LMAX:
                continue
            best_m, best_c = -1e9, None
            for c in top[1:]:
                if _formu(c) != l_fm or _taut_ik14(c) == l_tik:
                    continue
                fc, gc, icv = fi_d.get(c), gl_d.get(c), ic_d.get(c)
                if fc is None or gc is None or icv is None:
                    continue
                if (fc - f0) >= H23D_POS_D_FI and (gc - g0) >= H23D_POS_D_GL and (icv - i0) >= H23D_POS_D_IC:
                    mv = float((fc - f0) + (gc - g0) + (icv - i0))
                    if mv > best_m:
                        best_m, best_c = mv, c
            if best_c is not None:
                pos_swap_cands.append((best_m, mid, best_c))
        pos_swap_cands.sort(key=lambda x: -x[0])
        for _, mid, c in pos_swap_cands[:H23D_CAP_POS_SWAP]:
            chosen_swaps[mid] = c
        print(f"[H23d] eligible swaps: neg={len(swap_candidates)} pos_unanimous={len(pos_swap_cands)} chosen={len(chosen_swaps)}", flush=True)""",
).replace("[H23c", "[H23d").replace("submission_h23c.tmp.csv", "submission_h23d.tmp.csv")


H23E_CELL = H23D_CELL.replace(
    "# ===== PHASE H23d (on 0.532): Prize Shot — Full Surgical Pos (3-Fam Unanimous) + Neg/Dual R1 Swap + H23c =====",
    "# ===== PHASE H23e (on 0.532): Clean Pos-Only 3-Family Unanimous R1 Swap (NO Neg swap, NO FIORA proxy) + H23b =====",
).replace(
    "H23C_CAP_NEG_SWAP = 12",
    "H23C_CAP_NEG_SWAP = 0",
).replace(
    "H23C_R2_W = 0.25",
    "H23C_R2_W = 0.20",
).replace(
    "specs = direct_specs if direct_specs else proxy_specs",
    "specs = direct_specs",
).replace("[H23d", "[H23e").replace("submission_h23d.tmp.csv", "submission_h23e.tmp.csv")

H23F_CELL = H23E_CELL.replace(
    "# ===== PHASE H23e (on 0.532): Clean Pos-Only 3-Family Unanimous R1 Swap (NO Neg swap, NO FIORA proxy) + H23b =====",
    "# ===== PHASE H23f (on 0.532): Wider Pos 3-Fam Unanimous R1 Swap (cap=20) + Physics-Heavy R2-25 (w=0.35) + H21b =====",
).replace(
    "H23D_CAP_POS_SWAP = 15\nH23D_POS_FI_LMAX = 0.30\nH23D_POS_GL_LMAX = 0.55\nH23D_POS_D_FI = 0.10\nH23D_POS_D_GL = 0.05\nH23D_POS_D_IC = 0.05",
    "H23D_CAP_POS_SWAP = 20\nH23D_POS_FI_LMAX = 0.35\nH23D_POS_GL_LMAX = 0.60\nH23D_POS_D_FI = 0.12\nH23D_POS_D_GL = 0.08\nH23D_POS_D_IC = 0.08",
).replace(
    "H23C_R2_W = 0.20",
    "H23C_R2_W = 0.35",
).replace("[H23e", "[H23f").replace("submission_h23e.tmp.csv", "submission_h23f.tmp.csv")


def make_code_cell(src: str) -> dict:
    raw = src.encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    blob = base64.b85encode(lzma.compress(raw, preset=9)).decode("ascii")
    wrapper = (
        "# Losslessly compressed H23 cell (lzma+b85+sha256) to fit Kaggle's 1 MB notebook limit.\n"
        "import base64 as _h23_b64, hashlib as _h23_hl, lzma as _h23_lz\n"
        f"_h23_src = _h23_lz.decompress(_h23_b64.b85decode({blob!r}))\n"
        f"assert _h23_hl.sha256(_h23_src).hexdigest() == {digest!r}\n"
        "exec(compile(_h23_src.decode('utf-8'), '<h23_cell>', 'exec'), globals())\n"
    )
    lines = wrapper.splitlines(keepends=True)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def build_variant(out_dir: Path, slug: str, title: str, cell_src: str, extra_datasets: list[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = json.loads(BASE_NB.read_text())
    assert len(nb["cells"]) == 43, f"Expected 43 cells in 0.532 base, got {len(nb['cells'])}"
    # Insert right before proof cell (index 42)
    nb["cells"].insert(42, make_code_cell(cell_src))
    for c in nb["cells"]:
        if "outputs" in c:
            c["outputs"] = []
        if "execution_count" in c:
            c["execution_count"] = None
    # Compact JSON keeps notebook well under Kaggle's 1,048,576-byte source limit
    # while preserving every cell's source byte-for-byte.
    (out_dir / "notebook.ipynb").write_text(json.dumps(nb, separators=(",", ":")))

    meta = copy.deepcopy(json.loads(BASE_META.read_text()))
    meta.pop("id_no", None)
    meta["id"] = slug
    meta["title"] = title
    meta["code_file"] = "notebook.ipynb"
    meta["is_private"] = True
    ds = list(meta["dataset_sources"])
    for d in extra_datasets:
        if d not in ds:
            ds.append(d)
    meta["dataset_sources"] = ds
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Built {out_dir}: {len(nb['cells'])} cells, {len(ds)} datasets")


def main() -> None:
    build_variant(
        Path("kaggle/phase-h23a-0532-surgical-neg"),
        "nguynhucng/casmi26-h23a-0532-surgical-neg",
        "Casmi26 H23a 0532 Surgical Neg",
        H23A_CELL,
        EXTRA_DATASETS_COMMON,
    )
    build_variant(
        Path("kaggle/phase-h23b-0532-keep1-h21b"),
        "nguynhucng/casmi26-h23b-0532-keep1-h21b",
        "Casmi26 H23b 0532 Keep1 H21b",
        H23B_CELL,
        EXTRA_DATASETS_H23B,
    )
    build_variant(
        Path("kaggle/phase-h23c-0532-generalized"),
        "nguynhucng/casmi26-h23c-0532-generalized",
        "Casmi26 H23c 0532 Generalized",
        H23C_CELL,
        EXTRA_DATASETS_H23B,
    )
    build_variant(
        Path("kaggle/phase-h23d-0532-posneg-unanimous"),
        "nguynhucng/casmi26-h23d-0532-posneg-unanimous",
        "Casmi26 H23d 0532 PosNeg Unanimous",
        H23D_CELL,
        EXTRA_DATASETS_H23B,
    )
    build_variant(
        Path("kaggle/phase-h23e-0532-pos-only-unanimous"),
        "nguynhucng/casmi26-h23e-0532-pos-only-unanimous",
        "Casmi26 H23e 0532 PosOnly Unanimous",
        H23E_CELL,
        EXTRA_DATASETS_H23B,
    )
    build_variant(
        Path("kaggle/phase-h23f-0532-physics-heavy"),
        "nguynhucng/casmi26-h23f-0532-physics-heavy",
        "Casmi26 H23f 0532 Physics Heavy",
        H23F_CELL,
        EXTRA_DATASETS_H23B,
    )


if __name__ == "__main__":
    main()
