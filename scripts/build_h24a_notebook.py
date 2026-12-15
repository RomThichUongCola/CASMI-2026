"""Build H24a: 0.532 + 7-Model Cross-Paradigm Consensus Rank-1 Swap + Pos-GLACIER (timsTOF-native v2/v3)
+ 5-Family Hybrid Z-RRF R2-25 KEEP1 + All-10-Adduct FPNet@100 Rank-2 & Conditional Rank-1 Rescue.

Preserves all 42 base cells and proof cell of verified cosmorin 0.532 byte-for-byte.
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

EXTRA_DATASETS_H24A = [
    "ahmedberatozer/casmi26-fiora-os-v1",
    "nguynhucng/casmi26-fiora-h20-5fold",
    "nguynhucng/casmi26-h2-posiso-runtime",
    "nguynhucng/casmi26-neg-glacier-v1-ckpt",
    "nguynhucng/casmi26-neg-glacier-v2-ext-ckpt",
    "nguynhucng/casmi26-neg-glacier-v3-entropy-ckpt",
    "nguynhucng/casmi26-neg-glacier-v4-physfix-ckpt",
    "nguynhucng/casmi26-pos-glacier-v2-contrastive-ckpt",
    "nguynhucng/casmi26-pos-glacier-v3-ext-ckpt",
    "ahmedberatozer/casmi26-pubchem-tier",
]

H24A_CELL = r'''# ===== PHASE H24a (on 0.532): 7-Model Cross-Paradigm Consensus + Pos-GLACIER (timsTOF-native) + All-10-Adduct Rescue =====
# Upgrades over H23e:
#   1. Adds Pos-GLACIER 2-model timsTOF-native ensemble (v2-contrastive + v3-ext, 0% MassSpecGym, 0% NIST)
#      as an orthogonal 5th physics family alongside GLACIER-ft, ICEBERG-ft, FIORA-5f, Neg-GLACIER.
#   2. Cross-Paradigm Rank-1 Swap (same-formula only, cap=18, ZERO Neg swap drag):
#      - Tier 1 (proven H23d/e core): FI_leader<0.30 & GL_leader<0.55 & d_fi>=0.10 & d_gl>=0.05 & d_ic>=0.05.
#      - Tier 2 (7-8 Model Cross-Paradigm Consensus): FI_leader<0.45 & GL_leader<0.70 & all 3 Forward-MS2 agree
#        (d_fi>=0.08, d_gl>=0.04, d_ic>=0.04) AND Pos-GLACIER agrees (pg>=pg0) AND >=3/4 cached neural scorers
#        (V10, V9, CrossPhys, V11 from _E160_JN4_CACHE) ALSO strictly rank c > leader!
#   3. 5-Family Hybrid Z-RRF R2-25 KEEP1 (w=0.25) across all 10+ Pos/Neg adducts.
#   4. All-10-Adduct FPNet@100 Rank-2 Rescue + Ultra-Strict Conditional Rank-1 Rescue (cap<=3: FI_leader<0.25 &
#      all 3 Forward-MS2 beat top[0] by d>=0.15) + Tautomer-Canonical InChIKey14 dedup.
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

H24A_ON = True
H24A_LIB_LOCK_TAU = 0.80
H24A_CAP_POS_SWAP = 18
H24A_CAP_R1_RESCUE = 3
H24A_R2_W = 0.25
H24A_RRF_ALPHA = 0.25
H24A_END_HOURS = 8.40

t_h24 = time.time()
_nb_t0 = float(globals().get("NB_T0", t_h24))

def _h24_time_left_s():
    return max(0.0, H24A_END_HOURS * 3600.0 - (time.time() - _nb_t0))

if H24A_ON:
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

        # Read zero-cost cached 4P neural scores (V10, V9, CP, V11) exported by cells 40/41
        _jn4 = globals().get("_E160_JN4_CACHE") or {}
        if not _jn4 and isinstance(globals().get("_C2_E160_STATE"), dict):
            _c2s = globals()["_C2_E160_STATE"]
            _jn4 = {
                "v10": _c2s.get("_v10_out") or {},
                "v9": _c2s.get("_v9_out") or {},
                "cp": _c2s.get("_cp_out") or {},
                "v11": _c2s.get("_v11_out") or {},
            }
        _jn4_list = [_jn4.get("v10") or {}, _jn4.get("v9") or {}, _jn4.get("cp") or {}, _jn4.get("v11") or {}]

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
            if ll < H24A_LIB_LOCK_TAU and not apex_hit:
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
            print(f"[H24a] Commit dry-run: 4-mol CUDA self-test on {list(unlocked.keys())}", flush=True)
        else:
            print(f"[H24a] total={len(sub)} unlocked={len(unlocked)} jn4_cached={[len(d) for d in _jn4_list]}", flush=True)

        test_hits = sorted(glob.glob("/kaggle/input/**/test.parquet", recursive=True), key=lambda p: (len(p), p))
        test_df = pd.read_parquet(test_hits[0])
        spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test_df.groupby("molecule_id", sort=False)}

        def _is_neg(r):
            a = str(r.adduct).strip()
            return a.endswith("-") or "neg" in str(getattr(r, "ionization_mode", "")).lower()

        neg_mids = {m for m in unlocked if any(_is_neg(r) for r in spec_by_mid.get(m, []))}
        pos_mids = {m for m in unlocked if any(not _is_neg(r) for r in spec_by_mid.get(m, []))}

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
                    _tik_memo[s] = Inchi.MolToInchiKey(_taut_enum.Canonicalize(m))[:14] if m else ""
                except Exception:
                    _tik_memo[s] = _ik14(s)
            return _tik_memo[s]

        def _formu(s):
            if s not in _fm_memo:
                m = Chem.MolFromSmiles(s)
                _fm_memo[s] = rdMolDescriptors.CalcMolFormula(m) if m else ""
            return _fm_memo[s]

        # ---- Step 1: All-10-Adduct FPNet@100 PubChem Retrieval ----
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
                "[M-H4O2+H]+": -35.013853, "[M+HCOO]-": 44.998201, "[M+CH2O2-H]-": 44.998201,
                "[M+CH3COO]-": 59.013851, "[M+C2H4O2-H]-": 59.013851,
                "[M-H2O-H]-": -19.018390, "[M+Cl]-": 34.969402,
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
            print(f"[H24a] FPNet@100 new cands for {len(new_cands_by_mid)} mols in {time.time()-t_h24:.1f}s", flush=True)
        except Exception as _fpe:
            print("[H24a] FPNet@100 warn:", _fpe, flush=True)

        all_cands_by_mid = {mid: list(dict.fromkeys(unlocked[mid] + new_cands_by_mid.get(mid, []))) for mid in unlocked}
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ---- Step 2: GLACIER-ft soup5 + ICEBERG-ft soup5 (6 Pos adducts) ----
        gl_ft_scores, ice_ft_scores = {}, {}
        if pos_mids and _h24_time_left_s() > 600:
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
                    Path("/kaggle/working/h24a_p2_in.json").write_text(json.dumps(_p2_in))
                    _sub_py = Path("/kaggle/working/run_h24a_p2.py")
                    _sub_py.write_text(
                        'import glob as _g, json, pathlib as _pl, subprocess as _sp2, sys, time, types, torch\n'
                        'in_mols = json.load(open("/kaggle/working/h24a_p2_in.json"))\n'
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
                        '    json.dump(out_gl, open("/kaggle/working/h24a_gl_ft_out.json", "w"))\n'
                        '    print(f"[H24a-P2] GLACIER-ft soup5 scored={len(out_gl)} mols", flush=True)\n'
                        '    del m_gl, pr\n'
                        '    torch.cuda.empty_cache()\n'
                        'except Exception as e:\n'
                        '    print("[H24a-P2] GLACIER-ft warn:", e, flush=True)\n'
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
                        '    json.dump(out_ic, open("/kaggle/working/h24a_ice_ft_out.json", "w"))\n'
                        '    print(f"[H24a-P2] ICEBERG-ft soup5 scored={len(out_ic)} mols", flush=True)\n'
                        'except Exception as e:\n'
                        '    print("[H24a-P2] ICEBERG-ft warn:", e, flush=True)\n'
                    )
                    subprocess.run([sys.executable, str(_sub_py), _gl_pkg, _ice_pkg, _gl_ft_pt, _ice_ft_pt, _site_p2], timeout=1800)
                    if Path("/kaggle/working/h24a_gl_ft_out.json").exists():
                        gl_ft_scores = json.load(open("/kaggle/working/h24a_gl_ft_out.json"))
                    if Path("/kaggle/working/h24a_ice_ft_out.json").exists():
                        ice_ft_scores = json.load(open("/kaggle/working/h24a_ice_ft_out.json"))
            except Exception as _p2e:
                print("[H24a] Pillar2 warn:", _p2e, flush=True)

        # ---- Step 3: 5-Fold Contrastive FIORA Soup (Direct Pos + Neg) ----
        f5_scores = {}
        if unlocked and _h24_time_left_s() > 400:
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

                fi_deadline = min(time.time() + 1800.0, _nb_t0 + H24A_END_HOURS * 3600.0 - 300.0)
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
                print(f"[H24a] FIORA soup5 scored={len(f5_scores)} mols in {time.time()-t_h24:.1f}s", flush=True)
            except Exception as _fe:
                print("[H24a] FIORA warn:", _fe, flush=True)

        # ---- Step 4: Pos-GLACIER (timsTOF-native v2+v3) + Neg-GLACIER (4-model) sharing 1 featurization pass! ----
        pg_scores, ng_scores = {}, {}
        if unlocked and _h24_time_left_s() > 180:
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
                from casmi.pos_glacier import channel_mzs_pos_from_frag_mass
                from casmi.mol2spec import map_adduct_id, map_inst_id

                def _feat_gnn_h24a(smi):
                    try:
                        return smi, featurize_neg_glacier(smi)
                    except Exception:
                        return smi, None

                # Featurize all unlocked candidates ONCE for both Pos-GLACIER and Neg-GLACIER
                uniq_all = sorted({s for cs in all_cands_by_mid.values() for s in cs})
                smi_to_f = {}
                if uniq_all:
                    try:
                        with ProcessPoolExecutor(max_workers=4) as ex:
                            for s, f in ex.map(_feat_gnn_h24a, uniq_all, chunksize=32):
                                if f is not None:
                                    smi_to_f[s] = f
                    except Exception:
                        for s in uniq_all:
                            _, f = _feat_gnn_h24a(s)
                            if f is not None:
                                smi_to_f[s] = f
                smi_list = list(smi_to_f.keys())
                smi_to_idx = {s: i for i, s in enumerate(smi_list)}
                n_m = len(smi_list)

                def _parse_ce_h24(v):
                    try:
                        if isinstance(v, (list, np.ndarray)):
                            arr = [float(x) for x in v if np.isfinite(float(x))]
                            return float(np.mean(arr)) if arr else 25.0
                        fv = float(v)
                        return fv if np.isfinite(fv) else 25.0
                    except Exception:
                        return 25.0

                # 4a: Pos-GLACIER 2-model timsTOF-native (v2-contrastive + v3-ext) across ALL Pos adducts
                pg_ckpts = []
                for tag, w in (("pos_glacier_v2_contrastive_ema", 0.5), ("pos_glacier_v3_ext_ema", 0.5)):
                    hits = sorted(glob.glob(f"/kaggle/input/**/{tag}.pt", recursive=True))
                    if hits:
                        pg_ckpts.append((Path(hits[0]), w))
                if pg_ckpts and pos_mids and n_m > 0:
                    PG_NETS = []
                    for p_ck, w in pg_ckpts:
                        ck = torch.load(str(p_ck), map_location="cpu", weights_only=False)
                        mk = dict(ck["model_kwargs"]); mk["dropout"] = 0.0
                        net = NegGLACIERNet(**mk).to(dev)
                        sd = {k.replace("_orig_mod.", ""): v for k, v in ck["state_dict"].items()}
                        net.load_state_dict(sd, strict=True)
                        net.eval()
                        PG_NETS.append((net, w))
                    with torch.inference_mode():
                        PG_HF = {}
                        for ni, (net, _) in enumerate(PG_NETS):
                            d_m = int(net.sub_head.weight.shape[1])
                            hf_a = torch.empty((n_m, 96, d_m), dtype=torch.float32, device=dev)
                            fv_a = torch.empty((n_m, 96), dtype=torch.bool, device=dev)
                            for st in range(0, n_m, 128):
                                ch = [smi_to_f[s] for s in smi_list[st:st+128]]
                                az = torch.from_numpy(np.stack([x["atom_z"] for x in ch])).to(dev)
                                af = torch.from_numpy(np.stack([x["atom_feat"] for x in ch])).to(dev)
                                bm = torch.from_numpy(np.stack([x["bond_mat"] for x in ch]).astype(np.int64)).to(dev)
                                na_t = torch.tensor([int(x["n_atoms"]) for x in ch], dtype=torch.long, device=dev)
                                fb = torch.from_numpy(np.stack([x["frag_bits"] for x in ch])).to(dev)
                                fp = torch.from_numpy(np.stack([x["frag_phys"] for x in ch])).to(dev)
                                nf_t = torch.tensor([int(x["n_frags"]) for x in ch], dtype=torch.long, device=dev)
                                hf, fv = net.encode_graph_and_frags(az, af, bm, na_t, fb, fp, nf_t)
                                hf_a[st:st+len(ch)] = hf.float()
                                fv_a[st:st+len(ch)] = fv
                            PG_HF[ni] = (hf_a, fv_a)
                        for mid in pos_mids:
                            ps = [r for r in spec_by_mid.get(mid, []) if not _is_neg(r)]
                            smis = all_cands_by_mid[mid]
                            vpos = [p for p, s in enumerate(smis) if s in smi_to_idx]
                            if not ps or not vpos:
                                continue
                            mi_t = torch.tensor([smi_to_idx[smis[p]] for p in vpos], dtype=torch.long, device=dev)
                            B = len(vpos)
                            sim_sum = np.zeros(B, dtype=np.float64); sim_cnt = np.zeros(B, dtype=np.int32)
                            for r in ps:
                                q_mz = np.asarray(r.ms2_mzs, dtype=np.float64)
                                q_it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
                                pmz = float(r.precursor_mz)
                                ok = np.isfinite(q_mz) & np.isfinite(q_it) & (q_it > 0.002) & (q_mz >= 35.0) & (q_mz <= pmz + 1.5)
                                q_mz, q_it = q_mz[ok], q_it[ok]
                                if len(q_mz) < 2:
                                    continue
                                ce_f = _parse_ce_h24(getattr(r, "collision_energy_ev", 25.0))
                                qadd = str(r.adduct).strip()
                                add_id = map_adduct_id(qadd); inst_id = map_inst_id(str(getattr(r, "instrument_type", "timsTOF")))
                                preds = []; wsum = 0.0
                                for ni, (net, w) in enumerate(PG_NETS):
                                    hf_a, fv_a = PG_HF[ni]
                                    pr = net.forward_from_frags(
                                        hf_a[mi_t], fv_a[mi_t],
                                        torch.full((B,), add_id, dtype=torch.long, device=dev),
                                        torch.full((B,), inst_id, dtype=torch.long, device=dev),
                                        torch.full((B,), ce_f, dtype=torch.float32, device=dev),
                                        torch.full((B,), pmz, dtype=torch.float32, device=dev),
                                    ).float().cpu().numpy()
                                    preds.append(w * pr); wsum += w
                                pred = sum(preds) / wsum
                                for j, p in enumerate(vpos):
                                    f = smi_to_f[smis[p]]
                                    p_mz = channel_mzs_pos_from_frag_mass(f["frag_mass"], float(f["prec_mass"]), pmz, int(f["n_frags"]), adduct=qadd)
                                    p_in = pred[j]
                                    keep = (p_mz > 35.0) & (p_in > 1e-4)
                                    if keep.sum() < 2:
                                        continue
                                    sim_sum[j] += spectral_entropy_sim(q_mz, q_it, p_mz[keep], p_in[keep])
                                    sim_cnt[j] += 1
                            pg_scores[mid] = {smis[p]: float(sim_sum[j] / sim_cnt[j]) for j, p in enumerate(vpos) if sim_cnt[j] > 0}
                    del PG_NETS, PG_HF
                    torch.cuda.empty_cache()
                    print(f"[H24a] Pos-GLACIER (timsTOF-native) scored={len(pg_scores)} mols in {time.time()-t_h24:.1f}s", flush=True)

                # 4b: Neg-GLACIER 4-model ensemble across ALL Neg adducts
                ck_paths = []
                for tag in ["neg_glacier_v1_ema", "neg_glacier_v2_ext_ema", "neg_glacier_v3_entropy_ema", "neg_glacier_v4_physfix_ema"]:
                    hits = sorted(glob.glob(f"/kaggle/input/**/{tag}.pt", recursive=True))
                    if hits:
                        ck_paths.append((Path(hits[0]), 0.2 if "v1" in tag else 0.25 if "v2" in tag else 0.35 if "v3" in tag else 0.2))
                if ck_paths and neg_mids and n_m > 0:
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
                    with torch.inference_mode():
                        H_F = {}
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
                        for mid in neg_mids:
                            ns = [r for r in spec_by_mid.get(mid, []) if _is_neg(r)]
                            smis = all_cands_by_mid[mid]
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
                                ce_f = _parse_ce_h24(getattr(r, "collision_energy_ev", 25.0))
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
                            ng_scores[mid] = {smis[p]: float(sim_sum[j] / sim_cnt[j]) for j, p in enumerate(vpos) if sim_cnt[j] > 0}
                    del NETS, H_F
                    torch.cuda.empty_cache()
                    print(f"[H24a] Neg-GLACIER scored={len(ng_scores)} mols in {time.time()-t_h24:.1f}s", flush=True)
            except Exception as _ge:
                print("[H24a] Pos/Neg-GLACIER warn:", _ge, flush=True)

        # ---- Step 5: 7-Model Cross-Paradigm Pos R1 Swap + 5-Family Hybrid Z-RRF R2-25 + Conditional R1/R2 Rescue ----
        def _z_rrf(vals, floor_std=0.05):
            arr = np.asarray([np.nan if x is None else float(x) for x in vals], dtype=np.float64)
            valid = np.isfinite(arr)
            if valid.sum() < 2:
                return None
            mu = float(arr[valid].mean())
            sd = max(float(arr[valid].std()), floor_std)
            z = np.zeros(len(arr), dtype=np.float64)
            z[valid] = (arr[valid] - mu) / sd
            v_idx = np.where(valid)[0]
            order = v_idx[np.argsort(-arr[v_idx])]
            rrf = np.zeros(len(arr), dtype=np.float64)
            for rk, idx in enumerate(order):
                rrf[idx] = 1.0 / (4.0 + rk)
            rrf_v = rrf[valid]
            r_sd = max(float(rrf_v.std()), 1e-6)
            rrf_z = np.zeros(len(arr), dtype=np.float64)
            rrf_z[valid] = (rrf[valid] - float(rrf_v.mean())) / r_sd
            return (1.0 - H24A_RRF_ALPHA) * z + H24A_RRF_ALPHA * rrf_z

        pos_swap_cands = []  # (priority_score, mid, best_c, tier)
        for mid in pos_mids:
            top = unlocked[mid]
            leader = top[0]
            l_fm = _formu(leader)
            l_tik = _taut_ik14(leader)
            if not l_fm:
                continue
            fi_d = f5_scores.get(mid, {})
            gl_d = gl_ft_scores.get(mid, {})
            ic_d = ice_ft_scores.get(mid, {})
            pg_d = pg_scores.get(mid, {})
            f0, g0, i0 = fi_d.get(leader), gl_d.get(leader), ic_d.get(leader)
            if f0 is None or g0 is None or i0 is None:
                continue
            pg0 = pg_d.get(leader)
            best_m, best_c, best_t = -1e9, None, ""
            for c in top[1:]:
                if _formu(c) != l_fm or _taut_ik14(c) == l_tik:
                    continue
                fc, gc, icv = fi_d.get(c), gl_d.get(c), ic_d.get(c)
                if fc is None or gc is None or icv is None:
                    continue
                dfi, dgl, dic = fc - f0, gc - g0, icv - i0
                # Count cached neural scorers (V10, V9, CP, V11) that strictly prefer c > leader
                jn_votes = 0
                for jnd in _jn4_list:
                    dm = jnd.get(mid)
                    if dm and (c in dm) and (leader in dm):
                        if dm[c] is not None and dm[leader] is not None and float(dm[c]) > float(dm[leader]):
                            jn_votes += 1
                pg_ok = True
                if pg0 is not None and pg_d.get(c) is not None:
                    pg_ok = (pg_d[c] >= pg0)

                # Tier 1: Proven H23d/e strict 3-family Forward-MS2
                t1 = (f0 < 0.30 and g0 < 0.55 and dfi >= 0.10 and dgl >= 0.05 and dic >= 0.05)
                # Tier 2: Cross-Paradigm 7-8 Model Consensus (3 Fwd-MS2 + Pos-GLACIER + >=3/4 Neural)
                t2 = (f0 < 0.45 and g0 < 0.70 and dfi >= 0.08 and dgl >= 0.04 and dic >= 0.04 and pg_ok and jn_votes >= 3)
                if t1 or t2:
                    mv = float(dfi + dgl + dic) + (0.05 if jn_votes >= 3 else 0.0)
                    if mv > best_m:
                        best_m, best_c, best_t = mv, c, ("T1+T2" if (t1 and t2) else ("T1" if t1 else "T2"))
            if best_c is not None:
                pos_swap_cands.append((best_m, mid, best_c, best_t))

        pos_swap_cands.sort(key=lambda x: -x[0])
        chosen_swaps = {mid: (c, t) for _, mid, c, t in pos_swap_cands[:H24A_CAP_POS_SWAP]}
        print(f"[H24a] Pos swaps eligible={len(pos_swap_cands)} chosen={len(chosen_swaps)} (cap={H24A_CAP_POS_SWAP})", flush=True)

        n_r1_swapped = 0
        n_r2_changed = 0
        n_r2_rescued = 0
        n_r1_rescued = 0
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
                cand_s, _ = chosen_swaps[mid]
                if cand_s in res[1:]:
                    idx_c = res.index(cand_s)
                    res = [cand_s, res[0]] + [x for j, x in enumerate(res) if j not in (0, idx_c)]
                    n_r1_swapped += 1
            else:
                # 5-Family Hybrid Z-RRF R2-25 KEEP1 (same-formula slots 1..24 only)
                l_fm = _formu(top[0])
                sf_slots = [i for i in range(1, len(top)) if l_fm and _formu(top[i]) == l_fm]
                if len(sf_slots) >= 2:
                    zs = []
                    for d_src in (gl_ft_scores, ice_ft_scores, f5_scores, pg_scores, ng_scores):
                        d_m = d_src.get(mid)
                        if d_m:
                            za = _z_rrf([d_m.get(s) for s in top], floor_std=0.05)
                            if za is not None:
                                zs.append(za)
                    if zs:
                        mean_z = np.mean(np.stack(zs, axis=0), axis=0)
                        sc = np.array([-math.log(1.0 + i) + H24A_R2_W * float(mean_z[i]) for i in range(len(top))], dtype=np.float64)
                        sf_sorted = sorted(sf_slots, key=lambda i: (-sc[i], i))
                        for slot_pos, src_i in zip(sf_slots, sf_sorted):
                            res[slot_pos] = top[src_i]
                        if res[1:] != top[1:]:
                            n_r2_changed += 1

                # H21b FPNet@100 Rank-2 Rescue + Ultra-Strict Conditional Rank-1 Rescue
                if mid in new_cands_by_mid:
                    gl_ref = max([x for x in (gl_ft_scores.get(mid, {}).get(s) for s in res[1:3]) if x is not None], default=None)
                    ic_ref = max([x for x in (ice_ft_scores.get(mid, {}).get(s) for s in res[1:3]) if x is not None], default=None)
                    f5_ref = max([x for x in (f5_scores.get(mid, {}).get(s) for s in res[1:3]) if x is not None], default=None)
                    pg_ref = max([x for x in (pg_scores.get(mid, {}).get(s) for s in res[1:3]) if x is not None], default=None)
                    ng_ref = max([x for x in (ng_scores.get(mid, {}).get(s) for s in res[1:3]) if x is not None], default=None)

                    top1_fams = {}
                    for fam, d_src in (("gl_ft", gl_ft_scores), ("ice_ft", ice_ft_scores), ("f5_con", f5_scores), ("pg", pg_scores), ("ng", ng_scores)):
                        vs = [(d_src.get(mid, {}).get(s), s) for s in new_cands_by_mid[mid] if d_src.get(mid, {}).get(s) is not None]
                        if vs:
                            top1_fams[fam] = max(vs, key=lambda x: x[0])[1]

                    best_s, best_sc = None, -1e9
                    for s in new_cands_by_mid[mid]:
                        if s in res:
                            continue
                        v = 0; diffs = []; top1_cnt = 0
                        for fam, d_src, r_val in (("gl_ft", gl_ft_scores, gl_ref), ("ice_ft", ice_ft_scores, ic_ref),
                                                  ("f5_con", f5_scores, f5_ref), ("pg", pg_scores, pg_ref), ("ng", ng_scores, ng_ref)):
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
                        # Check ultra-strict Conditional Rank-1 Rescue
                        f0_r = f5_scores.get(mid, {}).get(res[0])
                        g0_r = gl_ft_scores.get(mid, {}).get(res[0])
                        i0_r = ice_ft_scores.get(mid, {}).get(res[0])
                        fs_r = f5_scores.get(mid, {}).get(best_s)
                        gs_r = gl_ft_scores.get(mid, {}).get(best_s)
                        is_r = ice_ft_scores.get(mid, {}).get(best_s)
                        do_r1 = (
                            n_r1_rescued < H24A_CAP_R1_RESCUE
                            and f0_r is not None and f0_r < 0.25
                            and g0_r is not None and i0_r is not None
                            and fs_r is not None and gs_r is not None and is_r is not None
                            and (fs_r - f0_r) >= 0.15 and (gs_r - g0_r) >= 0.15 and (is_r - i0_r) >= 0.15
                        )
                        if do_r1:
                            res = [best_s] + res[:24]
                            n_r1_rescued += 1
                        else:
                            res = [res[0], best_s] + res[1:24]
                            n_r2_rescued += 1

            assert len(res) <= 25
            new_rows.append((mid, ";".join(res + tail)))

        if _is_dryrun:
            assert sub_p.read_bytes() == orig_bytes
            print(
                f"[H24a-DRYRUN] PASS | would_pos_swap={n_r1_swapped}/{len(pos_swap_cands)} "
                f"| would_r2_change={n_r2_changed} | would_r2_rescue={n_r2_rescued} | would_r1_rescue={n_r1_rescued} "
                f"| submission.csv untouched | elapsed={time.time()-t_h24:.1f}s",
                flush=True,
            )
        else:
            out_df = pd.DataFrame(new_rows, columns=["molecule_id", "smiles"])
            assert len(out_df) == len(sub), "Row count mismatch"
            tmp_p = Path("/kaggle/working/submission_h24a.tmp.csv")
            out_df.to_csv(tmp_p, index=False)
            tmp_p.replace(sub_p)
            print(
                f"[H24a] DONE | pos_swapped={n_r1_swapped}/{len(pos_swap_cands)} "
                f"| r2_25_changed={n_r2_changed} | r2_rescued={n_r2_rescued} | r1_rescued={n_r1_rescued} "
                f"| elapsed={time.time()-t_h24:.1f}s",
                flush=True,
            )
    except Exception as _exc:
        print("[H24a] FAIL-CLOSED (0.532 submission.csv preserved):", _exc, flush=True)
        traceback.print_exc()
'''


def make_code_cell(src: str) -> dict:
    raw = src.encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    blob = base64.b85encode(lzma.compress(raw, preset=9)).decode("ascii")
    wrapper = (
        "# Losslessly compressed H24a cell (lzma+b85+sha256) to fit Kaggle's 1 MB notebook limit.\n"
        "import base64 as _h24_b64, hashlib as _h24_hl, lzma as _h24_lz\n"
        f"_h24_src = _h24_lz.decompress(_h24_b64.b85decode({blob!r}))\n"
        f"assert _h24_hl.sha256(_h24_src).hexdigest() == {digest!r}\n"
        "exec(compile(_h24_src.decode('utf-8'), '<h24a_cell>', 'exec'), globals())\n"
    )
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": wrapper.splitlines(keepends=True),
    }


def main() -> None:
    out_dir = Path("kaggle/phase-h24a-0532-crossparadigm-posgl")
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = json.loads(BASE_NB.read_text())
    assert len(nb["cells"]) == 43
    nb["cells"].insert(42, make_code_cell(H24A_CELL))
    for c in nb["cells"]:
        if "outputs" in c:
            c["outputs"] = []
        if "execution_count" in c:
            c["execution_count"] = None
    nb_p = out_dir / "notebook.ipynb"
    nb_p.write_text(json.dumps(nb, separators=(",", ":")))

    meta = copy.deepcopy(json.loads(BASE_META.read_text()))
    meta.pop("id_no", None)
    meta["id"] = "nguynhucng/casmi26-h24a-0532-crossparadigm-posgl"
    meta["title"] = "Casmi26 H24a 0532 CrossParadigm PosGL"
    meta["code_file"] = "notebook.ipynb"
    meta["is_private"] = True
    ds = list(meta["dataset_sources"])
    for d in EXTRA_DATASETS_H24A:
        if d not in ds:
            ds.append(d)
    meta["dataset_sources"] = ds
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Built {out_dir}: {len(nb['cells'])} cells, {len(ds)} datasets, {nb_p.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
