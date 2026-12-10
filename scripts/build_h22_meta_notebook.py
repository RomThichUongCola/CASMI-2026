#!/usr/bin/env python3
"""Build kaggle/phase-h22-meta-0531-clean (0.531 base + 5-fold LightGBM Meta-Reranker v1 + H21b @100 Rank-2 rescue)."""
import ast
import json
from pathlib import Path

PREFLIGHT_H22 = '''# ===== PRE-FLIGHT (H22): Fail in 10s if any import, wheel, or checkpoint is missing! =====
import glob, os, subprocess, sys, types
from pathlib import Path

try:
    import rdkit
except ImportError:
    _pytag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    _rdk = [w for w in sorted(glob.glob("/kaggle/input/**/rdkit*.whl", recursive=True)) if _pytag in w and "2026" in w][:1] or \\
           [w for w in sorted(glob.glob("/kaggle/input/**/rdkit*.whl", recursive=True)) if _pytag in w][:1]
    assert _rdk, f"rdkit wheel missing for {_pytag}"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", _rdk[0]], check=True)

import lightgbm as lgb
_meta_cfg = sorted(glob.glob("/kaggle/input/**/casmi26-meta-reranker-v1/config.json", recursive=True)) or \\
            sorted(glob.glob("/kaggle/input/**/lgbm_ranker_f0.txt", recursive=True))
assert _meta_cfg, "casmi26-meta-reranker-v1 missing"
_meta_dir = Path(_meta_cfg[0]).parent
for _fk in range(5):
    assert (_meta_dir / f"lgbm_ranker_f{_fk}.txt").exists(), f"Missing lgbm_ranker_f{_fk}.txt"

rt_hits = sorted(glob.glob("/kaggle/input/**/phase_h13_overlay.py", recursive=True)) or \\
          sorted(glob.glob("/kaggle/input/**/neg_glacier.py", recursive=True))
assert rt_hits, "casmi runtime missing"
rt_dir = Path(rt_hits[0]).parent
for cand in (rt_dir, rt_dir / "casmi", rt_dir / "casmi" / "casmi"):
    if str(cand) not in sys.path:
        sys.path.insert(0, str(cand))
from casmi.neg_glacier import NegGLACIERNet, featurize_neg_glacier, spectral_entropy_sim, channel_mzs_from_frag_mass
from casmi.mol2spec import map_adduct_id, map_inst_id
for tag in ["neg_glacier_v1_ema", "neg_glacier_v2_ext_ema", "neg_glacier_v3_entropy_ema", "neg_glacier_v4_physfix_ema"]:
    assert glob.glob(f"/kaggle/input/**/{tag}.pt", recursive=True), f"Missing {tag}.pt"

_shim = sorted(glob.glob("/kaggle/input/**/casmi26-glacier/shim", recursive=True))
if _shim and _shim[0] not in sys.path:
    sys.path.insert(0, _shim[0])

_fio_hits = sorted(glob.glob("/kaggle/input/**/casmi26-fiora-os-v1", recursive=True))
assert _fio_hits, "casmi26-fiora-os-v1 missing"
_fio = _fio_hits[0]
_site = "/kaggle/working/fiora_site"
os.makedirs(_site, exist_ok=True)
_any_whls = [w for w in sorted(glob.glob(os.path.join(_fio, "**", "*.whl"), recursive=True)) if "none-any.whl" in w]
if _any_whls:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", _site] + _any_whls, check=True)
if _site not in sys.path:
    sys.path.insert(0, _site)
sys.path.insert(0, os.path.join(_fio, "scorer"))

for _stub in ("fastobo", "fiora.visualization", "fiora.visualization.spectrum_visualizer"):
    if _stub not in sys.modules:
        sys.modules[_stub] = types.ModuleType(_stub)

import torch, fiora_score as fs
_orig_run = fs.subprocess.run
fs.subprocess.run = lambda *a, **k: type("R", (), {"returncode": 0, "stderr": ""})()
try:
    fs.setup(device="cuda" if torch.cuda.is_available() else "cpu")
finally:
    fs.subprocess.run = _orig_run

from fiora.GNN.FioraModel import FioraModel
import torch_geometric

h20_ckpts = sorted(glob.glob("/kaggle/input/**/fiora_h20_f*_contrastive_fp16.pt", recursive=True))
assert len(h20_ckpts) == 5, f"Expected 5 contrastive heads, got {len(h20_ckpts)}"
_m_smoke = fs.make_metabolite("O=C(O)c1ccccc1", "[M+H]+", 30.0)
assert _m_smoke is not None, "make_metabolite smoke failed"
with torch.no_grad():
    _so_smoke = fs._S["sim"].simulate_and_score(_m_smoke, fs._S["model"], "compiled_probsALL", query_peaks=None)["sim_peaks"]
assert len(_so_smoke["mz"]) > 0, "simulate_and_score smoke failed"

for pat in ("glacier_h20_soup5_inten_fp32.pt", "iceberg_h20_soup5_inten_fp32.pt", "gl_runner.py", "ice_runner.py",
            "pc_mass.npy", "pc_off.npy", "pc_smiles.npy", "INDEX.json", "fingerprint_index.py", "fpnet_fold*.pt"):
    assert glob.glob(f"/kaggle/input/**/{pat}", recursive=True), f"Missing {pat}"

_fp_hits = sorted(glob.glob("/kaggle/input/**/casmi/fpnet.py", recursive=True))
assert _fp_hits, "Missing casmi/fpnet.py"
_fp_code = os.path.dirname(os.path.dirname(_fp_hits[0]))
for _k in [k for k in sys.modules if k == "casmi" or k.startswith("casmi.")]:
    del sys.modules[_k]
sys.path.insert(0, _fp_code)
from casmi import fpnet as _fp_chk, chem as _chem_chk
for _k in [k for k in sys.modules if k == "casmi" or k.startswith("casmi.")]:
    del sys.modules[_k]
print(f"[PRE-FLIGHT H22 OK] MetaReranker=5f, FIORA+Contr5f={len(h20_ckpts)}, NegGL=4, GL+ICE soup5, FPNet+PubChemTier verified!", flush=True)
'''


def main():
    out_dir = Path("kaggle/phase-h22-meta-0531-clean")
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = json.load(open("kaggle/phase-h21b-0531-clean/notebook.ipynb"))

    nb["cells"][4]["source"] = PREFLIGHT_H22.splitlines(keepends=True)
    src = "".join(nb["cells"][-2]["source"])

    # 1. Ensure _fp_code is at sys.path[0] before importing fpnet, chem (so casmi26-h2-posiso-runtime/casmi doesn't shadow it)
    _fp_ins = (
        "    _fp_hits_c = sorted(glob.glob(\"/kaggle/input/**/casmi/fpnet.py\", recursive=True))\n"
        "    _fp_code_c = os.path.dirname(os.path.dirname(_fp_hits_c[0]))\n"
        "    if _fp_code_c in sys.path:\n"
        "        sys.path.remove(_fp_code_c)\n"
        "    sys.path.insert(0, _fp_code_c)\n"
        "    for _k in [k for k in sys.modules if k == 'casmi' or k.startswith('casmi.')]:\n"
        "        del sys.modules[_k]\n"
        "    from casmi import fpnet, chem"
    )
    src = src.replace(
        "    for _k in [k for k in sys.modules if k == 'casmi' or k.startswith('casmi.')]:\n        del sys.modules[_k]\n    from casmi import fpnet, chem",
        _fp_ins
    )
    # 1b. Update H21b -> H22 tags and unlock threshold (ll < 0.85 matches lmax < 0.85 gate)
    src = src.replace("PHASE H21 (Clean on 0.531)", "PHASE H22 (Clean on 0.531 + Meta-Reranker v1 + H21b @100)")
    src = src.replace("if ll < 0.80 and not apex_hit and len(top) >= 3:", "if ll < 0.85 and not apex_hit and len(top) >= 3:")
    src = src.replace("[H21b]", "[H22]")
    src = src.replace("[H21b-DRYRUN]", "[H22-DRYRUN]")

    # 2. Load submission_pre_npx.csv and neural_candidate_features.parquet right after LIB_MAX
    old_libmax = '    LIB_MAX = nf.groupby("molecule_id")["library_max"].max().to_dict()'
    new_libmax = (
        '    LIB_MAX = nf.groupby("molecule_id")["library_max"].max().to_dict()\n'
        '    _pre_npx_map = {}\n'
        '    _npx_p = Path("/kaggle/working/submission_pre_npx.csv")\n'
        '    if _npx_p.exists():\n'
        '        _npx_df = pd.read_csv(_npx_p, dtype=str, keep_default_na=False)\n'
        '        for _r in _npx_df.itertuples(index=False):\n'
        '            _pre_npx_map[str(_r.molecule_id)] = [v for v in str(_r.smiles).split(";") if v][:25]\n'
        '    _ncf_p = Path("/kaggle/working/neural_candidate_features.parquet")\n'
        '    _ncf_df = pd.read_parquet(_ncf_p).drop_duplicates(["molecule_id", "smiles"]) if _ncf_p.exists() else nf'
    )
    assert old_libmax in src
    src = src.replace(old_libmax, new_libmax, 1)

    # 3. Define all_cands[mid] = meta_cands[mid] (top25 pre_npx) + new_cands_by_mid[mid] (FPNet@100)
    old_del_fp = '    del fp_models\n    print(f"[H22] FPNet@100 new cands for {len(new_cands_by_mid)} mols in {time.time()-t_h21_start:.1f}s", flush=True)'
    new_del_fp = (
        '    del fp_models\n'
        '    meta_cands_by_mid = {mid: (_pre_npx_map.get(mid) or top)[:25] for mid, top in unlocked_tops.items()}\n'
        '    all_cands_by_mid = {mid: list(dict.fromkeys(meta_cands_by_mid[mid] + new_cands_by_mid.get(mid, []))) for mid in unlocked_tops}\n'
        '    print(f"[H22] FPNet@100 new cands for {len(new_cands_by_mid)} mols (total unlocked={len(all_cands_by_mid)}) in {time.time()-t_h21_start:.1f}s", flush=True)'
    )
    assert old_del_fp in src
    src = src.replace(old_del_fp, new_del_fp, 1)

    # 4. Score ALL unlocked molecules' all_cands_by_mid[mid] in Step 2 (GL+ICE), Step 3 (FIORA soup5), Step 3b (NegGL)
    src = src.replace(
        '        for mid, added in new_cands_by_mid.items():',
        '        for mid, _all_cs in all_cands_by_mid.items():'
    )
    src = src.replace(
        '            if sps:\n                _p2_in.append({"mid": mid, "cands": unlocked_tops[mid][:3] + added, "spectra": sps})',
        '            if sps:\n                _p2_in.append({"mid": mid, "cands": _all_cs, "spectra": sps})'
    )

    # Upgrade Step 3 FIORA 5-fold -> weight-averaged FIORA-Contr soup5 (5x faster, 0.4694 vs 0.4714)

    new_fiora_load = '''    _h20_hps = sorted(glob.glob("/kaggle/input/**/fiora_h20_f*_contrastive_fp16.pt", recursive=True))
    _sds = [torch.load(hp, map_location="cpu", weights_only=False) for hp in _h20_hps]
    _soup_sd = {k: (sum(sd[k].float() for sd in _sds) / len(_sds)).to(_sds[0][k].dtype) if _sds[0][k].is_floating_point() else _sds[0][k] for k in _sds[0].keys()}
    F_SOUP = FioraModel.load_from_state_dict(fiora_base_pt).eval().to(dev)
    F_SOUP.load_state_dict(_soup_sd, strict=False)
    del _sds, _soup_sd

    f5_scores = {}
    deadline = time.time() + 1800
    for mid, _all_cs in all_cands_by_mid.items():
        if time.time() >= deadline:
            break
        f5_scores[mid] = {}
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
        conds = sorted({(a, e) for a, e, _, _ in specs})
        if not conds:
            continue
        for smi in _all_cs:
            if time.time() >= deadline:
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
                            sims.append(fs.entropy_sim(mz_s, it_s, pm, pi))
                if sims:
                    f5_scores[mid][smi] = float(np.mean(sims))
            except Exception:
                continue
    del F_SOUP
    torch.cuda.empty_cache()'''

    _f_start = src.index('    F_MODELS = []')
    _f_end = src.index('    print(f"[H22] FIORA')
    src = src[:_f_start] + new_fiora_load + '\n' + src[_f_end:]

    # Update Step 3b NegGL to score all_cands_by_mid[mid]
    src = src.replace(
        '        rows_ng = [(mid, s) for mid, added in new_cands_by_mid.items()\n                   if any(is_neg_row(r) for r in spec_by_mid.get(mid, []))\n                   for s in (unlocked_tops[mid][:3] + added)]',
        '        rows_ng = [(mid, s) for mid, _all_cs in all_cands_by_mid.items()\n                   if any(is_neg_row(r) for r in spec_by_mid.get(mid, []))\n                   for s in _all_cs]'
    )

    # 5. Insert Step 4a (5-fold LightGBM Meta-Reranker v1) right before Step 4!
    step4a_meta = '''    # ---- Step 4a: 5-Fold LightGBM Meta-Reranker v1 on unlocked top-25 (lmax < 0.85) ----
    reranked_tops = {}
    n_meta_reranked = 0
    try:
        import lightgbm as lgb
        _meta_cfg_p = sorted(glob.glob("/kaggle/input/**/casmi26-meta-reranker-v1/config.json", recursive=True)) or \\
                      sorted(glob.glob("/kaggle/input/**/lgbm_ranker_f0.txt", recursive=True))
        _meta_dir = Path(_meta_cfg_p[0]).parent
        _meta_cfg = json.loads((_meta_dir / "config.json").read_text())
        _feat_cols = _meta_cfg["feat_cols"]
        _score_cols = _meta_cfg["score_cols"]
        _boosters = [lgb.Booster(model_file=str(_meta_dir / f"lgbm_ranker_f{k}.txt")) for k in range(5)]

        _meta_rows = []
        for mid, c_list in meta_cands_by_mid.items():
            for rk, smi in enumerate(c_list, 1):
                _meta_rows.append((mid, smi, rk, 1.0 / (rk + 1.0)))
        if _meta_rows:
            _mdf = pd.DataFrame(_meta_rows, columns=["molecule_id", "smiles", "rk_npx", "rk_npx_rr"])
            _mdf = _mdf.merge(_ncf_df, on=["molecule_id", "smiles"], how="left")
            _mdf["glacier_ft_oof"] = [gl_ft_scores.get(m, {}).get(s, np.nan) for m, s in zip(_mdf["molecule_id"], _mdf["smiles"])]
            _mdf["iceberg_ft_oof"] = [ice_ft_scores.get(m, {}).get(s, np.nan) for m, s in zip(_mdf["molecule_id"], _mdf["smiles"])]
            _mdf["fiora_contr_oof"] = [f5_scores.get(m, {}).get(s, np.nan) for m, s in zip(_mdf["molecule_id"], _mdf["smiles"])]
            _mdf["neggl"] = [ng_scores.get(m, {}).get(s, np.nan) for m, s in zip(_mdf["molecule_id"], _mdf["smiles"])]

            _pol_m, _add_m = {}, {}
            for mid in meta_cands_by_mid:
                _adds = {str(r.adduct).strip() for r in spec_by_mid.get(mid, [])}
                _add_m[mid] = _adds
                _hp = any(a.endswith("+") for a in _adds)
                _hn = any(a.endswith("-") for a in _adds)
                _pol_m[mid] = "Dual" if (_hp and _hn) else ("Pos" if _hp else "Neg")

            _mdf["is_pos"] = [1.0 if _pol_m.get(m) == "Pos" else 0.0 for m in _mdf["molecule_id"]]
            _mdf["is_dual"] = [1.0 if _pol_m.get(m) == "Dual" else 0.0 for m in _mdf["molecule_id"]]
            _mdf["is_neg"] = [1.0 if _pol_m.get(m) == "Neg" else 0.0 for m in _mdf["molecule_id"]]
            _AD8 = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+CH2O2-H]-", "[M+Cl]-", "[M+C2H4O2-H]-"]
            for _ai, _ad in enumerate(_AD8):
                _mdf[f"ad_{_ai}"] = [1.0 if _ad in _add_m.get(m, set()) else 0.0 for m in _mdf["molecule_id"]]

            for _c in _score_cols:
                if _c not in _mdf.columns:
                    _mdf[_c] = np.nan
                _mdf[_c] = _mdf[_c].astype(np.float32)
                _grp = _mdf.groupby("molecule_id")[_c]
                _mdf[_c + "_diffmax"] = _mdf[_c] - _grp.transform("max")
                _std = _grp.transform("std").replace(0, np.nan)
                _mdf[_c + "_z"] = ((_mdf[_c] - _grp.transform("mean")) / _std).fillna(0.0).astype(np.float32)

            _mdf["ft_mean"] = _mdf[["glacier_ft_oof", "iceberg_ft_oof"]].mean(axis=1)
            _mdf["ft_max"] = _mdf[["glacier_ft_oof", "iceberg_ft_oof"]].max(axis=1)
            _mdf["ft_neggl_max"] = _mdf[["glacier_ft_oof", "iceberg_ft_oof", "neggl"]].max(axis=1)
            _mdf["ft_all_mean"] = _mdf[["glacier_ft_oof", "iceberg_ft_oof", "fiora_contr_oof"]].mean(axis=1)
            _mdf["ft_all_max"] = _mdf[["glacier_ft_oof", "iceberg_ft_oof", "fiora_contr_oof", "neggl"]].max(axis=1)

            for _fc in _feat_cols:
                if _fc not in _mdf.columns:
                    _mdf[_fc] = np.nan
            _X = _mdf[_feat_cols].to_numpy(np.float32)
            _mdf["_meta_pred"] = np.mean([b.predict(_X) for b in _boosters], axis=0)
            for mid, g in _mdf.groupby("molecule_id", sort=False):
                reranked_tops[str(mid)] = g.sort_values("_meta_pred", ascending=False)["smiles"].tolist()[:25]
                n_meta_reranked += 1
        print(f"[H22] Meta-Reranker v1 reranked={n_meta_reranked} mols in {time.time()-t_h21_start:.1f}s", flush=True)
    except Exception as _me:
        print("[H22] Meta-Reranker warn:", _me, flush=True)

    # ---- Step 4b: Rank-2 Rescue'''

    # 5. Replace entire Step 4 with Step 4a (Meta-Reranker v1) + Step 4b (High-confidence Rank-1 Rescue d>=0.10)
    _s4_start = src.index('    # ---- Step 4: Clean Rank-2 Injection')
    _s4_end = src.rindex('    if _is_dryrun:')
    step4_full = step4a_meta + '''
    n_inj = 0
    new_rows = []
    for row in sub.itertuples(index=False):
        mid = str(row.molecule_id)
        lst = [v for v in str(row.smiles).split(";") if v]
        top = lst[:25]; tail = lst[25:]
        base_top = reranked_tops.get(mid, top)
        if mid not in new_cands_by_mid or mid not in unlocked_tops or len(base_top) < 3:
            new_rows.append((mid, ";".join((base_top + tail) if mid in reranked_tops else lst)))
            continue
        gl_ref = max([x for x in (gl_ft_scores.get(mid, {}).get(s) for s in base_top[1:3]) if x is not None], default=None)
        ic_ref = max([x for x in (ice_ft_scores.get(mid, {}).get(s) for s in base_top[1:3]) if x is not None], default=None)
        f5_ref = max([x for x in (f5_scores.get(mid, {}).get(s) for s in base_top[1:3]) if x is not None], default=None)
        ng_ref = max([x for x in (ng_scores.get(mid, {}).get(s) for s in base_top[1:3]) if x is not None], default=None)

        top1_fams = {}
        for fam, d_src in (("gl_ft", gl_ft_scores), ("ice_ft", ice_ft_scores), ("f5_con", f5_scores), ("ng", ng_scores)):
            vs = [(d_src.get(mid, {}).get(s), s) for s in new_cands_by_mid[mid] if d_src.get(mid, {}).get(s) is not None]
            if vs:
                top1_fams[fam] = max(vs, key=lambda x: x[0])[1]

        best_s, best_sc = None, -1e9
        for s in new_cands_by_mid[mid]:
            if s in base_top:
                continue
            diffs = []
            v = 0
            top1_cnt = 0
            for fam, sc_d, ref in (("gl_ft", gl_ft_scores, gl_ref), ("ice_ft", ice_ft_scores, ic_ref),
                                   ("f5_con", f5_scores, f5_ref), ("ng", ng_scores, ng_ref)):
                val = sc_d.get(mid, {}).get(s)
                if val is not None and ref is not None:
                    d = float(val) - float(ref)
                    diffs.append(d)
                    if d >= 0.10:
                        v += 1
                    if top1_fams.get(fam) == s:
                        top1_cnt += 1
            if v >= 2 and diffs and np.mean(diffs) >= 0.10 and top1_cnt >= 2:
                sc = float(np.mean(diffs))
                if sc > best_sc:
                    best_sc = sc; best_s = s

        if best_s is not None and best_s not in base_top:
            res = [best_s] + base_top[:24]
            assert res[0] == best_s and len(res) <= 25
            n_inj += 1
            new_rows.append((mid, ";".join(res + tail)))
        else:
            new_rows.append((mid, ";".join((base_top + tail) if mid in reranked_tops else lst)))

'''
    src = src[:_s4_start] + step4_full + src[_s4_end:]
    src = src.replace("Rank-2 rescues", "Rank-1 rescues")

    nb["cells"][-2]["source"] = src.splitlines(keepends=True)

    # Validate syntax of every code cell
    for ci, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            c_src = "".join(cell["source"])
            if not c_src.lstrip().startswith(("!", "%")):
                ast.parse(c_src)

    (out_dir / "notebook.ipynb").write_text(json.dumps(nb, indent=1))

    meta = json.load(open("kaggle/phase-h21b-0531-clean/kernel-metadata.json"))
    meta["id"] = "nguynhucng/casmi26-h22-meta-0531-clean"
    meta["title"] = "Casmi26 H22 Meta 0531 Clean"
    if "nguynhucng/casmi26-meta-reranker-v1" not in meta["dataset_sources"]:
        meta["dataset_sources"].append("nguynhucng/casmi26-meta-reranker-v1")
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Built", out_dir, "successfully!")


if __name__ == "__main__":
    main()
