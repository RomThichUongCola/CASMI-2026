#!/usr/bin/env python3
"""Build kaggle/phase-h21b-0531-clean (0.531 base + H21 @100 + NegGL + r2 + top1_in_fp Rank-2 rescue)."""
import ast
import json
from pathlib import Path

PREFLIGHT_H21B = '''# ===== PRE-FLIGHT (H21b): Fail in 10s if any import, wheel, or checkpoint is missing! =====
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
print(f"[PRE-FLIGHT H21b OK] FIORA+Contr5f={len(h20_ckpts)}, NegGL=4, GL+ICE soup5, FPNet+PubChemTier verified!", flush=True)
'''

NEGGL_BLOCK = '''    # ---- Step 3b: Score (top[:3] + new FPNet@100 cands) on Neg-capable mols with 4xNeg-GLACIER ----
    ng_scores = {}
    try:
        from concurrent.futures import ProcessPoolExecutor
        rt_hits = sorted(glob.glob("/kaggle/input/**/phase_h13_overlay.py", recursive=True)) or \\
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

        def is_neg_row(r):
            a = str(r.adduct).strip()
            return a.endswith("-") or "neg" in str(getattr(r, "ionization_mode", "")).lower()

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

        def _feat_ng(smi):
            try:
                return smi, featurize_neg_glacier(smi)
            except Exception:
                return smi, None

        rows_ng = [(mid, s) for mid, added in new_cands_by_mid.items()
                   if any(is_neg_row(r) for r in spec_by_mid.get(mid, []))
                   for s in (unlocked_tops[mid][:3] + added)]
        df_ng = pd.DataFrame(rows_ng, columns=["molecule_id", "smiles"])
        uniq_ng = df_ng["smiles"].unique().tolist() if len(df_ng) else []
        smi_to_f = {}
        if uniq_ng:
            with ProcessPoolExecutor(max_workers=8) as ex:
                for s, f in ex.map(_feat_ng, uniq_ng, chunksize=32):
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
                    ns = [r for r in spec_by_mid.get(mid_s, []) if is_neg_row(r)]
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
        print(f"[H21b] NegGL scored={len(ng_scores)} mols in {time.time()-t_h21_start:.1f}s", flush=True)
    except Exception as _nge:
        print("[H21b] NegGL warn:", _nge, flush=True)
'''


def main():
    out_dir = Path("kaggle/phase-h21b-0531-clean")
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = json.load(open("kaggle/phase-h21-0531-clean/notebook.ipynb"))

    nb["cells"][4]["source"] = PREFLIGHT_H21B.splitlines(keepends=True)

    h21_src = "".join(nb["cells"][-2]["source"])
    # 1. Upgrade FPNet@50 -> FPNet@100 (up to 40 new cands) + isolate casmi namespace for fpnet
    h21_src = h21_src.replace(
        "    from casmi import fpnet, chem",
        "    for _k in [k for k in sys.modules if k == 'casmi' or k.startswith('casmi.')]:\n        del sys.modules[_k]\n    from casmi import fpnet, chem"
    )
    h21_src = h21_src.replace("order = np.argsort(-sc)[:50]", "order = np.argsort(-sc)[:100]")
    h21_src = h21_src.replace("if len(added) >= 25:", "if len(added) >= 40:")
    h21_src = h21_src.replace("FPNet@50", "FPNet@100")

    # 1a. Ensure P2_H21_SUB never tries to pip install cp312 rdkit wheel on Python 3.13
    h21_src = h21_src.replace(
        'gl.setup_env(types.SimpleNamespace(pkg=gl_pkg, site=site_dir, wheels=None, any_rdkit=True), print)',
        'import glob as _g, subprocess as _sp2, pathlib as _pl\\n    _use_site = site_dir if _pl.Path(site_dir, ".ice_site_ok").exists() else "none"\\n    if _use_site == "none":\\n        _pl.Path(site_dir).mkdir(parents=True, exist_ok=True)\\n        _wh = sorted(_g.glob(ice_pkg + "/wheels/*-none-any.whl"))\\n        if _wh: _sp2.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", site_dir] + _wh, check=True)\\n        if site_dir not in sys.path: sys.path.insert(0, site_dir)\\n    gl.setup_env(types.SimpleNamespace(pkg=gl_pkg, site=_use_site, wheels=None, any_rdkit=True), print)'
    )
    h21_src = h21_src.replace(
        'ice.setup_env(types.SimpleNamespace(pkg=ice_pkg, site=site_dir, wheels=None, any_rdkit=True), print)',
        '_use_site2 = site_dir if _pl.Path(site_dir, ".ice_site_ok").exists() else "none"\\n    if _use_site2 == "none" and site_dir not in sys.path: sys.path.insert(0, site_dir)\\n    ice.setup_env(types.SimpleNamespace(pkg=ice_pkg, site=_use_site2, wheels=None, any_rdkit=True), print)'
    )

    # 1b. If visible placeholder commit (not IS_RERUN) has unlocked=0, dry-run 4 Neg+Pos mols (without touching submission.csv)
    old_unl_print = '    print(f"[H21] total={len(sub)} unlocked={len(unlocked_tops)}", flush=True)'
    new_unl_print = (
        '    print(f"[H21b] total={len(sub)} unlocked={len(unlocked_tops)}", flush=True)\n'
        '    _is_dryrun = (not globals().get("IS_RERUN", False)) and (len(unlocked_tops) == 0)\n'
        '    if _is_dryrun:\n'
        '        for row in sub.itertuples(index=False):\n'
        '            mid = str(row.molecule_id)\n'
        '            top = [v for v in str(row.smiles).split(";") if v][:25]\n'
        '            if len(top) >= 3:\n'
        '                unlocked_tops[mid] = top\n'
        '            if len(unlocked_tops) >= 6:\n'
        '                break\n'
        '        print(f"[H21b] Visible placeholder commit: dry-running on {len(unlocked_tops)} sample mols", flush=True)'
    )
    assert old_unl_print in h21_src
    h21_src = h21_src.replace(old_unl_print, new_unl_print)

    # 2. Insert NegGL scoring right before Step 4
    step4_anchor = "    # ---- Step 4: Clean Rank-2 Injection"
    assert step4_anchor in h21_src
    new_step4 = '''    # ---- Step 4: Clean Rank-2 Injection (@100 + NegGL + r2 + rv=2 + d=0.05 + top1_in_fp) ----
    n_inj = 0
    new_rows = []
    for row in sub.itertuples(index=False):
        mid = str(row.molecule_id)
        lst = [v for v in str(row.smiles).split(";") if v]
        top = lst[:25]; tail = lst[25:]
        if mid not in new_cands_by_mid or len(top) < 3:
            new_rows.append((mid, ";".join(lst)))
            continue
        gl_ref = max([x for x in (gl_ft_scores.get(mid, {}).get(s) for s in top[1:3]) if x is not None], default=None)
        ic_ref = max([x for x in (ice_ft_scores.get(mid, {}).get(s) for s in top[1:3]) if x is not None], default=None)
        f5_ref = max([x for x in (f5_scores.get(mid, {}).get(s) for s in top[1:3]) if x is not None], default=None)
        ng_ref = max([x for x in (ng_scores.get(mid, {}).get(s) for s in top[1:3]) if x is not None], default=None)

        top1_fams = {}
        for fam, d_src in (("gl_ft", gl_ft_scores), ("ice_ft", ice_ft_scores), ("f5_con", f5_scores), ("ng", ng_scores)):
            vs = [(d_src.get(mid, {}).get(s), s) for s in new_cands_by_mid[mid] if d_src.get(mid, {}).get(s) is not None]
            if vs:
                top1_fams[fam] = max(vs, key=lambda x: x[0])[1]

        best_s, best_sc = None, -1e9
        for s in new_cands_by_mid[mid]:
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

        if best_s is not None and best_s not in top:
            res = [top[0], best_s] + top[1:24]
            assert res[0] == top[0] and len(res) <= 25
            n_inj += 1
            new_rows.append((mid, ";".join(res + tail)))
        else:
            new_rows.append((mid, ";".join(lst)))'''

    idx_s4 = h21_src.index(step4_anchor)
    idx_tail = h21_src.index('    pd.DataFrame(new_rows, columns=["molecule_id", "smiles"]).to_csv(sub_p, index=False)')
    tail_block = '''    if _is_dryrun:
        print(f"[H21b-DRYRUN] would_inject={n_inj} (submission.csv kept untouched) in {time.time()-t_h21_start:.1f}s", flush=True)
    else:
        pd.DataFrame(new_rows, columns=["molecule_id", "smiles"]).to_csv(sub_p, index=False)
        print(f"[H21b] DONE injected={n_inj} Rank-2 rescues in {time.time()-t_h21_start:.1f}s", flush=True)
except Exception as exc:
    print("[H21b] ERROR:", exc, flush=True)
    traceback.print_exc()
    raise
'''
    h21_src = h21_src[:idx_s4] + NEGGL_BLOCK + "\n" + new_step4 + "\n\n" + tail_block
    h21_src = h21_src.replace("[H21]", "[H21b]")

    ast.parse(PREFLIGHT_H21B)
    ast.parse(h21_src)
    nb["cells"][-2]["source"] = h21_src.splitlines(keepends=True)
    json.dump(nb, open(out_dir / "notebook.ipynb", "w"), indent=1)

    meta = json.load(open("kaggle/phase-h21-0531-clean/kernel-metadata.json"))
    extra_ng = [
        "nguynhucng/casmi26-h2-posiso-runtime",
        "nguynhucng/casmi26-neg-glacier-v1-ckpt",
        "nguynhucng/casmi26-neg-glacier-v2-ext-ckpt",
        "nguynhucng/casmi26-neg-glacier-v3-entropy-ckpt",
        "nguynhucng/casmi26-neg-glacier-v4-physfix-ckpt",
    ]
    meta["id"] = "nguynhucng/casmi26-h21b-0531-clean"
    meta["title"] = "Casmi26 H21b 0531 Clean"
    meta["dataset_sources"] = list(dict.fromkeys(meta["dataset_sources"] + extra_ng))
    json.dump(meta, open(out_dir / "kernel-metadata.json", "w"), indent=1)
    print("Built kaggle/phase-h21b-0531-clean with", len(nb["cells"]), "cells and", len(meta["dataset_sources"]), "datasets")


if __name__ == "__main__":
    main()
