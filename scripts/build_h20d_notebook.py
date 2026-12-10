#!/usr/bin/env python3
"""Build kaggle/phase-h20d-0531-pillar2 (0.531 base + 5-fold Contrastive FIORA + GLACIER-ft soup5 + ICEBERG-ft soup5 + 4xNegGL)."""
import json
from pathlib import Path

P2_SUB_SCRIPT = '''import json, sys, time, types, torch
in_mols = json.load(open("/kaggle/working/p2_in.json"))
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
    pr.predict(sorted(jobs), time.time() + 720)
    out_gl = {}
    for mid, (pl, cs, c_ok) in plans.items():
        sc = gl.score_molecule(pl, c_ok, pr.cache)
        out_gl[mid] = {s: sc.get(s) for s in cs}
    json.dump(out_gl, open("/kaggle/working/gl_ft_out.json", "w"))
    print(f"[P2] GLACIER-ft soup5 scored={len(out_gl)} mols", flush=True)
    del m_gl, pr
    torch.cuda.empty_cache()
except Exception as e:
    print("[P2] GLACIER-ft warn:", e, flush=True)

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
    pr.predict(sorted(jobs), time.time() + 720)
    out_ic = {}
    for mid, (pl, cs, c_ok) in plans.items():
        sc = ice.score_molecule(pl, c_ok, pr.cache)
        out_ic[mid] = {s: sc.get(s) for s in cs}
    json.dump(out_ic, open("/kaggle/working/ice_ft_out.json", "w"))
    print(f"[P2] ICEBERG-ft soup5 scored={len(out_ic)} mols", flush=True)
except Exception as e:
    print("[P2] ICEBERG-ft warn:", e, flush=True)
'''


def main():
    out_dir = Path("kaggle/phase-h20d-0531-pillar2")
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = json.load(open("kaggle/phase-h20c-0531-stacker/notebook.ipynb"))

    pf_src = "".join(nb["cells"][4]["source"])
    extra_pf = (
        "\nassert glob.glob('/kaggle/input/**/glacier_h20_soup5_inten_fp32.pt', recursive=True), 'Missing glacier_h20_soup5_inten_fp32.pt'\n"
        "assert glob.glob('/kaggle/input/**/iceberg_h20_soup5_inten_fp32.pt', recursive=True), 'Missing iceberg_h20_soup5_inten_fp32.pt'\n"
        "assert glob.glob('/kaggle/input/**/gl_runner.py', recursive=True), 'Missing gl_runner.py'\n"
        "assert glob.glob('/kaggle/input/**/ice_runner.py', recursive=True), 'Missing ice_runner.py'\n"
        "print('[PRE-FLIGHT] Pillar 2 (GLACIER-ft soup5 + ICEBERG-ft soup5) verified!', flush=True)\n"
    )
    nb["cells"][4]["source"] = (pf_src + extra_pf).splitlines(keepends=True)

    h20_src = "".join(nb["cells"][-2]["source"])
    anchor_gl = '    gl_scores = json.load(open(gl_p)) if gl_p.exists() else {}'
    p2_block = (
        '    gl_scores = json.load(open(gl_p)) if gl_p.exists() else (S.get("_gl_out") or {})\n'
        '    ice_p = Path("/kaggle/working/ice_work/ice_out.json")\n'
        '    ice_zs_scores = json.load(open(ice_p)) if ice_p.exists() else (S.get("_ice_out") or {})'
    )
    assert anchor_gl in h20_src, "anchor_gl missing"
    h20_src = h20_src.replace(anchor_gl, p2_block)

    anchor_unl = '    print(f"[H20c] FIORA 6-head'
    p2_sub = (
        '    # ---- Pillar 2 Subprocess: GLACIER-ft soup5 + ICEBERG-ft soup5 on unlocked Pos molecules ----\n'
        '    gl_ft_scores, ice_ft_scores = {}, {}\n'
        '    try:\n'
        '        _gl_pkg = str(Path(sorted(glob.glob("/kaggle/input/**/gl_runner.py", recursive=True))[0]).parent)\n'
        '        _ice_pkg = str(Path(sorted(glob.glob("/kaggle/input/**/ice_runner.py", recursive=True))[0]).parent)\n'
        '        _gl_ft_pt = sorted(glob.glob("/kaggle/input/**/glacier_h20_soup5_inten_fp32.pt", recursive=True))[0]\n'
        '        _ice_ft_pt = sorted(glob.glob("/kaggle/input/**/iceberg_h20_soup5_inten_fp32.pt", recursive=True))[0]\n'
        '        _site_p2 = "/kaggle/working/ice_site" if Path("/kaggle/working/ice_site/.ice_site_ok").exists() else "/kaggle/working/p2_site"\n'
        '        _p2_in = []\n'
        '        _COV6 = {"[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H4O2+H]+"}\n'
        '        _ALIAS = {"[M-2H2O+H]+": "[M-H4O2+H]+"}\n'
        '        for mid, cs in unlocked_cands.items():\n'
        '            sps = []\n'
        '            for r in spec_by_mid.get(mid, []):\n'
        '                ad = _ALIAS.get(str(r.adduct), str(r.adduct))\n'
        '                if ad not in _COV6:\n'
        '                    continue\n'
        '                sps.append({\n'
        '                    "mz": np.asarray(r.ms2_mzs, float).tolist(),\n'
        '                    "it": np.asarray(r.ms2_normalized_intensities, float).tolist(),\n'
        '                    "prec": float(r.precursor_mz), "adduct": ad, "mode": +1,\n'
        '                    "instrument": str(getattr(r, "instrument_type", "QTOF")),\n'
        '                    "ce_ev": np.atleast_1d(np.asarray(r.collision_energy_ev, float)).tolist(),\n'
        '                    "ce_orig": str(getattr(r, "collision_energy_orig", "")),\n'
        '                    "ce_units": str(getattr(r, "collision_energy_units", "eV")),\n'
        '                })\n'
        '            if sps:\n'
        '                _p2_in.append({"mid": mid, "cands": cs, "spectra": sps})\n'
        '        Path("/kaggle/working/p2_in.json").write_text(json.dumps(_p2_in))\n'
        '        _sub_py = Path("/kaggle/working/run_p2_sub.py")\n'
        f'        _sub_py.write_text({P2_SUB_SCRIPT!r})\n'
        '        subprocess.run([sys.executable, str(_sub_py), _gl_pkg, _ice_pkg, _gl_ft_pt, _ice_ft_pt, _site_p2], timeout=1500)\n'
        '        if Path("/kaggle/working/gl_ft_out.json").exists():\n'
        '            gl_ft_scores = json.load(open("/kaggle/working/gl_ft_out.json"))\n'
        '        if Path("/kaggle/working/ice_ft_out.json").exists():\n'
        '            ice_ft_scores = json.load(open("/kaggle/working/ice_ft_out.json"))\n'
        '    except Exception as _p2e:\n'
        '        print("[H20d] Pillar 2 warn:", _p2e, flush=True)\n'
    )
    assert anchor_unl in h20_src, "anchor_unl missing"
    h20_src = h20_src.replace(anchor_unl, p2_sub + "\n" + anchor_unl)

    old_stack = "    W = np.array([2.0980, 1.4566, 0.3100, 0.2869, 0.8790, 0.1735], dtype=np.float64)"
    new_stack = "    W = np.array([2.0755, 1.2399, 0.3024, 0.1022, 0.0539, 0.2781, 0.2173, 0.8836, 0.1695], dtype=np.float64)"
    assert old_stack in h20_src, "old_stack missing"
    h20_src = h20_src.replace(old_stack, new_stack)

    old_feats = (
        "        gl_v = [gl_scores.get(mid, {}).get(s) for s in top]\n"
        "        f5_v = [f5_scores.get(mid, {}).get(s) for s in top]\n"
        "        zs_v = [zs_scores.get(mid, {}).get(s) for s in top]\n"
        "        ng_v = [ng_scores.get(mid, {}).get(s) for s in top]\n"
        '        sf_v = np.array([1.0 if (formu(s) == top1_fm and top1_fm != "") else 0.0 for s in top], dtype=np.float64)\n\n'
        "        zgl = z_arr(gl_v)\n"
        "        z5f = z_arr(f5_v)\n"
        "        zzs = z_arr(zs_v)\n"
        "        zng = z_arr(ng_v) if any(x is not None for x in ng_v) else np.zeros(n, dtype=np.float64)\n"
        "        X = np.column_stack([inv_rk, zgl, z5f, zzs, zng, sf_v])"
    )
    new_feats = (
        "        gl_v = [gl_scores.get(mid, {}).get(s) for s in top]\n"
        "        glf_v = [gl_ft_scores.get(mid, {}).get(s) for s in top]\n"
        "        icz_v = [ice_zs_scores.get(mid, {}).get(s) for s in top]\n"
        "        icf_v = [ice_ft_scores.get(mid, {}).get(s) for s in top]\n"
        "        f5_v = [f5_scores.get(mid, {}).get(s) for s in top]\n"
        "        zs_v = [zs_scores.get(mid, {}).get(s) for s in top]\n"
        "        ng_v = [ng_scores.get(mid, {}).get(s) for s in top]\n"
        '        sf_v = np.array([1.0 if (formu(s) == top1_fm and top1_fm != "") else 0.0 for s in top], dtype=np.float64)\n\n'
        "        zgl = z_arr(gl_v); zglf = z_arr(glf_v)\n"
        "        zicz = z_arr(icz_v); zicf = z_arr(icf_v)\n"
        "        z5f = z_arr(f5_v); zzs = z_arr(zs_v)\n"
        "        zng = z_arr(ng_v) if any(x is not None for x in ng_v) else np.zeros(n, dtype=np.float64)\n"
        "        X = np.column_stack([inv_rk, zgl, zglf, zicz, zicf, z5f, zzs, zng, sf_v])"
    )
    assert old_feats in h20_src, "old_feats missing"
    h20_src = h20_src.replace(old_feats, new_feats)

    old_votes = (
        "            if (zgl[best_alt] - zgl[0]) >= 1.0:\n"
        "                votes += 1\n"
        "            if np.any(zng != 0) and (zng[best_alt] - zng[0]) >= 1.0:\n"
        "                votes += 1"
    )
    new_votes = (
        "            if max(zgl[best_alt] - zgl[0], zglf[best_alt] - zglf[0]) >= 1.0:\n"
        "                votes += 1\n"
        "            if max(zicz[best_alt] - zicz[0], zicf[best_alt] - zicf[0]) >= 1.0:\n"
        "                votes += 1\n"
        "            if np.any(zng != 0) and (zng[best_alt] - zng[0]) >= 1.0:\n"
        "                votes += 1"
    )
    assert old_votes in h20_src, "old_votes missing"
    h20_src = h20_src.replace(old_votes, new_votes)
    h20_src = h20_src.replace("[H20c]", "[H20d]")

    nb["cells"][-2]["source"] = h20_src.splitlines(keepends=True)
    json.dump(nb, open(out_dir / "notebook.ipynb", "w"), indent=1)

    meta = json.load(open("kaggle/phase-h20c-0531-stacker/kernel-metadata.json"))
    meta["id"] = "nguynhucng/casmi26-h20d-0531-pillar2"
    meta["title"] = "Casmi26 H20d 0531 Pillar2"
    json.dump(meta, open(out_dir / "kernel-metadata.json", "w"), indent=1)
    print("Built kaggle/phase-h20d-0531-pillar2 cleanly!")


if __name__ == "__main__":
    main()
