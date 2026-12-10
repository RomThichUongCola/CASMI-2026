"""Build Phase D2 Kaggle Submission: 0.509 NIST-clean + Orthogonal 5-Model Stage 4 (v1+v80+sgn2+sgn35+SpecMolGNN-v1) + Exact VT."""

from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

STAGE4_D2_FN = """
def _score_stage4_sgn235_gnn(cand_df, comp_dir):
    import gc as _gc, glob as _g, os as _os, time as _t, numpy as _np, pandas as _pd, torch as _t_
    from concurrent.futures import ProcessPoolExecutor as _PPE
    t0 = _t.time()
    h2 = sorted(_g.glob('/kaggle/input/**/specgraphnet_v2_fold0.pt', recursive=True), key=len)
    h35 = sorted(_g.glob('/kaggle/input/**/specgraphnet_v35_fold0.pt', recursive=True), key=len)
    hg = sorted(_g.glob('/kaggle/input/**/specmolgnn_v1_fold0.pt', recursive=True), key=len)
    if not h2 or not h35 or not hg:
        raise FileNotFoundError(f'Missing checkpoints: v2={h2}, v35={h35}, gnn={hg}')
    dev = _t_.device('cuda' if _t_.cuda.is_available() else 'cpu')
    import sgn_v2_infer as _s2, sgn_v3_infer as _s3, specmolgnn_infer as _sg
    te = _pd.read_parquet(comp_dir / 'test.parquet', columns=['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'ionization_mode', 'collision_energy_ev'])
    _AD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989221, '[M+NH4]+': 18.033823, '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969401}
    spec_by_mol = {}
    for r in te.itertuples(index=False):
        pol = 1 if 'pos' in str(r.ionization_mode).lower() else -1
        nm = float(r.precursor_mz) - _AD.get(str(r.adduct), 1.007276 * pol)
        try:
            ce_a = _np.atleast_1d(_np.asarray(r.collision_energy_ev, float))
            ce_a = ce_a[_np.isfinite(ce_a) & (ce_a > 0)]
            ce = float(ce_a.mean()) if len(ce_a) else None
        except Exception:
            ce = None
        spec_by_mol.setdefault(str(r.molecule_id), []).append((r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz), nm, str(r.adduct), ce, str(r.ionization_mode)))

    uniq_smis = sorted(set(cand_df.index.get_level_values(1).astype(str)))
    mids = cand_df.index.get_level_values(0).astype(str).to_numpy()
    smis = cand_df.index.get_level_values(1).astype(str).to_numpy()

    def _to_ser(spec_z, mol_emb):
        sc = _np.full(len(cand_df), _np.nan, dtype=_np.float64)
        for idx, (m, s) in enumerate(zip(mids, smis)):
            sz, cz = spec_z.get(m), mol_emb.get(s)
            if sz is not None and cz is not None:
                sc[idx] = float(cz @ sz)
        return _pd.Series(sc, index=cand_df.index), len(mol_emb)

    def _run_fp_model(ckpt_path, load_fn, feat_mol_fn, max_recs, spec_fn):
        net = load_fn(ckpt_path, dev)
        mol_emb, bf, bs = {}, [], []
        with _t_.inference_mode():
            for smi in uniq_smis:
                mf = feat_mol_fn(smi)
                if mf is not None:
                    bf.append(mf); bs.append(smi)
                if len(bf) >= 512:
                    z = net.encode_molecules(_t_.from_numpy(_np.stack(bf)).to(dev)).cpu().numpy()
                    for si, zi in zip(bs, z):
                        mol_emb[si] = zi
                    bf, bs = [], []
            if bf:
                z = net.encode_molecules(_t_.from_numpy(_np.stack(bf)).to(dev)).cpu().numpy()
                for si, zi in zip(bs, z):
                    mol_emb[si] = zi
            spec_z = {mid: spec_fn(net, recs[:max_recs]) for mid, recs in spec_by_mol.items()}
        del net
        _gc.collect()
        if _t_.cuda.is_available():
            _t_.cuda.empty_cache()
        return _to_ser(spec_z, mol_emb)

    def _spec2(net, recs):
        sn = len(recs)
        mz_it = _np.zeros((1, sn, _s2.MAX_PEAKS, 2), dtype=_np.float32)
        mt = _np.zeros((1, sn, _s2.META_DIM), dtype=_np.float32)
        ad = _np.zeros((1, sn), dtype=_np.int64)
        pl = _np.zeros((1, sn), dtype=_np.int64)
        sv = _np.ones((1, sn), dtype=bool)
        for si, (mzs, its, prec, nm, add, ce, pol) in enumerate(recs):
            f = _s2.featurize_spectrum_compact(mzs, its, prec, nm, add, ce_ev=ce, polarity=pol)
            mz_it[0, si], mt[0, si], ad[0, si], pl[0, si] = f['peaks_mz_it'], f['meta'], f['adduct_id'], f['peak_len']
        tpk = _s2.expand_peaks_torch(_t_.from_numpy(mz_it).to(dev), _t_.from_numpy(mt).to(dev), _t_.from_numpy(pl).to(dev))
        return net.encode_spectra(tpk, _t_.from_numpy(mt).to(dev), _t_.from_numpy(ad).to(dev), _t_.from_numpy(pl).to(dev), _t_.from_numpy(sv).to(dev))[0].cpu().numpy()

    def _spec3(net, recs):
        sn = len(recs)
        mz = _np.zeros((1, sn, _s3.MAX_PEAKS), dtype=_np.float32)
        it = _np.zeros((1, sn, _s3.MAX_PEAKS), dtype=_np.int32)
        mt = _np.zeros((1, sn, _s3.META_DIM), dtype=_np.float32)
        ad = _np.zeros((1, sn), dtype=_np.int64)
        pl = _np.zeros((1, sn), dtype=_np.int64)
        sv = _np.ones((1, sn), dtype=bool)
        for si, (mzs, its, prec, nm, add, ce, pol) in enumerate(recs):
            f = _s3.featurize_spectrum_v3(mzs, its, prec, nm, add, ce_ev=ce, polarity=pol)
            mz[0, si], it[0, si], mt[0, si], ad[0, si], pl[0, si] = f['peaks_mz'], f['peaks_it_u16'].astype(_np.int32), f['meta'], f['adduct_id'], f['peak_len']
        tpk = _s3.expand_peaks_v3_torch(_t_.from_numpy(mz).to(dev), _t_.from_numpy(it).to(dev), _t_.from_numpy(mt).to(dev), _t_.from_numpy(pl).to(dev))
        return net.encode_spectra(tpk, _t_.from_numpy(mt).to(dev), _t_.from_numpy(ad).to(dev), _t_.from_numpy(pl).to(dev), _t_.from_numpy(sv).to(dev))[0].cpu().numpy()

    s2_ser, n2 = _run_fp_model(h2[0], _s2.load_sgn_v2, _s2.featurize_molecule_v2, 12, _spec2)
    s35_ser, n35 = _run_fp_model(h35[0], _s3.load_sgn_v3, _s3.featurize_molecule_v3, 12, _spec3)

    tg0 = _t.time()
    nw = min(4, _os.cpu_count() or 1)
    try:
        if nw > 1 and len(uniq_smis) >= 256:
            with _PPE(max_workers=nw) as _ex:
                g_feats = list(_ex.map(_sg.featurize_graph_v1, uniq_smis, chunksize=64))
        else:
            g_feats = [_sg.featurize_graph_v1(s) for s in uniq_smis]
    except Exception:
        g_feats = [_sg.featurize_graph_v1(s) for s in uniq_smis]
    net_g = _sg.load_specmolgnn_v1(hg[0], dev)
    mol_g, ba, bn, bp, bs = {}, [], [], [], []
    with _t_.inference_mode():
        for smi, gf in zip(uniq_smis, g_feats):
            if gf is not None:
                ba.append(gf[0]); bn.append(gf[1]); bp.append(gf[2]); bs.append(smi)
            if len(bs) >= 256:
                z = net_g.encode_molecules_triu(_t_.from_numpy(_np.stack(ba)).to(dev), _t_.tensor(bn, dtype=_t_.int32, device=dev), _t_.from_numpy(_np.stack(bp)).to(dev)).cpu().numpy()
                for si, zi in zip(bs, z):
                    mol_g[si] = zi
                ba, bn, bp, bs = [], [], [], []
        if bs:
            z = net_g.encode_molecules_triu(_t_.from_numpy(_np.stack(ba)).to(dev), _t_.tensor(bn, dtype=_t_.int32, device=dev), _t_.from_numpy(_np.stack(bp)).to(dev)).cpu().numpy()
            for si, zi in zip(bs, z):
                mol_g[si] = zi
        spec_g = {mid: _spec3(net_g, recs[:12]) for mid, recs in spec_by_mol.items()}
    del net_g, g_feats
    _gc.collect()
    if _t_.cuda.is_available():
        _t_.cuda.empty_cache()
    sg_ser, ng = _to_ser(spec_g, mol_g)
    print(f'[stage4-d2] scored {len(cand_df)} rows (v2={n2}, v35={n35}, gnn={ng}/{len(uniq_smis)} in {_t.time()-tg0:.1f}s) total {_t.time()-t0:.1f}s on {dev}', flush=True)
    return s2_ser, s35_ser, sg_ser
"""


def _patch_stage4_d2(nb: dict, sgn2_src: str, sgn3_src: str, gnn_src: str) -> None:
    c_idx = next(i for i, c in enumerate(nb["cells"]) if "PUB_BUNDLE = BUNDLE" in "".join(c.get("source", [])))
    c_src = "".join(nb["cells"][c_idx]["source"])
    z2 = base64.b64encode(zlib.compress(sgn2_src.encode("utf-8"), 9)).decode("ascii")
    z3 = base64.b64encode(zlib.compress(sgn3_src.encode("utf-8"), 9)).decode("ascii")
    zg = base64.b64encode(zlib.compress(gnn_src.encode("utf-8"), 9)).decode("ascii")
    header_inject = (
        "import base64 as _b64_s23g, zlib as _zl_s23g\n"
        f"(ROOT / 'sgn_v2_infer.py').write_text(_zl_s23g.decompress(_b64_s23g.b64decode({z2!r})).decode())\n"
        f"(ROOT / 'sgn_v3_infer.py').write_text(_zl_s23g.decompress(_b64_s23g.b64decode({z3!r})).decode())\n"
        f"(ROOT / 'specmolgnn_infer.py').write_text(_zl_s23g.decompress(_b64_s23g.b64decode({zg!r})).decode())\n"
        "if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))\n"
        + STAGE4_D2_FN.lstrip("\n")
    )
    old_init = "PUB_BUNDLE = BUNDLE\nOURS_BUNDLE = _swap_to_ours(PUB_BUNDLE)"
    assert old_init in c_src
    c_src = c_src.replace(old_init, header_inject + old_init)

    old_ens_0509 = (
        "        _a['neural_score'] = 0.5 * _z(_a['neural_score'].fillna(0.0)) + 0.5 * _z(_b['neural_score'].fillna(0.0))\n"
        "        _a['neural_cos'] = 0.5 * _a['neural_cos'] + 0.5 * _b['neural_cos'].fillna(0.0)\n"
        "        _a['neural_fp'] = 0.5 * _a['neural_fp'] + 0.5 * _b['neural_fp'].fillna(0.0)\n"
        "        _a['neural_std'] = 0.5 * _a['neural_std'] + 0.5 * _b['neural_std'].fillna(0.0)\n"
        "        _a['neural_ok'] = _a['neural_ok'].astype(bool) & _b['neural_ok'].fillna(False).astype(bool)\n"
        "        _a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)\n"
        "        print('ENSEMBLE neural = 0.5*z(public) + 0.5*z(ours)', flush=True)\n"
        "    BUNDLE = OURS_BUNDLE"
    )
    assert old_ens_0509 in c_src, "Missing Stage4 ensemble block in 0.509 base notebook"
    new_ens = (
        "        _s2_sc = _s35_sc = _sg_sc = None\n"
        "        try:\n"
        "            _s2_sc, _s35_sc, _sg_sc = _score_stage4_sgn235_gnn(_a, COMP)\n"
        "        except Exception as _se:\n"
        "            print('Stage4 D2 fallback:', repr(_se), flush=True)\n"
        "        if _s2_sc is not None and _s35_sc is not None and _sg_sc is not None and _s2_sc.notna().any() and _s35_sc.notna().any() and _sg_sc.notna().any():\n"
        "            _a['neural_score'] = 0.20 * _z(_a['neural_score'].fillna(0.0)) + 0.15 * _z(_b['neural_score'].fillna(0.0)) + 0.30 * _z(_s2_sc.fillna(_s2_sc.median())) + 0.20 * _z(_s35_sc.fillna(_s35_sc.median())) + 0.15 * _z(_sg_sc.fillna(_sg_sc.median()))\n"
        "            print('ENSEMBLE neural = 0.20*z(v1) + 0.15*z(v80) + 0.30*z(sgn_v2_cos) + 0.20*z(sgn_v35_cos) + 0.15*z(specmolgnn_v1)', flush=True)\n"
        "        else:\n"
        "            _a['neural_score'] = 0.5 * _z(_a['neural_score'].fillna(0.0)) + 0.5 * _z(_b['neural_score'].fillna(0.0))\n"
        "            print('ENSEMBLE neural = 0.5*z(public) + 0.5*z(ours)', flush=True)\n"
        "        _a['neural_cos'] = 0.5 * _a['neural_cos'] + 0.5 * _b['neural_cos'].fillna(0.0)\n"
        "        _a['neural_fp'] = 0.5 * _a['neural_fp'] + 0.5 * _b['neural_fp'].fillna(0.0)\n"
        "        _a['neural_std'] = 0.5 * _a['neural_std'] + 0.5 * _b['neural_std'].fillna(0.0)\n"
        "        _a['neural_ok'] = _a['neural_ok'].astype(bool) & _b['neural_ok'].fillna(False).astype(bool)\n"
        "        _a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)\n"
        "    BUNDLE = OURS_BUNDLE"
    )
    c_src = c_src.replace(old_ens_0509, new_ens)
    nb["cells"][c_idx]["source"] = [line + "\n" for line in c_src.splitlines()]
    nb["cells"][c_idx]["source"][-1] = nb["cells"][c_idx]["source"][-1].rstrip("\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="kaggle")
    args = ap.parse_args()

    sgn2_src = Path("src/casmi/sgn_v2_infer.py").read_text(encoding="utf-8")
    sgn3_src = Path("src/casmi/sgn_v3_infer.py").read_text(encoding="utf-8")
    gnn_src = Path("src/casmi/specmolgnn_infer.py").read_text(encoding="utf-8")
    base_dir = Path("kaggle/submit-0509-nistclean")
    base_nb_name = "enveda-casmi-virtual-np-e180x-1-1-lb-0-509.ipynb"
    out_dir = Path(args.out_root) / "submit-d2-stage4-sgn235-gnn"
    slug = "nguynhucng/casmi26-d2-stage4-sgn235-gnn"
    title = "CASMI26 D2 Stage4 SGN235 GNN"
    nb_name = "casmi26-d2-stage4-sgn235-gnn.ipynb"
    dataset_sources = (
        "nguynhucng/casmi26-specgraphnet-v2",
        "nguynhucng/casmi26-specgraphnet-v35-ckpt",
        "nguynhucng/casmi26-specmolgnn-v1-ckpt",
    )

    nb = json.loads((base_dir / base_nb_name).read_text(encoding="utf-8"))
    meta = json.loads((base_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    if "Figure:" in "".join(nb["cells"][0].get("source", [])):
        nb["cells"][0]["source"] = ["# figure stripped for 1 MiB notebook size limit\n"]
    _patch_stage4_d2(nb, sgn2_src, sgn3_src, gnn_src)
    for i, c in enumerate(nb["cells"]):
        if c.get("cell_type") == "code":
            c["outputs"] = []
            c["execution_count"] = None
            compile("".join(c["source"]), f"{slug}_cell_{i}", "exec")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / nb_name
    nb_bytes = json.dumps(nb, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert len(nb_bytes) < 1_048_576, f"{out_nb} too large: {len(nb_bytes):,} B"
    out_nb.write_bytes(nb_bytes)
    meta.pop("id_no", None)
    meta["id"] = slug
    meta["title"] = title
    meta["code_file"] = nb_name
    meta["is_private"] = True
    meta["enable_gpu"] = True
    meta["enable_internet"] = False
    meta["machine_shape"] = "NvidiaTeslaT4"
    for ds in dataset_sources:
        if ds not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds)
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"[phase-d2] {out_nb} ({len(nb_bytes):,} B < 1 MiB) | Exact VT | datasets={dataset_sources}", flush=True)


if __name__ == "__main__":
    main()
