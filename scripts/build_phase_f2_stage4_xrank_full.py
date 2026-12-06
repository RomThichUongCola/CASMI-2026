"""Build Phase F2 Clean Kaggle Submission:
  0.509 Exact NIST-Clean + Stage-4 Cell 9 Gentle Gated Blend (`20% SpecCrossRanker-v1-full`, `refit_full=True`)
  reading denoised `effective_query_spectra.parquet` BEFORE all 14 downstream stages (APEX/NPX/E180X/UNIQ/VT).

Fixes EVERY root cause of Phase E1 (0.498) and Phase F1 (0.347):
  1. Uses `speccrossranker_v1_full.pt` (`100% refit_full`, 0% Class-1 blind spot, `0.7730` on real timsTOF!).
  2. Runs in Stage 4 Cell 9 BEFORE Consensus / Physical / Mass / NNET / APEX / P5 / FR / APRIOR / UNIQ / NPX / E180X / VT.
  3. Reads denoised `effective_query_spectra.parquet` (fallback `test.parquet`), avoiding raw timsTOF 3,259-peak noise!
  4. Conservative Class-2/3 dose (`lib < 0.78`): `0.40*z(v1) + 0.40*z(v80) + 0.20*z(xrank_full)`; `lib >= 0.78`: exact `0.50*z(v1) + 0.50*z(v80)`.
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

RUNNER_F2_SRC = r'''"""Subprocess GPU-isolated Stage-4 Phase F2 scorer (`speccrossranker_v1_full.pt`, denoised spectra)."""
from __future__ import annotations

import gc
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_AD = {
    '[M+H]+': 1.007276466, '[M-H]-': -1.007276466, '[M+Na]+': 22.989220701,
    '[M+NH4]+': 18.033823154, '[M+K]+': 38.963158100, '[M+CH2O2-H]-': 44.998201246,
    '[M+Cl]-': 34.969401260, '[M-H2O+H]+': -17.003288233, '[M-2H2O+H]+': -35.013852932,
    '[M+C2H4O2-H]-': 59.013851310, '[M+CH3COO]-': 59.013851310,
}


def _feat_v3_gnn_worker(smi: str):
    import sgn_v3_infer as _s3, specmolgnn_infer as _sg
    return _s3.featurize_molecule_v3(smi), _sg.featurize_graph_v1(smi)


def _load_specs(eff_pq: Path, comp_dir: Path, target_mids: set[str]):
    import pyarrow.parquet as pq
    import sgn_v3_infer as _s3

    src_pq = eff_pq if eff_pq.is_file() else (comp_dir / 'test.parquet')
    pf = pq.ParquetFile(src_pq)
    want = ['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'ionization_mode', 'collision_energy_ev']
    avail = [c for c in want if c in pf.schema_arrow.names]
    te = pd.read_parquet(src_pq, columns=avail)
    te['molecule_id'] = te['molecule_id'].astype(str)
    te = te[te['molecule_id'].isin(target_mids)]
    spec_by_mol: dict[str, list] = {}
    for r in te.itertuples(index=False):
        add = str(getattr(r, 'adduct', '[M+H]+'))
        pol_s = str(getattr(r, 'ionization_mode', 'positive'))
        pol = 1 if 'pos' in pol_s.lower() else -1
        add_c = _s3.ADDUCT_ALIASES.get(add, add)
        nm = float(r.precursor_mz) - _AD.get(add_c, 1.007276 * pol)
        try:
            ce_a = np.atleast_1d(np.asarray(getattr(r, 'collision_energy_ev', None), float))
            ce_a = ce_a[np.isfinite(ce_a) & (ce_a > 0)]
            ce = float(ce_a.mean()) if len(ce_a) else None
        except Exception:
            ce = None
        spec_by_mol.setdefault(str(r.molecule_id), []).append(
            (r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz), nm, add, ce, pol_s)
        )
    print(f'[stage4-f2] Loaded spectra from {src_pq.name} for {len(spec_by_mol)}/{len(target_mids)} target mols', flush=True)
    return spec_by_mol


def _build_spec3_tensors(recs, dev):
    import sgn_v3_infer as _s3
    sn = len(recs)
    mz = np.zeros((1, sn, _s3.MAX_PEAKS), dtype=np.float32)
    it = np.zeros((1, sn, _s3.MAX_PEAKS), dtype=np.int32)
    mt = np.zeros((1, sn, _s3.META_DIM), dtype=np.float32)
    ad = np.zeros((1, sn), dtype=np.int64)
    pl = np.zeros((1, sn), dtype=np.int64)
    sv = np.ones((1, sn), dtype=bool)
    for si, (mzs, its, prec, nm, add, ce, pol) in enumerate(recs):
        f = _s3.featurize_spectrum_v3(mzs, its, prec, nm, add, ce_ev=ce, polarity=pol)
        mz[0, si], it[0, si], mt[0, si], ad[0, si], pl[0, si] = f['peaks_mz'], f['peaks_it_u16'].astype(np.int32), f['meta'], f['adduct_id'], f['peak_len']
    t_mt, t_ad, t_pl, t_sv = torch.from_numpy(mt).to(dev), torch.from_numpy(ad).to(dev), torch.from_numpy(pl).to(dev), torch.from_numpy(sv).to(dev)
    tpk = _s3.expand_peaks_v3_torch(torch.from_numpy(mz).to(dev), torch.from_numpy(it).to(dev), t_mt, t_pl)
    return tpk, t_mt, t_ad, t_pl, t_sv


def main() -> None:
    in_pq = Path(sys.argv[1])
    eff_pq = Path(sys.argv[2])
    comp_dir = Path(sys.argv[3])
    out_pq = Path(sys.argv[4])
    lib_gate = float(sys.argv[5])
    ckpt_name = sys.argv[6]
    search_root = sys.argv[7] if len(sys.argv) > 7 else '/kaggle/input'

    t0 = time.time()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df = pd.read_parquet(in_pq, columns=['molecule_id', 'smiles', 'library_max'])
    df['molecule_id'] = df['molecule_id'].astype(str)
    df['smiles'] = df['smiles'].astype(str)

    mol_lib = df.groupby('molecule_id', sort=False)['library_max'].max()
    target_mids = set(mol_lib[mol_lib < lib_gate].index.astype(str))
    sub_mask = df['molecule_id'].isin(target_mids).to_numpy()
    out = pd.DataFrame({'molecule_id': df['molecule_id'], 'smiles': df['smiles'], 'is_target': sub_mask, 'xrank': np.nan})

    if not target_mids or not sub_mask.any():
        print(f'[stage4-f2] 0 mols < {lib_gate}, keeping exact v1+v80', flush=True)
        out.to_parquet(out_pq, index=False)
        return

    hits = sorted(glob.glob(f'{search_root}/**/{ckpt_name}', recursive=True), key=len)
    assert hits, f'Missing {ckpt_name} under {search_root}'

    sub_df = df.loc[sub_mask]
    uniq_smis = sorted(set(sub_df['smiles'].tolist()))
    spec_by_mol = _load_specs(eff_pq, comp_dir, target_mids)
    sub_mids = sub_df['molecule_id'].to_numpy()
    sub_smis = sub_df['smiles'].to_numpy()

    tf0 = time.time()
    nw = min(4, os.cpu_count() or 1)
    try:
        if nw > 1 and len(uniq_smis) >= 128:
            with ProcessPoolExecutor(max_workers=nw) as ex:
                feats = list(ex.map(_feat_v3_gnn_worker, uniq_smis, chunksize=64))
        else:
            feats = [_feat_v3_gnn_worker(s) for s in uniq_smis]
    except Exception:
        feats = [_feat_v3_gnn_worker(s) for s in uniq_smis]
    print(f'[stage4-f2] Featurized {len(uniq_smis)} uniq SMILES ({len(target_mids)}/{len(mol_lib)} mols) in {time.time()-tf0:.1f}s', flush=True)

    import speccrossranker_infer as _sx
    net_x = _sx.load_speccrossranker_v1(hits[0], dev)
    valid_x_smis, x_mf, x_a, x_n, x_p = [], [], [], [], []
    for smi, (mf3, gf) in zip(uniq_smis, feats):
        if mf3 is not None and gf is not None:
            valid_x_smis.append(smi); x_mf.append(mf3); x_a.append(gf[0]); x_n.append(gf[1]); x_p.append(gf[2])
    x_id = {s: i for i, s in enumerate(valid_x_smis)}

    with torch.inference_mode():
        zx_l, cs_l = [], []
        for st in range(0, len(valid_x_smis), 256):
            ed = min(st + 256, len(valid_x_smis))
            zm, cs = net_x.encode_molecules(
                torch.from_numpy(np.stack(x_mf[st:ed])).to(dev),
                torch.from_numpy(np.stack(x_a[st:ed])).to(dev),
                torch.tensor(x_n[st:ed], dtype=torch.int32, device=dev),
                torch.from_numpy(np.stack(x_p[st:ed])).to(dev),
            )
            zx_l.append(zm.cpu()); cs_l.append(cs.cpu())
        cand_zx = torch.cat(zx_l, dim=0) if zx_l else torch.zeros((0, 512))
        cand_cs = torch.cat(cs_l, dim=0) if cs_l else torch.zeros((0, 16, 128))

        sc_x_sub = np.full(len(sub_df), np.nan, dtype=np.float64)
        mol_rows: dict[str, list[int]] = {}
        for ridx, m in enumerate(sub_mids):
            mol_rows.setdefault(m, []).append(ridx)
        for m, ridxs in mol_rows.items():
            recs = spec_by_mol.get(m)
            if not recs:
                continue
            tpk, t_mt, t_ad, t_pl, t_sv = _build_spec3_tensors(recs[:12], dev)
            zs, qs = net_x.encode_spectra(tpk, t_mt, t_ad, t_pl, t_sv)
            valid_pos, cidx = [], []
            for ridx in ridxs:
                cid = x_id.get(sub_smis[ridx])
                if cid is not None:
                    valid_pos.append(ridx); cidx.append(cid)
            if cidx:
                ci_t = torch.tensor(cidx, dtype=torch.long)
                scores_m = net_x.pair_head.score_query_candidates(
                    qs[0], cand_cs[ci_t].to(dev), zs[0], cand_zx[ci_t].to(dev), chunk_size=1024
                ).cpu().numpy()
                for ridx, val in zip(valid_pos, scores_m):
                    sc_x_sub[ridx] = float(val)

    out.loc[sub_mask, 'xrank'] = sc_x_sub
    out.to_parquet(out_pq, index=False)
    del net_x, cand_zx, cand_cs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f'[stage4-f2] DONE ckpt={ckpt_name} {len(target_mids)}/{len(mol_lib)} mols ({int(sub_mask.sum())} rows) in {time.time()-t0:.1f}s on {dev}', flush=True)


if __name__ == '__main__':
    main()
'''


def _patch_cell9_f2(nb: dict, lib_gate: float, w_x: float, ckpt_name: str, files_to_embed: dict[str, str]) -> None:
    c_idx = next(i for i, c in enumerate(nb["cells"]) if "PUB_BUNDLE = BUNDLE" in "".join(c.get("source", [])))
    c_src = "".join(nb["cells"][c_idx]["source"])

    lines = ["import base64 as _b64_f2, zlib as _zl_f2"]
    for fname, content in files_to_embed.items():
        z = base64.b64encode(zlib.compress(content.encode("utf-8"), 9)).decode("ascii")
        lines.append(f"(ROOT / {fname!r}).write_text(_zl_f2.decompress(_b64_f2.b64decode({z!r})).decode())")
    header_inject = "\n".join(lines) + "\n"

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
    assert old_ens_0509 in c_src
    w_base = (1.0 - w_x) * 0.5
    new_ens = (
        "        _za = _z(_a['neural_score'].fillna(0.0))\n"
        "        _zb = _z(_b['neural_score'].fillna(0.0))\n"
        "        _base_ens = 0.5 * _za + 0.5 * _zb\n"
        "        _f2_done = False\n"
        "        try:\n"
        "            import subprocess as _sp_f2, os as _os_f2\n"
        "            _env_f2 = dict(_os_f2.environ); _env_f2['PYTHONPATH'] = str(ROOT) + (':' + _env_f2['PYTHONPATH'] if _env_f2.get('PYTHONPATH') else '')\n"
        "            _f2_out = ROOT / 'phase_f2_scores.parquet'\n"
        f"            _rc_f2 = _sp_f2.run([sys.executable, str(ROOT / 'stage4_f2_runner.py'), str(ROOT / 'neural_public.parquet'), str(ROOT / 'effective_query_spectra.parquet'), str(COMP), str(_f2_out), {str(lib_gate)!r}, {ckpt_name!r}], env=_env_f2, check=False)\n"
        "            if _rc_f2.returncode == 0 and _f2_out.is_file():\n"
        "                _f2 = _pd.read_parquet(_f2_out).set_index(['molecule_id', 'smiles']).reindex(_a.index)\n"
        "                if _f2['xrank'].notna().any() and _f2['is_target'].fillna(False).any():\n"
        f"                    _ens_t = {w_base:.4f} * _za + {w_base:.4f} * _zb + {w_x:.4f} * _z(_f2['xrank'].fillna(_f2['xrank'].median()))\n"
        "                    _mask_t = _f2['is_target'].fillna(False).astype(bool) & _f2['xrank'].notna()\n"
        "                    _a['neural_score'] = _base_ens.where(~_mask_t, _ens_t)\n"
        "                    _f2_done = True\n"
        f"                    print('ENSEMBLE Phase F2 (lib<{lib_gate}): {w_base:.2f}v1+{w_base:.2f}v80+{w_x:.2f}xrank_full | target_rows=', int(_mask_t.sum()), '/', len(_a), flush=True)\n"
        "        except Exception as _se:\n"
        "            print('Stage4 Phase F2 fallback:', repr(_se), flush=True)\n"
        "        if not _f2_done:\n"
        "            _a['neural_score'] = _base_ens\n"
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


def run_local_e2e(ckpt_path: Path, lib_gate: float) -> None:
    import pandas as pd
    tmp = Path(tempfile.mkdtemp(prefix="phase_f2_e2e_"))
    try:
        for fn, src in (
            ("sgn_v3_infer.py", Path("src/casmi/sgn_v3_infer.py")),
            ("specmolgnn_infer.py", Path("src/casmi/specmolgnn_infer.py")),
            ("speccrossranker_infer.py", Path("src/casmi/speccrossranker_infer.py")),
        ):
            shutil.copy2(src, tmp / fn)
        (tmp / "stage4_f2_runner.py").write_text(RUNNER_F2_SRC, encoding="utf-8")
        cdir = tmp / "fake_input" / "xrank"
        cdir.mkdir(parents=True)
        shutil.copy2(ckpt_path, cdir / ckpt_path.name)

        tdf = pd.read_parquet("data/raw/test.parquet", columns=["molecule_id"]).drop_duplicates().head(4)
        mids = tdf["molecule_id"].astype(str).tolist()
        smis = ["COc1ccc(C(=O)O)cc1", "COc1cccc(C(=O)O)c1", "CC(=O)Oc1ccccc1"]
        rows = [{"molecule_id": m, "smiles": s, "library_max": 0.90 if i < 2 else 0.30} for i, m in enumerate(mids) for s in smis]
        in_pq, out_pq = tmp / "neural_public.parquet", tmp / "phase_f2_scores.parquet"
        pd.DataFrame(rows).to_parquet(in_pq, index=False)

        env = dict(**__import__("os").environ)
        env["PYTHONPATH"] = str(tmp)
        res = subprocess.run(
            [sys.executable, str(tmp / "stage4_f2_runner.py"), str(in_pq), str(tmp / "missing_eff.parquet"), "data/raw", str(out_pq), str(lib_gate), ckpt_path.name, str(tmp / "fake_input")],
            env=env, capture_output=True, text=True, check=False,
        )
        print(res.stdout, flush=True)
        if res.returncode != 0:
            print(res.stderr, flush=True)
            raise RuntimeError(f"Phase F2 E2E failed rc={res.returncode}")
        odf = pd.read_parquet(out_pq)
        assert odf["is_target"].sum() == 6 and odf["xrank"].notna().sum() == 6
        assert odf.loc[~odf["is_target"], "xrank"].isna().all(), "Class-1 rows must remain NaN/untouched!"
        print("PHASE_F2_SUBPROCESS_E2E_PASSED", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="kaggle/submit-f2-stage4-xrank-full-20pct")
    ap.add_argument("--slug", default="nguynhucng/casmi26-f2-stage4-xrank-full-20pct")
    ap.add_argument("--title", default="CASMI26 F2 Stage4 XRank Full 20pct")
    ap.add_argument("--nb-name", default="casmi26-f2-stage4-xrank-full-20pct.ipynb")
    ap.add_argument("--ckpt-ds", default="nguynhucng/casmi26-speccrossranker-v1-full-ckpt")
    ap.add_argument("--ckpt-name", default="speccrossranker_v1_full.pt")
    ap.add_argument("--lib-gate", type=float, default=0.78)
    ap.add_argument("--w-x", type=float, default=0.20)
    ap.add_argument("--e2e-ckpt", default="")
    args = ap.parse_args()

    base_dir = Path("kaggle/submit-0509-nistclean")
    nb = json.loads((base_dir / "enveda-casmi-virtual-np-e180x-1-1-lb-0-509.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((base_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    if "Figure:" in "".join(nb["cells"][0].get("source", [])):
        nb["cells"][0]["source"] = ["# figure stripped for 1 MiB notebook size limit\n"]

    files_to_embed = {
        "sgn_v3_infer.py": Path("src/casmi/sgn_v3_infer.py").read_text(encoding="utf-8"),
        "specmolgnn_infer.py": Path("src/casmi/specmolgnn_infer.py").read_text(encoding="utf-8"),
        "speccrossranker_infer.py": Path("src/casmi/speccrossranker_infer.py").read_text(encoding="utf-8"),
        "stage4_f2_runner.py": RUNNER_F2_SRC,
    }
    _patch_cell9_f2(nb, args.lib_gate, args.w_x, args.ckpt_name, files_to_embed)
    for i, c in enumerate(nb["cells"]):
        if c.get("cell_type") == "code":
            c["outputs"] = []; c["execution_count"] = None
            compile("".join(c["source"]), f"{args.slug}_cell_{i}", "exec")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / args.nb_name
    nb_bytes = json.dumps(nb, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert len(nb_bytes) < 1_048_576, f"{out_nb} too large: {len(nb_bytes):,} B"
    out_nb.write_bytes(nb_bytes)

    meta.pop("id_no", None)
    meta["id"] = args.slug
    meta["title"] = args.title
    meta["code_file"] = args.nb_name
    meta["is_private"] = True
    ds = list(meta.get("dataset_sources", []))
    if args.ckpt_ds not in ds:
        ds.append(args.ckpt_ds)
    meta["dataset_sources"] = ds
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"[build-phase-f2] Built {out_nb} ({len(nb_bytes):,} B) | w_x={args.w_x} | ds={args.ckpt_ds}", flush=True)

    if args.e2e_ckpt:
        run_local_e2e(Path(args.e2e_ckpt), args.lib_gate)


if __name__ == "__main__":
    main()
