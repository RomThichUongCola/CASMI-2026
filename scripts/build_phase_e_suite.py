"""Build Phase E 2-Arm Class-Aware Gated Kaggle Submissions (100% NIST-clean, Exact VT, Subprocess GPU-isolated).

Root-cause lesson from Phase B2 (0.489), D1 (0.487), D2 (0.483):
  - `v1` and `v80` are both `refit_full=True` on 100% of `train.parquet` -> dominate Class 1 (`library_max >= 0.78`).
  - Replacing `v1+v80` on Class 1 with `fold0`-only (80% train) models creates a correlated 20% Class-1 blind spot.
  - On Class 2 & Class 3 (`library_max < 0.78`, unseen natural products & novel scaffolds), `SpecCrossRanker-v1`
    alone scores 0.68760 on unseen OOD Bench A (+0.10 over v1/v80), and the 6-model orthogonal ensemble hits
    0.70271 / 0.75098 / 0.78363 (+0.0203 over C1, +0.097 over v1+v80).

Arms:
  - Arm E1 (`nguynhucng/casmi26-e1-gated-xrank`):
      library_max >= 0.78 -> exact 0.50*z(v1) + 0.50*z(v80)  (0% Class-1 risk)
      library_max <  0.78 -> 0.30*z(v1) + 0.30*z(v80) + 0.40*z(SpecCrossRanker-v1)
  - Arm E2 (`nguynhucng/casmi26-e2-gated-6model`):
      library_max >= 0.78 -> exact 0.50*z(v1) + 0.50*z(v80)  (0% Class-1 risk)
      library_max <  0.78 -> 0.15*z(v1) + 0.15*z(v80) + 0.25*z(sgn_v2) + 0.15*z(sgn_v35) + 0.10*z(specmolgnn_v1) + 0.20*z(SpecCrossRanker-v1)

Both arms execute Stage 4 extra scorers in an isolated child subprocess so 100% of CUDA VRAM is released
before downstream stages (OUTSIDERS, P5TAIL, FR3-25, VT).
"""

from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

RUNNER_SRC = r'''"""Subprocess GPU-isolated Stage 4 Phase E scorer (only scores library_max < gate molecules)."""
from __future__ import annotations
import gc, glob, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch

_AD = {
    '[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989221,
    '[M+NH4]+': 18.033823, '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969401,
}


def _feat_v3_gnn_worker(smi: str):
    import sgn_v3_infer as _s3, specmolgnn_infer as _sg
    return _s3.featurize_molecule_v3(smi), _sg.featurize_graph_v1(smi)


def _feat_all_worker(smi: str):
    import sgn_v2_infer as _s2, sgn_v3_infer as _s3, specmolgnn_infer as _sg
    return _s2.featurize_molecule_v2(smi), _s3.featurize_molecule_v3(smi), _sg.featurize_graph_v1(smi)


def _load_specs(comp_dir: Path, target_mids: set[str]):
    te = pd.read_parquet(
        comp_dir / 'test.parquet',
        columns=['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'ionization_mode', 'collision_energy_ev'],
    )
    te['molecule_id'] = te['molecule_id'].astype(str)
    te = te[te['molecule_id'].isin(target_mids)]
    spec_by_mol: dict[str, list] = {}
    for r in te.itertuples(index=False):
        pol = 1 if 'pos' in str(r.ionization_mode).lower() else -1
        nm = float(r.precursor_mz) - _AD.get(str(r.adduct), 1.007276 * pol)
        try:
            ce_a = np.atleast_1d(np.asarray(r.collision_energy_ev, float))
            ce_a = ce_a[np.isfinite(ce_a) & (ce_a > 0)]
            ce = float(ce_a.mean()) if len(ce_a) else None
        except Exception:
            ce = None
        spec_by_mol.setdefault(str(r.molecule_id), []).append(
            (r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz), nm, str(r.adduct), ce, str(r.ionization_mode))
        )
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
    t_mt = torch.from_numpy(mt).to(dev)
    t_ad = torch.from_numpy(ad).to(dev)
    t_pl = torch.from_numpy(pl).to(dev)
    t_sv = torch.from_numpy(sv).to(dev)
    tpk = _s3.expand_peaks_v3_torch(torch.from_numpy(mz).to(dev), torch.from_numpy(it).to(dev), t_mt, t_pl)
    return tpk, t_mt, t_ad, t_pl, t_sv


def main() -> None:
    mode = sys.argv[1]       # 'e1' or 'e2'
    in_pq = Path(sys.argv[2])
    comp_dir = Path(sys.argv[3])
    out_pq = Path(sys.argv[4])
    lib_gate = float(sys.argv[5])
    search_root = sys.argv[6] if len(sys.argv) > 6 else '/kaggle/input'

    t0 = time.time()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df = pd.read_parquet(in_pq, columns=['molecule_id', 'smiles', 'library_max'])
    df['molecule_id'] = df['molecule_id'].astype(str)
    df['smiles'] = df['smiles'].astype(str)

    mol_lib = df.groupby('molecule_id', sort=False)['library_max'].max()
    target_mids = set(mol_lib[mol_lib < lib_gate].index.astype(str))
    sub_mask = df['molecule_id'].isin(target_mids).to_numpy()
    out = pd.DataFrame({'molecule_id': df['molecule_id'], 'smiles': df['smiles'], 'is_target': sub_mask})
    for col in ('xrank', 'sgn2', 'sgn35', 'gnn'):
        out[col] = np.nan

    if not target_mids or not sub_mask.any():
        print(f'[stage4-{mode}] 0 molecules below library_max<{lib_gate} (total={len(mol_lib)}), keeping exact v1+v80', flush=True)
        out.to_parquet(out_pq, index=False)
        return

    sub_df = df.loc[sub_mask]
    uniq_smis = sorted(set(sub_df['smiles'].tolist()))
    spec_by_mol = _load_specs(comp_dir, target_mids)
    sub_mids = sub_df['molecule_id'].to_numpy()
    sub_smis = sub_df['smiles'].to_numpy()

    def _find_ckpt(fname: str) -> str:
        hits = sorted(glob.glob(f'{search_root}/**/{fname}', recursive=True), key=len)
        if not hits:
            raise FileNotFoundError(f'Missing {fname} under {search_root}')
        return hits[0]

    hx = _find_ckpt('speccrossranker_v1_fold0.pt')
    if mode == 'e2':
        h2 = _find_ckpt('specgraphnet_v2_fold0.pt')
        h35 = _find_ckpt('specgraphnet_v35_fold0.pt')
        hg = _find_ckpt('specmolgnn_v1_fold0.pt')

    tf0 = time.time()
    nw = min(4, os.cpu_count() or 1)
    worker = _feat_all_worker if mode == 'e2' else _feat_v3_gnn_worker
    try:
        if nw > 1 and len(uniq_smis) >= 128:
            with ProcessPoolExecutor(max_workers=nw) as ex:
                feats = list(ex.map(worker, uniq_smis, chunksize=64))
        else:
            feats = [worker(s) for s in uniq_smis]
    except Exception:
        feats = [worker(s) for s in uniq_smis]
    print(f'[stage4-{mode}] featurized {len(uniq_smis)} uniq SMILES ({len(target_mids)}/{len(mol_lib)} mols < {lib_gate}) in {time.time()-tf0:.1f}s', flush=True)

    smi_to_i = {s: i for i, s in enumerate(uniq_smis)}

    # 1. SpecCrossRanker-v1 (runs in both E1 and E2)
    import speccrossranker_infer as _sx
    net_x = _sx.load_speccrossranker_v1(hx, dev)
    valid_x_smis, x_mf, x_a, x_n, x_p = [], [], [], [], []
    for smi, ft in zip(uniq_smis, feats):
        mf3, gf = (ft[1], ft[2]) if mode == 'e2' else (ft[0], ft[1])
        if mf3 is not None and gf is not None:
            valid_x_smis.append(smi)
            x_mf.append(mf3); x_a.append(gf[0]); x_n.append(gf[1]); x_p.append(gf[2])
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
            zx_l.append(zm.cpu())
            cs_l.append(cs.cpu())
        cand_zx = torch.cat(zx_l, dim=0) if zx_l else torch.zeros((0, 512))
        cand_cs = torch.cat(cs_l, dim=0) if cs_l else torch.zeros((0, 16, 128))

        # Group target rows by molecule_id so pair_head scores each query's candidates in one GPU call!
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
    del net_x, cand_zx, cand_cs, x_mf, x_a, x_n, x_p
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if mode == 'e2':
        import sgn_v2_infer as _s2, sgn_v3_infer as _s3, specmolgnn_infer as _sg

        def _dot_to_sub(spec_z, mol_emb):
            arr = np.full(len(sub_df), np.nan, dtype=np.float64)
            for idx, (m, s) in enumerate(zip(sub_mids, sub_smis)):
                sz, cz = spec_z.get(m), mol_emb.get(s)
                if sz is not None and cz is not None:
                    arr[idx] = float(cz @ sz)
            return arr

        # 2. SGN-v2
        net2 = _s2.load_sgn_v2(h2, dev)
        mol2, bf, bs = {}, [], []
        with torch.inference_mode():
            for smi, ft in zip(uniq_smis, feats):
                if ft[0] is not None:
                    bf.append(ft[0]); bs.append(smi)
                if len(bf) >= 512:
                    z = net2.encode_molecules(torch.from_numpy(np.stack(bf)).to(dev)).cpu().numpy()
                    for si, zi in zip(bs, z): mol2[si] = zi
                    bf, bs = [], []
            if bf:
                z = net2.encode_molecules(torch.from_numpy(np.stack(bf)).to(dev)).cpu().numpy()
                for si, zi in zip(bs, z): mol2[si] = zi
            sp2 = {}
            for m, recs in spec_by_mol.items():
                r12 = recs[:12]; sn = len(r12)
                mz_it = np.zeros((1, sn, _s2.MAX_PEAKS, 2), dtype=np.float32)
                mt = np.zeros((1, sn, _s2.META_DIM), dtype=np.float32)
                ad = np.zeros((1, sn), dtype=np.int64); pl = np.zeros((1, sn), dtype=np.int64)
                sv = np.ones((1, sn), dtype=bool)
                for si, (mzs, its, prec, nm, add, ce, pol) in enumerate(r12):
                    f = _s2.featurize_spectrum_compact(mzs, its, prec, nm, add, ce_ev=ce, polarity=pol)
                    mz_it[0, si], mt[0, si], ad[0, si], pl[0, si] = f['peaks_mz_it'], f['meta'], f['adduct_id'], f['peak_len']
                tpk = _s2.expand_peaks_torch(torch.from_numpy(mz_it).to(dev), torch.from_numpy(mt).to(dev), torch.from_numpy(pl).to(dev))
                sp2[m] = net2.encode_spectra(tpk, torch.from_numpy(mt).to(dev), torch.from_numpy(ad).to(dev), torch.from_numpy(pl).to(dev), torch.from_numpy(sv).to(dev))[0].cpu().numpy()
        out.loc[sub_mask, 'sgn2'] = _dot_to_sub(sp2, mol2)
        del net2, mol2, sp2; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

        # 3. SGN-v3.5
        net35 = _s3.load_sgn_v3(h35, dev)
        mol35, bf, bs = {}, [], []
        with torch.inference_mode():
            for smi, ft in zip(uniq_smis, feats):
                if ft[1] is not None:
                    bf.append(ft[1]); bs.append(smi)
                if len(bf) >= 512:
                    z = net35.encode_molecules(torch.from_numpy(np.stack(bf)).to(dev)).cpu().numpy()
                    for si, zi in zip(bs, z): mol35[si] = zi
                    bf, bs = [], []
            if bf:
                z = net35.encode_molecules(torch.from_numpy(np.stack(bf)).to(dev)).cpu().numpy()
                for si, zi in zip(bs, z): mol35[si] = zi
            sp35 = {}
            for m, recs in spec_by_mol.items():
                tpk, t_mt, t_ad, t_pl, t_sv = _build_spec3_tensors(recs[:12], dev)
                sp35[m] = net35.encode_spectra(tpk, t_mt, t_ad, t_pl, t_sv)[0].cpu().numpy()
        out.loc[sub_mask, 'sgn35'] = _dot_to_sub(sp35, mol35)
        del net35, mol35, sp35; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

        # 4. SpecMolGNN-v1
        netg = _sg.load_specmolgnn_v1(hg, dev)
        molg, ba, bn, bp, bs = {}, [], [], [], []
        with torch.inference_mode():
            for smi, ft in zip(uniq_smis, feats):
                gf = ft[2]
                if gf is not None:
                    ba.append(gf[0]); bn.append(gf[1]); bp.append(gf[2]); bs.append(smi)
                if len(bs) >= 256:
                    z = netg.encode_molecules_triu(torch.from_numpy(np.stack(ba)).to(dev), torch.tensor(bn, dtype=torch.int32, device=dev), torch.from_numpy(np.stack(bp)).to(dev)).cpu().numpy()
                    for si, zi in zip(bs, z): molg[si] = zi
                    ba, bn, bp, bs = [], [], [], []
            if bs:
                z = netg.encode_molecules_triu(torch.from_numpy(np.stack(ba)).to(dev), torch.tensor(bn, dtype=torch.int32, device=dev), torch.from_numpy(np.stack(bp)).to(dev)).cpu().numpy()
                for si, zi in zip(bs, z): molg[si] = zi
            spg = {}
            for m, recs in spec_by_mol.items():
                tpk, t_mt, t_ad, t_pl, t_sv = _build_spec3_tensors(recs[:12], dev)
                spg[m] = netg.encode_spectra(tpk, t_mt, t_ad, t_pl, t_sv)[0].cpu().numpy()
        out.loc[sub_mask, 'gnn'] = _dot_to_sub(spg, molg)
        del netg, molg, spg; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    out.to_parquet(out_pq, index=False)
    print(f'[stage4-{mode}] DONE {len(target_mids)}/{len(mol_lib)} target mols ({int(sub_mask.sum())} rows) in {time.time()-t0:.1f}s on {dev}', flush=True)


if __name__ == '__main__':
    main()
'''


def _patch_cell9_phase_e(
    nb: dict,
    mode: str,
    lib_gate: float,
    files_to_embed: dict[str, str],
) -> None:
    c_idx = next(i for i, c in enumerate(nb["cells"]) if "PUB_BUNDLE = BUNDLE" in "".join(c.get("source", [])))
    c_src = "".join(nb["cells"][c_idx]["source"])

    lines = ["import base64 as _b64_pe, zlib as _zl_pe"]
    for fname, content in files_to_embed.items():
        z = base64.b64encode(zlib.compress(content.encode("utf-8"), 9)).decode("ascii")
        lines.append(f"(ROOT / {fname!r}).write_text(_zl_pe.decompress(_b64_pe.b64decode({z!r})).decode())")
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
    assert old_ens_0509 in c_src, "Missing Stage4 ensemble block in 0.509 base notebook"

    if mode == "e1":
        blend_expr = (
            "_ens_target = 0.30 * _za + 0.30 * _zb + 0.40 * _z(_pe['xrank'].fillna(_pe['xrank'].median()))"
        )
        ok_cond = "_pe['xrank'].notna().any()"
        msg = f"ENSEMBLE Phase E1 (lib<{lib_gate}): 0.30*v1+0.30*v80+0.40*SpecCrossRanker-v1 | lib>={lib_gate}: exact 0.50*v1+0.50*v80"
    else:
        blend_expr = (
            "_ens_target = 0.15 * _za + 0.15 * _zb "
            "+ 0.25 * _z(_pe['sgn2'].fillna(_pe['sgn2'].median())) "
            "+ 0.15 * _z(_pe['sgn35'].fillna(_pe['sgn35'].median())) "
            "+ 0.10 * _z(_pe['gnn'].fillna(_pe['gnn'].median())) "
            "+ 0.20 * _z(_pe['xrank'].fillna(_pe['xrank'].median()))"
        )
        ok_cond = "_pe['xrank'].notna().any() and _pe['sgn2'].notna().any() and _pe['sgn35'].notna().any() and _pe['gnn'].notna().any()"
        msg = f"ENSEMBLE Phase E2 (lib<{lib_gate}): 15v1+15v80+25sgn2+15sgn35+10gnn+20xrank | lib>={lib_gate}: exact 0.50*v1+0.50*v80"

    new_ens = (
        "        _za = _z(_a['neural_score'].fillna(0.0))\n"
        "        _zb = _z(_b['neural_score'].fillna(0.0))\n"
        "        _base_ens = 0.5 * _za + 0.5 * _zb\n"
        "        _pe_done = False\n"
        "        try:\n"
        "            import subprocess as _sp_pe, os as _os_pe\n"
        "            _env_pe = dict(_os_pe.environ); _env_pe['PYTHONPATH'] = str(ROOT) + (':' + _env_pe['PYTHONPATH'] if _env_pe.get('PYTHONPATH') else '')\n"
        "            _pe_out = ROOT / 'phase_e_scores.parquet'\n"
        f"            _rc_pe = _sp_pe.run([sys.executable, str(ROOT / 'stage4_e_runner.py'), {mode!r}, str(ROOT / 'neural_public.parquet'), str(COMP), str(_pe_out), {str(lib_gate)!r}], env=_env_pe, check=False)\n"
        "            if _rc_pe.returncode == 0 and _pe_out.is_file():\n"
        "                _pe = _pd.read_parquet(_pe_out).set_index(['molecule_id', 'smiles']).reindex(_a.index)\n"
        f"                if {ok_cond} and _pe['is_target'].fillna(False).any():\n"
        f"                    {blend_expr}\n"
        "                    _mask_t = _pe['is_target'].fillna(False).astype(bool) & _pe['xrank'].notna()\n"
        "                    _a['neural_score'] = _base_ens.where(~_mask_t, _ens_target)\n"
        "                    _pe_done = True\n"
        f"                    print({msg!r}, 'target_rows=', int(_mask_t.sum()), '/', len(_a), flush=True)\n"
        "        except Exception as _se:\n"
        "            print('Stage4 Phase E fallback:', repr(_se), flush=True)\n"
        "        if not _pe_done:\n"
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


def build_arm(
    mode: str,
    out_dir: Path,
    slug: str,
    title: str,
    nb_name: str,
    lib_gate: float,
    dataset_sources: tuple[str, ...],
    files_to_embed: dict[str, str],
) -> None:
    base_dir = Path("kaggle/submit-0509-nistclean")
    nb = json.loads((base_dir / "enveda-casmi-virtual-np-e180x-1-1-lb-0-509.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((base_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    if "Figure:" in "".join(nb["cells"][0].get("source", [])):
        nb["cells"][0]["source"] = ["# figure stripped for 1 MiB notebook size limit\n"]
    _patch_cell9_phase_e(nb, mode, lib_gate, files_to_embed)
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
    print(f"[phase-e] {out_nb} ({len(nb_bytes):,} B < 1 MiB) | mode={mode} lib_gate={lib_gate} | datasets={dataset_sources}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="kaggle")
    ap.add_argument("--lib-gate", type=float, default=0.78)
    args = ap.parse_args()

    s2 = Path("src/casmi/sgn_v2_infer.py").read_text(encoding="utf-8")
    s3 = Path("src/casmi/sgn_v3_infer.py").read_text(encoding="utf-8")
    sg = Path("src/casmi/specmolgnn_infer.py").read_text(encoding="utf-8")
    sx = Path("src/casmi/speccrossranker_infer.py").read_text(encoding="utf-8")
    out_root = Path(args.out_root)

    # Arm E1: Surgical Class-2/3 gated SpecCrossRanker-v1 (fast, 1 extra dataset)
    build_arm(
        mode="e1",
        out_dir=out_root / "submit-e1-gated-xrank",
        slug="nguynhucng/casmi26-e1-gated-xrank",
        title="CASMI26 E1 Gated SpecCrossRanker",
        nb_name="casmi26-e1-gated-xrank.ipynb",
        lib_gate=args.lib_gate,
        dataset_sources=("nguynhucng/casmi26-speccrossranker-v1-ckpt",),
        files_to_embed={
            "sgn_v3_infer.py": s3,
            "specmolgnn_infer.py": sg,
            "speccrossranker_infer.py": sx,
            "stage4_e_runner.py": RUNNER_SRC,
        },
    )

    # Arm E2: Surgical Class-2/3 gated 6-model orthogonal ensemble (0.703 / 0.751 / 0.784)
    build_arm(
        mode="e2",
        out_dir=out_root / "submit-e2-gated-6model",
        slug="nguynhucng/casmi26-e2-gated-6model",
        title="CASMI26 E2 Gated 6Model Orthogonal",
        nb_name="casmi26-e2-gated-6model.ipynb",
        lib_gate=args.lib_gate,
        dataset_sources=(
            "nguynhucng/casmi26-specgraphnet-v2",
            "nguynhucng/casmi26-specgraphnet-v35-ckpt",
            "nguynhucng/casmi26-specmolgnn-v1-ckpt",
            "nguynhucng/casmi26-speccrossranker-v1-ckpt",
        ),
        files_to_embed={
            "sgn_v2_infer.py": s2,
            "sgn_v3_infer.py": s3,
            "specmolgnn_infer.py": sg,
            "speccrossranker_infer.py": sx,
            "stage4_e_runner.py": RUNNER_SRC,
        },
    )


if __name__ == "__main__":
    main()
