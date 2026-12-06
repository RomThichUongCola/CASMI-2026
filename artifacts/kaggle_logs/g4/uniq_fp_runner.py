"""UNIQ fingerprint evidence: for each requested (molecule, candidate SMILES), how far the candidate leads the molecule's other
candidates under the public FPNet score f.z.

For a molecule (neutral mass M = median over its spectra, logits z = the PubChem channel's molecule_logits) the reference set is
its pool window (+-10 ppm) plus its own answer list. Scores are z-scored over that set; the evidence of candidate X is
gap(X) = z(X) - max z(c) over the candidates c whose metric key differs from X's (negative when X is not the FPNet favourite).

usage: python uniq_fp_runner.py <casmi_code_dir> <fpnet_models_dir or -> <fold0.pt or -> <pool_dir> <test.parquet>
                                <request.json: {molecule_id: [smiles, ...]}> <lists.json: {molecule_id: [smiles, ...]}> <out.json>
"""
import json
import os
import sys
import time

import numpy as np

PPM = 10.0


def molecule_logits(bank, spectra):
    """The PubChem channel's probe_core2.molecule_logits (public pipeline), unchanged."""
    from casmi import chem, fpnet
    from casmi.spectra import merge_spectra
    items_s = []
    for s in spectra:
        pm, pi = fpnet.prep_peaks(s['mz'], s['it'], s['prec'])
        ce_ok = s['ce'] is not None and not np.isnan(s['ce'])
        items_s.append(dict(mz=pm, it=pi, prec=float(s['prec']), adduct_ix=chem.adduct_index(s['adduct']),
                            ce=float(s['ce']) if ce_ok else 0.0, ce_known=1.0 if ce_ok else 0.0,
                            n_merged=min(int(s.get('ce_n', 1)), 8), mode=float(s['mode'])))
    items_m = []
    for md in (1, -1):
        grp = [s for s in spectra if s['mode'] == md]
        if not grp:
            continue
        mm, ii = merge_spectra([(s['mz'], s['it']) for s in grp])
        prec = float(np.median([s['prec'] for s in grp]))
        pm, pi = fpnet.prep_peaks(mm, ii, prec)
        ces = [s['ce'] for s in grp if s['ce'] is not None and not np.isnan(s['ce'])]
        adducts = [s['adduct'] for s in grp]
        ad = max(adducts, key=adducts.count)
        items_m.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad),
                            ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                            n_merged=min(sum(max(1, int(s.get('ce_n', 1))) for s in grp), 8), mode=float(md)))
    if not items_s:
        return None
    zs, _ = bank.logits_el(items_s)
    zm, _ = bank.logits_el(items_m)
    return (1.5 * 0.5 * (zs.mean(0) + zm.mean(0))).astype(np.float32)


def main():
    code_dir, models_dir, fold0, pool_dir, test_path, req_path, lists_path, out_path = sys.argv[1:9]
    sys.path.insert(0, code_dir)
    import glob
    import pandas as pd
    import torch
    from casmi import chem, fpnet
    t0 = time.time()
    paths = (sorted(glob.glob(os.path.join(models_dir, 'fpnet_*.pt'))) if models_dir not in ('', '-') else []) + \
            ([fold0] if fold0 not in ('', '-') else [])
    assert paths, 'no FPNet checkpoint'
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    bank = fpnet.ModelBank(paths, device=dev)
    bits = np.load(os.path.join(pool_dir, 'fp_bits.npy'))
    assert bank.nbits == len(bits), (bank.nbits, len(bits))
    meta = pd.read_parquet(os.path.join(pool_dir, 'pool_meta.parquet'), columns=['key', 'mass'])
    pmass = meta['mass'].to_numpy(dtype=np.float64)
    pkey = meta['key'].to_numpy()
    pfp = np.load(os.path.join(pool_dir, 'pool_fp.npy'), mmap_mode='r')
    req = json.load(open(req_path))
    lists = json.load(open(lists_path))
    te = pd.read_parquet(test_path)
    te = te[te.molecule_id.astype(str).isin(set(req))]
    te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    fpcache, keycache = {}, {}

    def fp_of(s):
        if s not in fpcache:
            f = chem.raw_fingerprint(s)
            fpcache[s] = None if f is None else f[bits].astype(np.float32)
        return fpcache[s]

    def key_of(s):
        if s not in keycache:
            try:
                keycache[s] = chem.score_key(s)
            except Exception:
                keycache[s] = None
        return keycache[s]

    out, diag = {}, dict(molecules=0, no_logits=0, no_window=0)
    for mid, sub in te.groupby(te.molecule_id.astype(str), sort=False):
        nms = sub.nm.values[np.isfinite(sub.nm.values)]
        if not len(nms):
            continue
        spectra = []
        for r in sub.itertuples():
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                                mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct, prec=float(r.precursor_mz),
                                ce=float(ce_arr.mean()) if len(ce_arr) else np.nan, ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
        try:
            z = molecule_logits(bank, spectra[:16])
        except Exception:
            z = None
        if z is None:
            diag['no_logits'] += 1
            continue
        z = z.astype(np.float32)
        M = float(np.median(nms))
        tol = M * PPM * 1e-6
        a, b = np.searchsorted(pmass, M - tol, 'left'), np.searchsorted(pmass, M + tol, 'right')
        scores, skeys = [], []
        if b > a:
            F = np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :len(bits)].astype(np.float32)
            scores = list(F @ z)
            skeys = list(pkey[a:b])
        else:
            diag['no_window'] += 1
        for s in lists.get(mid, []) + req[mid]:
            f, k = fp_of(s), key_of(s)
            if f is not None and k is not None:
                scores.append(float(f @ z))
                skeys.append(k)
        if len(scores) < 2:
            continue
        sc = np.asarray(scores, dtype=np.float64)
        zz = (sc - sc.mean()) / (sc.std() + 1e-9)
        best = {}
        for k, v in zip(skeys, zz):
            if k not in best or v > best[k]:
                best[k] = float(v)
        res = {}
        for s in req[mid]:
            k = key_of(s)
            if k is None or k not in best:
                continue
            others = [v for kk, v in best.items() if kk != k]
            if others:
                res[s] = best[k] - max(others)
        out[mid] = res
        diag['molecules'] += 1
    diag['seconds'] = round(time.time() - t0, 1)
    diag['models'] = len(paths)
    tmp = out_path + '.tmp'
    json.dump(dict(evidence=out, diag=diag), open(tmp, 'w'))
    os.replace(tmp, out_path)
    print('UNIQ_FP done', json.dumps(diag), flush=True)


if __name__ == '__main__':
    main()
