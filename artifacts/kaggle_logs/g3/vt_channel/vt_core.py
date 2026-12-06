"""Virtual natural-product tier channel. Embedded into the Kaggle notebook (written to /kaggle/working and imported so
worker processes can import it) and imported by the local harness.

Tier (dataset casmi26-vt0): every single-step derivative (public derive.py transform table) of every candidate-pool
structure, mass-sorted, pool structures removed: vt_mass / vt_off / vt_smiles (PubChem-tier layout), vt_npar (number of
pool parents that produce the row), vt_tfmask (bit t = produced by transform t), vt_pc (1 = also a PubChem compound).

Per molecule:
  1. f.z logits exactly like the PubChem channel (probe_core2.molecule_logits; A + B + fold-0 FPNet, scale 1.5).
  2. window: tier rows whose mass m satisfies ERR_LO <= (target - m) / m * 1e6 <= ERR_HI (timsTOF precursor error).
  3. full selected-bit fingerprint f.z for every row (no shortlist), route prior added:
        s = (f.z - mean_window) / sd_window + W_TF * max_t logodds[t] + W_NP * ln(n_par)  [+ W_LP * learned logit (vt_lp.npy), cfg W_LP > 0]
     (f.z is z-normalised inside the window, so the weights do not depend on the logit scale of the model bank.)
     logodds[t] = log-odds that a product of transform t is itself a known pool structure (measured on the tier).
  4. walk down s, compute the metric key, drop keys of pool structures and duplicates, keep K.
  5. optional (cfg NFP > 0, runner cfg NEURAL): the first NFP survivors are re-ordered by s + sum_m w_m * z_m, z_m = spectrum
     scorer m's score z-normalised inside those NFP (neural_rerank). Every candidate keeps its own s for the merge rule.
"""
from __future__ import annotations

import os
import time

import numpy as np

ERR_LO, ERR_HI = -3.0, 4.6
W_TF, W_NP = 0.25, 0.6
K = 50
SKIP_PC = False
TF_LOGODDS = None    # set by init_worker from the embedded table
_W = {}


def molecule_logits(bank, spectra):
    """spectra: list of dict(mz, it, mode, adduct, prec, ce, ce_n). Returns z_avg (nbits,) float32 or None."""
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
        ad = max(adducts, key=adducts.count)          # deterministic tie-break (first occurrence)
        items_m.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad),
                            ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                            n_merged=min(sum(max(1, int(s.get('ce_n', 1))) for s in grp), 8), mode=float(md)))
    if not items_s:
        return None
    zs, _ = bank.logits_el(items_s)
    zm, _ = bank.logits_el(items_m)
    return (1.5 * 0.5 * (zs.mean(0) + zm.mean(0))).astype(np.float32)


def init_worker(vt_dir, bits_path, pool_meta_path, code_dir=None, tf_logodds=None, cfg=None):
    import sys
    if code_dir and code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    import pandas as pd
    from casmi import chem
    _W['chem'] = chem
    _W['bits'] = np.load(bits_path)
    _W['pool_keys'] = set(pd.read_parquet(pool_meta_path, columns=['key']).key.values.tolist())
    _W['lo'] = np.asarray(tf_logodds, np.float64)
    c = _W['cfg'] = {**dict(ERR_LO=ERR_LO, ERR_HI=ERR_HI, W_TF=W_TF, W_NP=W_NP, W_LP=0.0, K=K, SKIP_PC=SKIP_PC), **(cfg or {})}
    # tiers: the single-step tier (vt_dir) and any further row sets cfg EXTRA = [[dir, prior path or None], ...] (same layout;
    # sets without route columns vt_npar / vt_tfmask get no W_TF / W_NP term). Rows are disjoint between tiers by construction.
    # A tier is a directory of vt_*.npy files or the path of any <prefix>mass.npy (e.g. the notebook's PubChem tier, pubchem_tier__pc_mass.npy).
    # cfg NO_BASE drops the single-step tier (probes of another row set alone).
    _W['npl'] = npl_load(c['NPL']) if c.get('NPL') else None   # natural-product prior on the fingerprint bits (scripts/gold/npl.py)
    _W['tiers'] = ([] if c.get('NO_BASE') else [_tier(vt_dir, c.get('LP_PATH'), c)]) + [_tier(d, lp, c) for d, lp in c.get('EXTRA') or []]


def _tier(vt_dir, lp_path, c):
    pre = 'vt_'
    if not os.path.isdir(vt_dir):
        vt_dir, pre = os.path.dirname(vt_dir), os.path.basename(vt_dir)[:-len('mass.npy')]
    t = {k: np.load(os.path.join(vt_dir, f'{pre}{k}.npy'), mmap_mode='r') for k in ('mass', 'off', 'smiles')}
    for k in ('pc', 'npar', 'tfmask'):   # no pc file: every row counts as a PubChem compound
        p = os.path.join(vt_dir, f'{pre}{k}.npy'); t[k] = np.load(p, mmap_mode='r') if os.path.isfile(p) else None
    t['lp'] = None
    t['fam'] = None
    if c.get('TAX') and pre == 'vt_':           # parent LOTUS families per row (scripts/gold/tax_export.py), single-step tier only
        t['fam'] = np.load(c['TAX']['fam'], mmap_mode='r'); assert len(t['fam']) == len(t['mass']), (len(t['fam']), len(t['mass']))
    if c['W_LP'] and (lp_path or pre == 'vt_'):   # learned prior: log-odds that the row is a real structure, one float16 per row (LP_PATH: shipped as its own dataset)
        t['lp'] = np.load(lp_path or os.path.join(vt_dir, 'vt_lp.npy'), mmap_mode='r')
        assert len(t['lp']) == len(t['mass']), (vt_dir, len(t['lp']), len(t['mass']))
    return t


def npl_load(path):
    W = {k: v.astype(np.float32) for k, v in np.load(path).items()}; W['w0t'] = np.ascontiguousarray(W.pop('0_weight').T); return W


def npl_logit(W, rows):
    """log-odds that a structure is a known natural product rather than a PubChem compound of the same mass.
    rows = one array of on-bit positions (in the selected-bit fingerprint) per structure. No BLAS calls: this runs in forked workers."""
    h = np.maximum(np.stack([W['w0t'][ix].sum(0) for ix in rows]) + W['0_bias'], 0)
    h = np.maximum(np.einsum('nh,kh->nk', h, W['3_weight']) + W['3_bias'], 0)
    return (np.einsum('nh,h->n', h, W['5_weight'][0]) + W['5_bias'][0]).astype(np.float64)


def window(target):
    """-> [(tier, a, b)] row ranges inside the precursor-error window, and the SMILES of those rows in that order"""
    c = _W['cfg']; parts = []; smis = []
    for t in _W['tiers']:
        m = t['mass']
        a = int(np.searchsorted(m, target / (1 + c['ERR_HI'] * 1e-6), 'left')); b = int(np.searchsorted(m, target / (1 + c['ERR_LO'] * 1e-6), 'right'))
        if b <= a:
            continue
        off = np.asarray(t['off'][a:b + 1]).astype(np.int64)
        raw = bytes(t['smiles'][off[0]:off[-1]]); base = off[0]
        parts.append((t, a, b)); smis += [raw[off[i] - base:off[i + 1] - base].decode('ascii') for i in range(b - a)]
    return parts, smis


def route_prior(parts):
    c = _W['cfg']; lo = _W['lo']; out = []
    for t, a, b in parts:
        p = np.zeros(b - a)
        if t['tfmask'] is not None and t['npar'] is not None:
            tfm = np.asarray(t['tfmask'][a:b]).astype(np.uint64); npar = np.asarray(t['npar'][a:b]).astype(np.float64)
            best = np.full(b - a, -np.inf)
            for k in range(len(lo)):
                on = (tfm >> np.uint64(k)) & np.uint64(1)
                best = np.where(on.astype(bool), np.maximum(best, lo[k]), best)
            best[~np.isfinite(best)] = lo.min()
            p = c['W_TF'] * best + c['W_NP'] * np.log(np.maximum(npar, 1.0))
        if c['W_LP'] and t['lp'] is not None:
            p = p + c['W_LP'] * np.asarray(t['lp'][a:b]).astype(np.float64)
        if t.get('fam') is not None:            # taxonomic term: best enrichment of the parent's families in this test set's confident IDs
            sc = np.asarray(c['TAX']['score'], np.float64); F = np.asarray(t['fam'][a:b]).astype(np.int64)
            v = np.where(F < len(sc), sc[np.minimum(F, len(sc) - 1)], 0.0).max(1)
            p = p + float(c['TAX'].get('w', 0.5)) * v
        out.append(p)
    return np.concatenate(out) if out else np.zeros(0)


def score_one_safe(task):
    """score_one, but one molecule's error costs that molecule only (the caller keeps its pipeline list)"""
    try:
        return score_one(task)
    except Exception as e:
        print('ERROR score_one', task[0], repr(e), flush=True); return task[0], None


def score_one(task):
    """task = (molecule_id, target_mass, z, tower_smiles). Returns (molecule_id, dict(smiles, keys, fz, prior, s, pc, n_window,
    fz_mean, fz_sd, tower_keys, tower_fz, secs)); tower_* describe the pipeline's current answers (same f.z, metric keys)."""
    mid, target, z, tower = task[:4]
    anchors = task[4] if len(task) > 4 else None   # [(weight, SMILES), ...]: answers of spectrally linked test molecules (runner cfg NB)
    t0 = time.time(); c = _W['cfg']; chem = _W['chem']; bits = _W['bits']
    parts, smis = window(float(target)); n = len(smis)
    out = dict(smiles=[], keys=[], fz=[], prior=[], s=[], pc=[], nb=[], n_window=n, fz_mean=0.0, fz_sd=0.0, n_in_pool=0)
    if n:
        fz = np.full(n, -np.inf); W = _W.get('npl'); npl = np.zeros(n); buf = []; at = []
        A = FB = None; nbv = np.zeros(n)
        if anchors:                            # neighbour term over the WHOLE window: sum_a weight_a * Tanimoto(row, anchor a) on the selected bits
            af = [(float(w), chem.raw_fingerprint(a)) for w, a in anchors]; af = [(w, f[bits].astype(np.float32)) for w, f in af if f is not None]
            if af:
                A = np.stack([f for _, f in af]); aw = np.array([w for w, _ in af], np.float32); an = A.sum(1)
                FB = np.zeros((n, len(bits)), np.uint8)
        for i, smi in enumerate(smis):
            fp = chem.raw_fingerprint(smi)
            if fp is not None:
                fb = fp[bits]; fz[i] = float(fb.astype(np.float32) @ z)
                if FB is not None:
                    FB[i] = fb
                if W is not None:
                    buf.append(np.flatnonzero(fb)); at.append(i)
            if buf and (len(buf) == 1024 or i == n - 1):
                npl[at] = npl_logit(W, buf); buf = []; at = []
        if FB is not None:                     # einsum, no BLAS (forked workers)
            for a0 in range(0, n, 1024):
                X = FB[a0:a0 + 1024].astype(np.float32); inter = np.einsum('nb,ab->na', X, A)
                nbv[a0:a0 + 1024] = np.einsum('na,a->n', inter / np.maximum(X.sum(1)[:, None] + an[None, :] - inter, 1.0), aw)
            del FB
        prior = route_prior(parts); pcf = np.concatenate([np.asarray(t['pc'][a:b]) if t['pc'] is not None else np.ones(b - a, np.int8) for t, a, b in parts])
        ok = np.isfinite(fz); mu, sd = 0.0, 1.0
        if ok.sum() >= 5:
            mu = float(fz[ok].mean()); sd = float(fz[ok].std()) or 1.0
        out['fz_mean'] = mu; out['fz_sd'] = sd
        if c['SKIP_PC']:
            ok &= pcf == 0
        prior = prior + c.get('W_NPL', 0.0) * np.clip(npl, -8.0, 8.0)
        s = np.where(ok, (fz - mu) / sd + prior, -np.inf)
        seen = set()
        for o in np.argsort(-s, kind='stable'):
            if not np.isfinite(s[o]) or len(out['smiles']) >= c['K']:
                break
            k = chem.score_key(smis[o])
            if k is None or k in seen:
                continue
            seen.add(k)
            if k in _W['pool_keys']:
                out['n_in_pool'] += 1
                continue
            out['smiles'].append(smis[o]); out['keys'].append(k); out['fz'].append(float(fz[o])); out['prior'].append(float(prior[o]))
            out['s'].append(float(s[o])); out['pc'].append(int(pcf[o])); out['nb'].append(float(nbv[o]))
    nf = int(c.get('NFP', 0))
    if nf and out['smiles']:
        import vt_kit_features as kf
        fps = np.zeros((min(nf, len(out['smiles'])), 2048), np.uint8); okf = []
        for i, smi in enumerate(out['smiles'][:nf]):
            try:
                fps[i] = kf.structure(smi, 2048)[-1]; okf.append(1)
            except Exception:
                okf.append(0)
        out['nfp'] = np.packbits(fps, axis=1); out['nfp_ok'] = okf
    out['tower_keys'] = [chem.score_key(x) for x in tower]; out['tower_fz'] = []
    for x in tower:
        fp = chem.raw_fingerprint(x)
        out['tower_fz'].append(float(fp[bits].astype(np.float32) @ z) if fp is not None else None)
    out['secs'] = time.time() - t0
    return mid, out


def nb_order(d):
    """Probe: re-order ALL kept channel candidates of record d by the neighbour term (stable; no-op without a non-zero term)."""
    nb = np.asarray(d.get('nb') or [], np.float64)
    if len(nb) != len(d['smiles']) or not (nb > 0).any():
        return False
    o = [int(i) for i in np.argsort(-nb, kind='stable')]
    for k in ('smiles', 'keys', 'fz', 'prior', 'pc', 's', 'nb'):
        d[k] = [d[k][i] for i in o]
    d.pop('sn', None)
    return True


def zs(x, bad=-5.0):
    x = np.asarray(x, np.float64); ok = np.isfinite(x); out = np.full(len(x), bad)
    if ok.sum() > 1:
        out[ok] = (x[ok] - x[ok].mean()) / (x[ok].std() or 1.0)
    return out


def neural_rerank(d, scores, weights, kn):
    """Re-order the first kn channel candidates of record d in place by s + sum_m weights[m] * zs(scores[m]).
    scores[m]: (>= n,) scorer m's raw score per candidate (non-finite = no fingerprint). Every candidate keeps its own s
    (so d['s'] is no longer sorted: the 'score' merge rule then asks for scorer preference AND a high f.z score, which
    separated true novel structures from wrong inserts better than rank-matched or combined scores on the specbench
    simulation, scripts/gold/sbn_c_eval.py); the combined score goes to d['sn']."""
    n = min(int(kn), len(d['smiles']))
    if n < 2 or not scores:
        return
    comb = np.asarray(d['s'][:n], np.float64).copy()
    for sc, w in zip(scores, weights):
        comb += float(w) * zs(np.asarray(sc, np.float64)[:n])
    o = [int(i) for i in np.argsort(-comb, kind='stable')]
    for k in ('smiles', 'keys', 'fz', 'prior', 'pc', 's', 'nb'):
        if len(d.get(k) or []) >= n:
            d[k] = [d[k][i] for i in o] + list(d[k][n:])
    d['sn'] = [float(comb[i]) for i in o]


def merge(tower, d, rule):
    """New answer list (<= 25 SMILES) from the pipeline's list `tower` and the channel record `d` (score_one output).

    rule['mode']:
      'vonly'  the channel's own top 25 (diagnostic probe; 'C' when the channel has no candidate)
      'vnew'   the channel candidates whose metric key is not in the pipeline list, channel ranks rule['lo']..rule['hi'] of
               those (default 1..25; diagnostic probe: the score is the ceiling of what any merge rule can add)
      'pos'    the i-th new channel candidate is inserted at 1-based rank rule['positions'][i]
      'score'  channel candidate j (score s_j) goes in front of the first pipeline answer i at rank >= rule['pmin'] with
               zn_i + rule['c'] < s_j, zn_i = (f.z_i - window mean) / window sd; at most rule['kmax'] inserts;
               optional rule['c1'] replaces c for the rank-1 slot; optional rule['fill'] = [r, n]: afterwards the first n new
               channel candidates that are not above rank r are placed from rank r on (pipeline ranks >= 3 carry ~0.004 on the LB)
    Candidates whose metric key is already in the pipeline list are never inserted twice.
    """
    mode = rule['mode']
    if mode == 'vonly':
        return list(d['smiles'][:25]) or ['C']
    tk = d.get('tower_keys') or []; have = set(k for k in tk if k)
    new = [(s, sc) for s, k, sc in zip(d['smiles'], d['keys'], d['s']) if k not in have]
    if mode == 'vnew':                         # probe: what the channel holds beyond the pipeline's own answers
        lo, hi = rule.get('lo', 1), rule.get('hi', 25)
        return [s for s, _ in new[lo - 1:hi]][:25] or ['C']
    L = list(tower)
    if not new or len(tk) != len(L):
        return L[:25]
    if mode == 'pos':
        for p, (s, _) in zip(rule['positions'], new):
            L.insert(min(p - 1, len(L)), s)
        return L[:25]
    if mode == 'score':
        sd = d['fz_sd'] or 1.0
        tz = [((f - d['fz_mean']) / sd if f is not None else -50.0) for f in d['tower_fz']]
        out = []; i = j = n = 0
        while (i < len(L) or j < len(new)) and len(out) < 25:
            c = rule.get('c1', rule['c']) if not out else rule['c']
            if j < len(new) and n < rule['kmax'] and len(out) + 1 >= rule['pmin'] and (i >= len(L) or new[j][1] > tz[i] + c):
                out.append(new[j][0]); j += 1; n += 1
            elif i < len(L):
                out.append(L[i]); i += 1
            else:
                break
        if rule.get('fill'):                   # [first rank, n]: the first n new channel candidates not already above `first rank` take the ranks from there
            f0, fn = rule['fill']; cut = f0 - 1
            for x in L[:2]:                    # the pipeline's own ranks 1-2 (they carry almost all of its score) stay above the block
                if x in out:
                    cut = max(cut, out.index(x) + 1)
            head = out[:cut]; hs = set(head)
            block = [x for x, _ in new[:fn] if x not in hs]; bs = set(block)
            out = (head + block + [x for x in out[cut:] + L if x not in bs and x not in hs])
            seen = set(); out = [x for x in out if not (x in seen or seen.add(x))][:25]
        return out
    raise ValueError(mode)
