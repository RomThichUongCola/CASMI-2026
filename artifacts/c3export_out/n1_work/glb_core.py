"""casmi26 kdev_glbench_n1 -- pure-python core of the roadmap 3.2 GLACIER bench (no torch / rdkit import).

Query handling (N1, roadmap 3.2), on fuse.build_ice_input(..., covered_only=False) spectrum dicts:
  [M+NH4]+    M = prec - 18.033823; prec -> M + 1.007276; drop peaks mz >= M + 1.007276 - 1.5; relabel [M+H]+
  [M-H2O+H]+  M = prec + 18.010565 - 1.007276; prec -> M + 1.007276; keep peaks mz < original prec - 1.5; relabel
  (a proxy left without peaks is dropped; [M-2H2O+H]+, [M+Na]+, [M+K]+ are never proxied)
  Hcut (diagnostic): a real [M+H]+ spectrum with the same precursor-region cut (peaks mz >= prec - 1.5 dropped), the
  like-for-like reference for the proxies (separates "different adduct" from "precursor region removed").

Scoring: the driver returns per-spectrum GLACIER similarities for the frozen bench candidates in two CE modes
('mean' = production gl_runner: one prediction at the bucket of mean(ce_ev); 'merged' = I14b: one prediction per
distinct CE bucket of a merged-CE spectrum, merged like the SUM_CE path). A molecule's arm score per candidate =
mean over the arm's spectra with a similarity = gl_ex_mean restricted to those spectra.

Ranking metric: expected reciprocal rank of the truth (cands[mid][0]) under a UNIFORM RANDOM tie-break (no truth-first
bias: a truth tied with k decoys gets mean(1/(r..r+k))); unscored candidates rank below every scored one (tied among
themselves). Baseline = a random order of all frozen candidates, mean(1/1..1/n). An arm "covers" a molecule when the
truth and >= 2 candidates are scored; elsewhere the arm has no evidence (= the random baseline in fill-in totals).
"""
import math
from collections import Counter, OrderedDict

import numpy as np

PROTON = 1.007276
NH4_ADD = 18.033823           # [M+NH4]+ precursor m/z - M
H2O = 18.010565
CUT_DA = 1.5
MIN_PEAKS = 1
PROXY_TAG = OrderedDict([('[M+NH4]+', 'NH4p'), ('[M-H2O+H]+', 'WLp')])
EPS_TIE = 1e-12
N_BOOT = 2000
BOOT_SEED = 12345

# arm -> (spectrum tags, CE mode, description); 'N1A' is resolved per molecule (see arm_tags)
ARMS = OrderedDict([
    ('A_H', (('H',), 'mean', '(a) [M+H]+ only, mean CE = B1 production GL')),
    ('B_NH4', (('NH4p',), 'mean', '(b) [M+NH4]+ proxies relabelled [M+H]+')),
    ('C_WL', (('WLp',), 'mean', '(c) [M-H2O+H]+ proxies relabelled [M+H]+')),
    ('D_Hmerged', (('H',), 'merged', '(d) [M+H]+ only, merged-CE per-bucket prediction (I14b)')),
    ('A_Hcut', (('Hcut',), 'mean', 'diag: [M+H]+ with the proxy-style precursor cut')),
    ('B_NH4m', (('NH4p',), 'merged', 'diag: NH4 proxies, merged CE')),
    ('C_WLm', (('WLp',), 'merged', 'diag: water-loss proxies, merged CE')),
    ('HNa', (('H', 'Na'), 'mean', 'diag: [M+H]+ and [M+Na]+ (old fwdbench COV; P4 analogue)')),
    ('AB', (('H', 'NH4p', 'WLp'), 'mean', 'diag: N1 arm B = [M+H]+ plus all proxies')),
    ('N1A', (None, 'mean', 'N1 arm A: [M+H]+ if the molecule has one, else its proxies')),
    ('N1A_D', (None, 'merged', 'diag: N1 arm A with merged CE (N1A + I14b)')),
])


# ------------------------------------------------------------------------------------------------ query handling --
def _keep_below(sp, cut, min_peaks):
    mz, it = sp.get('mz') or [], sp.get('it') or []
    keep = [(float(m), float(i)) for m, i in zip(mz, it) if float(m) < cut]
    if len(keep) < min_peaks or not any(i > 0 for _, i in keep):
        return None
    return [m for m, _ in keep], [i for _, i in keep]


def n1_proxy(sp, min_peaks=MIN_PEAKS):
    """[M+NH4]+ / [M-H2O+H]+ positive spectrum dict -> relabelled [M+H]+ proxy dict, or None."""
    if not isinstance(sp, dict) or sp.get('mode') != 'positive':
        return None
    ad = sp.get('adduct')
    try:
        prec = float(sp['prec'])
    except Exception:
        return None
    if not math.isfinite(prec):
        return None
    if ad == '[M+NH4]+':
        M = prec - NH4_ADD
        cut = M + PROTON - CUT_DA
    elif ad == '[M-H2O+H]+':
        M = prec + H2O - PROTON
        cut = prec - CUT_DA
    else:
        return None
    k = _keep_below(sp, cut, min_peaks)
    if k is None:
        return None
    out = dict(sp)
    out.update(mz=k[0], it=k[1], prec=M + PROTON, adduct='[M+H]+', mode='positive', n1_src=ad)
    return out


def h_cut(sp, min_peaks=MIN_PEAKS):
    """Real [M+H]+ spectrum with the proxy-style cut (peaks mz >= prec - 1.5 dropped); None if nothing is left."""
    if not isinstance(sp, dict) or sp.get('mode') != 'positive' or sp.get('adduct') != '[M+H]+':
        return None
    k = _keep_below(sp, float(sp['prec']) - CUT_DA, min_peaks)
    if k is None:
        return None
    return dict(sp, mz=k[0], it=k[1])


def build_variants(items_all):
    """fuse.build_ice_input(Q, cands, covered_only=False) items -> driver items whose spectra carry sid / tag
    (tags H, Hcut, Na, NH4p, WLp), plus counts. sid = '<index of the spectrum in the molecule>:<tag>'."""
    out, st = [], Counter()
    for it in items_all:
        sps = []
        for j, sp in enumerate(it.get('spectra') or []):
            if sp.get('mode') != 'positive':
                continue
            ad = sp.get('adduct')
            if ad == '[M+H]+':
                sps.append(dict(sp, sid=f'{j}:H', tag='H')); st['H'] += 1
                c = h_cut(sp)
                if c is None:
                    st['Hcut_empty'] += 1
                else:
                    sps.append(dict(c, sid=f'{j}:Hcut', tag='Hcut')); st['Hcut'] += 1
            elif ad == '[M+Na]+':
                sps.append(dict(sp, sid=f'{j}:Na', tag='Na')); st['Na'] += 1
            elif ad in PROXY_TAG:
                tag = PROXY_TAG[ad]
                p = n1_proxy(sp)
                if p is None:
                    st[tag + '_empty'] += 1
                else:
                    sps.append(dict(p, sid=f'{j}:{tag}', tag=tag)); st[tag] += 1
        out.append(dict(mid=str(it['mid']), cands=list(it['cands']), spectra=sps))
    return out, dict(st)


def proxy_prec_check(items):
    """Real-data check of the adduct arithmetic: proxy precursor (M + 1.007276) vs the molecule's real [M+H]+
    precursor m/z (median over its [M+H]+ spectra), in mDa, per proxy tag."""
    out = {}
    for tag in PROXY_TAG.values():
        d = []
        for it in items:
            H = [float(sp['prec']) for sp in it['spectra'] if sp.get('tag') == 'H']
            if H:
                d += [1000.0 * (float(sp['prec']) - float(np.median(H))) for sp in it['spectra'] if sp.get('tag') == tag]
        out[tag] = dict(n=len(d), median_mda=float(np.median(d)) if d else None,
                        max_abs_mda=float(np.max(np.abs(d))) if d else None)
    return out


# ---------------------------------------------------------------------------------------------------- ranking ----
def rr_random_tb(vals, ti=0, eps=EPS_TIE):
    """Expected reciprocal rank of vals[ti] under a uniform random tie-break; None entries rank below all scored
    ones. None if vals[ti] is None."""
    t = vals[ti]
    if t is None:
        return None
    gt = eq = 0
    for j, v in enumerate(vals):
        if j == ti or v is None:
            continue
        if v > t + eps:
            gt += 1
        elif abs(v - t) <= eps:
            eq += 1
    return sum(1.0 / (gt + 1 + k) for k in range(eq + 1)) / (eq + 1)


def rr_truth_first(vals, ti=0, eps=EPS_TIE):
    """Old-bench convention with the truth winning every tie (the bias this bench removes)."""
    t = vals[ti]
    if t is None:
        return None
    return 1.0 / (1 + sum(1 for j, v in enumerate(vals) if j != ti and v is not None and v > t + eps))


def rr_split(vals, ti=0, eps=EPS_TIE):
    """fwdbench bench_core.mrr_table convention (ties count half)."""
    t = vals[ti]
    if t is None:
        return None
    gt = sum(1 for j, v in enumerate(vals) if j != ti and v is not None and v > t + eps)
    eq = sum(1 for j, v in enumerate(vals) if j != ti and v is not None and abs(v - t) <= eps)
    return 1.0 / (1 + gt + 0.5 * eq)


def rr_rand(n):
    return sum(1.0 / k for k in range(1, n + 1)) / n if n > 0 else float('nan')


def covered(vals, ti=0):
    return vals[ti] is not None and sum(v is not None for v in vals) >= 2


# ------------------------------------------------------------------------------------------------ aggregation ----
def mol_flags(item):
    tags = Counter(sp['tag'] for sp in item['spectra'])
    return dict(has_H=tags['H'] > 0, has_NH4p=tags['NH4p'] > 0, has_WLp=tags['WLp'] > 0, has_Na=tags['Na'] > 0)


def arm_tags(arm, flags):
    tags, mode, _ = ARMS[arm]
    if tags is None:                                        # N1 arm A: proxies only where no real [M+H]+ exists
        tags = ('H',) if flags['has_H'] else ('NH4p', 'WLp')
    return tags, mode


def arm_scores(mol_out, tags, mode):
    """mol_out = driver output of one molecule {'cands': [...], 'spec': {sid: {'tag','nb','mean','merged'}}} ->
    per-candidate list (aligned with mol_out['cands']) of the mean similarity over the arm's spectra (None if none)."""
    cands = mol_out.get('cands') or []
    cols = [s[mode] for sid, s in sorted((mol_out.get('spec') or {}).items(), key=lambda kv: _sid_key(kv[0]))
            if s.get('tag') in tags and s.get(mode) is not None]
    out = []
    for i in range(len(cands)):
        xs = [c[i] for c in cols if i < len(c) and c[i] is not None]
        out.append(float(np.mean(xs)) if xs else None)
    return out


def _sid_key(sid):
    a, _, b = str(sid).partition(':')
    try:
        return (int(a), b)
    except ValueError:
        return (10 ** 9, str(sid))


def molecule_table(items, out, done):
    """-> list of row dicts, one per molecule the driver finished: rr per arm (None = arm does not cover it)."""
    rows = []
    for it in items:
        mid = it['mid']
        if mid not in done:
            continue
        mo = out.get(mid) or {'cands': it['cands'], 'spec': {}}
        assert list(mo.get('cands') or it['cands']) == list(it['cands']), ('candidate order changed', mid)
        fl = mol_flags(it)
        n = len(it['cands'])
        nb_h = [s.get('nb', 1) for s in (mo.get('spec') or {}).values() if s.get('tag') == 'H']
        r = dict(mid=mid, set=mid.split(':')[0], n=n, rand=rr_rand(n), has_merged_H=any(b >= 2 for b in nb_h), **fl)
        for arm in ARMS:
            tags, mode = arm_tags(arm, fl)
            v = arm_scores(mo, tags, mode)
            r['rr_' + arm] = rr_random_tb(v) if covered(v) else None
            if arm == 'A_H':
                r['rrtf_A_H'] = rr_truth_first(v) if covered(v) else None
                r['rrsp_A_H'] = rr_split(v) if covered(v) else None
                r['top1_A_H'] = (None if not covered(v) else float(rr_random_tb(v) == 1.0))
        rows.append(r)
    return rows


# ----------------------------------------------------------------------------------------------------- stats -----
def _boot_idx(n, seed=BOOT_SEED, nb=N_BOOT):
    return np.random.default_rng(seed).integers(0, n, (nb, n))


def paired(rows, a, b, sel=None, label=''):
    """Paired comparison of arms a and b over the rows both cover (and sel(row) if given)."""
    R = [r for r in rows if r['rr_' + a] is not None and r['rr_' + b] is not None and (sel is None or sel(r))]
    n = len(R)
    res = dict(label=label, a=a, b=b, n=n)
    if n == 0:
        return res
    ra = np.array([r['rr_' + a] for r in R]); rb = np.array([r['rr_' + b] for r in R])
    rn = np.array([r['rand'] for r in R])
    d = rb - ra
    idx = _boot_idx(n)
    la, lb = ra - rn, rb - rn
    with np.errstate(divide='ignore', invalid='ignore'):
        bo_ratio = lb[idx].mean(1) / la[idx].mean(1)
    ratio = float(lb.mean() / la.mean()) if la.mean() > 0 else float('nan')
    res.update(mrr_a=float(ra.mean()), mrr_b=float(rb.mean()), rand=float(rn.mean()), lift_a=float(la.mean()),
               lift_b=float(lb.mean()), delta=float(d.mean()),
               delta_ci=[float(x) for x in np.percentile(d[idx].mean(1), [2.5, 97.5])],
               ratio=ratio, ratio_ci=[float(x) for x in np.nanpercentile(bo_ratio, [2.5, 97.5])] if n > 1 else [ratio, ratio],
               wins=int((d > 1e-9).sum()), ties=int((np.abs(d) <= 1e-9).sum()), losses=int((d < -1e-9).sum()),
               by_set={s: int(sum(r['set'] == s for r in R)) for s in sorted({r['set'] for r in R})})
    return res


def arm_table(rows, arm, sets=('np', 'e180', 'all')):
    out = {}
    for s in sets:
        R = [r for r in rows if r['rr_' + arm] is not None and (s == 'all' or r['set'] == s)]
        if not R:
            out[s] = dict(n=0)
            continue
        rr = np.array([r['rr_' + arm] for r in R]); rn = np.array([r['rand'] for r in R])
        out[s] = dict(n=len(R), mrr=float(rr.mean()), rand=float(rn.mean()), lift=float((rr - rn).mean()),
                      top1=float(np.mean(rr >= 1.0 - 1e-12)))
    return out


def filled_delta(rows, a, b, sel=None, label=''):
    """Mean over ALL selected molecules with a missing arm filled by the random baseline (no evidence)."""
    R = [r for r in rows if sel is None or sel(r)]
    n = len(R)
    res = dict(label=label, a=a, b=b, n=n)
    if n == 0:
        return res
    fa = np.array([r['rr_' + a] if r['rr_' + a] is not None else r['rand'] for r in R])
    fb = np.array([r['rr_' + b] if r['rr_' + b] is not None else r['rand'] for r in R])
    d = fb - fa
    idx = _boot_idx(n)
    res.update(mrr_a=float(fa.mean()), mrr_b=float(fb.mean()), delta=float(d.mean()),
               delta_ci=[float(x) for x in np.percentile(d[idx].mean(1), [2.5, 97.5])],
               n_changed=int((np.abs(d) > 1e-9).sum()))
    return res


def fmt_p(p):
    if not p.get('n'):
        return f"{p.get('label', '')}: {p['a']} vs {p['b']} n=0"
    s = (f"{p.get('label', '')}: n={p['n']} {p['a']} {p['mrr_a']:.4f} vs {p['b']} {p['mrr_b']:.4f} (rand {p['rand']:.4f}) "
         f"delta {p['delta']:+.4f} CI [{p['delta_ci'][0]:+.4f}, {p['delta_ci'][1]:+.4f}] "
         f"lift {p['lift_a']:.4f} -> {p['lift_b']:.4f} ratio {p['ratio']:.3f} CI [{p['ratio_ci'][0]:.3f}, {p['ratio_ci'][1]:.3f}] "
         f"W/T/L {p['wins']}/{p['ties']}/{p['losses']} sets {p['by_set']}")
    return s


def gates(rows):
    """Roadmap 3.2 gates. N1-NH4 / N1-WL: kill if the proxy lift < 50% of the paired [M+H]+ lift (same molecules).
    I14b: adopt only if delta >= +0.01 on merged-CE e180 molecules and >= 0 on np merged-CE molecules."""
    g = OrderedDict()
    for key, arm in (('N1_NH4', 'B_NH4'), ('N1_WL', 'C_WL')):
        p = paired(rows, 'A_H', arm, label=f'{key} paired [M+H]+ vs proxy')
        pc = paired(rows, 'A_Hcut', arm, label=f'{key} paired [M+H]+cut vs proxy (diag)')
        if not p.get('n'):
            v = 'NO DATA'
        elif not math.isfinite(p['ratio']):
            v = 'UNDEFINED ([M+H]+ lift <= 0)'
        else:
            v = 'PASS' if p['ratio'] >= 0.5 else 'KILL'
        g[key] = dict(verdict=v, rule='proxy lift >= 0.5 x paired [M+H]+ lift', paired=p, paired_cut=pc)
    pe = paired(rows, 'A_H', 'D_Hmerged', sel=lambda r: r['set'] == 'e180' and r['has_merged_H'], label='I14b e180 merged-CE')
    pn = paired(rows, 'A_H', 'D_Hmerged', sel=lambda r: r['set'] == 'np' and r['has_merged_H'], label='I14b np merged-CE')
    if not pe.get('n') or not pn.get('n'):
        v = 'NO DATA'
    else:
        v = 'ADOPT' if (pe['delta'] >= 0.01 and pn['delta'] >= 0.0) else 'REJECT'
    g['I14b'] = dict(verdict=v, rule='delta >= +0.01 on e180 merged-CE and >= 0 on np merged-CE', e180=pe, np=pn,
                     np_all=paired(rows, 'A_H', 'D_Hmerged', sel=lambda r: r['set'] == 'np', label='I14b np all'),
                     e180_all=paired(rows, 'A_H', 'D_Hmerged', sel=lambda r: r['set'] == 'e180', label='I14b e180 all'))
    return g


def blind_report(rows):
    """Molecules with NO real [M+H]+ spectrum (GLACIER-blind in B1): what N1 arm A recovers there."""
    B = [r for r in rows if not r['has_H']]
    res = OrderedDict(n_blind=len(B), n_blind_np=sum(r['set'] == 'np' for r in B),
                      n_blind_with_proxy=sum(r['has_NH4p'] or r['has_WLp'] for r in B),
                      n_blind_proxy_covered=sum(r['rr_N1A'] is not None for r in B))
    C = [r for r in B if r['rr_N1A'] is not None]
    if C:
        rr = np.array([r['rr_N1A'] for r in C]); rn = np.array([r['rand'] for r in C])
        idx = _boot_idx(len(C))
        res.update(mrr_proxy=float(rr.mean()), rand=float(rn.mean()), lift=float((rr - rn).mean()),
                   lift_ci=[float(x) for x in np.percentile((rr - rn)[idx].mean(1), [2.5, 97.5])],
                   top1=float(np.mean(rr >= 1.0 - 1e-12)),
                   by_src={k: int(sum(1 for r in C if r[k])) for k in ('has_NH4p', 'has_WLp')},
                   mids=[r['mid'] for r in C])
    res['overall_np'] = filled_delta(rows, 'A_H', 'N1A', sel=lambda r: r['set'] == 'np', label='N1A vs A, all np (blind filled with rand)')
    res['overall_all'] = filled_delta(rows, 'A_H', 'N1A', label='N1A vs A, all molecules')
    res['overall_np_D'] = filled_delta(rows, 'A_H', 'N1A_D', sel=lambda r: r['set'] == 'np', label='N1A+I14b vs A, all np')
    return res


def score_corr(new, old):
    """new / old: {mid: {smiles: score|None}} -> pooled Pearson + mean per-molecule Spearman over common scored."""
    xs, ys, sp = [], [], []
    for mid, d in new.items():
        o = old.get(mid) or {}
        pairs = [(v, o.get(s)) for s, v in d.items() if v is not None and o.get(s) is not None]
        if len(pairs) < 3:
            continue
        a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
        xs.extend(a); ys.extend(b)
        ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
        if ra.std() > 0 and rb.std() > 0:
            sp.append(float(np.corrcoef(ra, rb)[0, 1]))
    if len(xs) < 3:
        return dict(n_mols=0)
    return dict(n_mols=len(sp), n_pairs=len(xs), pearson=float(np.corrcoef(xs, ys)[0, 1]),
                spearman_mean=float(np.mean(sp)) if sp else float('nan'))


# -------------------------------------------------------------------------------------------------- self-test ----
def selftest():
    """Forced unit tests of the pure functions (run on Kaggle before any GPU work and locally by the build)."""
    M = 300.0
    nh4 = dict(mz=[100.0, 250.0, 299.5, 300.0, 301.0, 318.03], it=[0.1, 1.0, 0.2, 0.3, 0.4, 0.5], prec=M + NH4_ADD,
               adduct='[M+NH4]+', mode='positive', instrument='timsTOF', ce_ev=[20.0], ce_orig='20', ce_units='eV')
    p = n1_proxy(nh4)
    assert p is not None and p['mz'] == [100.0, 250.0, 299.5] and p['it'] == [0.1, 1.0, 0.2], p
    assert abs(p['prec'] - (M + PROTON)) < 1e-9 and p['adduct'] == '[M+H]+' and p['n1_src'] == '[M+NH4]+'
    assert p['ce_ev'] == [20.0] and p['instrument'] == 'timsTOF' and nh4['adduct'] == '[M+NH4]+'   # input untouched
    wl = dict(nh4, mz=[100.0, 281.4, 281.5, 283.0], it=[1.0, 0.5, 0.5, 0.9], prec=M + PROTON - H2O, adduct='[M-H2O+H]+')
    p = n1_proxy(wl)
    assert p is not None and p['mz'] == [100.0, 281.4] and abs(p['prec'] - (M + PROTON)) < 1e-9, p
    for ad in ('[M+Na]+', '[M+K]+', '[M-2H2O+H]+', '[M+H]+', '[M-H]-'):
        assert n1_proxy(dict(nh4, adduct=ad)) is None, ad
    assert n1_proxy(dict(nh4, mode='negative')) is None
    assert n1_proxy(dict(nh4, mz=[310.0, 315.0], it=[1.0, 1.0])) is None             # nothing below the cut
    assert n1_proxy(dict(nh4, mz=[100.0], it=[0.0])) is None                           # no positive intensity
    h = dict(nh4, adduct='[M+H]+', prec=M + PROTON, mz=[100.0, 299.5, 299.6, 301.0], it=[1.0, 1.0, 1.0, 1.0])
    c = h_cut(h)
    assert c is not None and c['mz'] == [100.0, 299.5] and c['prec'] == h['prec'] and c['adduct'] == '[M+H]+', c
    assert h_cut(nh4) is None
    items = [dict(mid='np:X', cands=['A', 'B'], spectra=[h, nh4, wl, dict(h, mode='negative', adduct='[M-H]-'),
                                                        dict(h, adduct='[M+Na]+'), dict(h, adduct='[M+K]+')])]
    v, st = build_variants(items)
    assert [s['sid'] for s in v[0]['spectra']] == ['0:H', '0:Hcut', '1:NH4p', '2:WLp', '4:Na'], v
    assert st == dict(H=1, Hcut=1, NH4p=1, WLp=1, Na=1), st
    # random tie-break expected RR
    assert abs(rr_random_tb([0.5, 0.9, 0.5, 0.1]) - (1 / 2 + 1 / 3) / 2) < 1e-12
    assert rr_random_tb([None, 0.2, 0.1]) is None and rr_random_tb([0.2, None, 0.1]) == 1.0
    assert abs(rr_random_tb([0.0, 0.0, 0.0, 0.0]) - rr_rand(4)) < 1e-12
    assert rr_truth_first([0.0, 0.0, 0.0, 0.0]) == 1.0 and abs(rr_split([0.0, 0.0, 0.0]) - 0.5) < 1e-12
    assert abs(rr_rand(3) - (1 + 0.5 + 1 / 3) / 3) < 1e-12
    assert covered([0.1, None, 0.2]) and not covered([0.1, None]) and not covered([None, 0.1, 0.2])
    # aggregation: mean over the arm's spectra, None-aware; N1A tag resolution
    mo = {'cands': ['A', 'B', 'C'], 'spec': {
        '0:H': dict(tag='H', nb=3, mean=[0.2, 0.4, None], merged=[0.3, 0.1, None]),
        '1:H': dict(tag='H', nb=1, mean=[0.4, None, None], merged=[0.4, None, None]),
        '2:NH4p': dict(tag='NH4p', nb=1, mean=[0.9, 0.1, 0.5], merged=[0.9, 0.1, 0.5])}}
    am = arm_scores(mo, ('H',), 'mean')
    assert len(am) == 3 and np.allclose(am[:2], [0.3, 0.4]) and am[2] is None, am
    assert np.allclose(arm_scores(mo, ('H',), 'merged')[:2], [0.35, 0.1])
    assert arm_tags('N1A', dict(has_H=True)) == (('H',), 'mean')
    assert arm_tags('N1A', dict(has_H=False)) == (('NH4p', 'WLp'), 'mean')
    assert arm_tags('N1A_D', dict(has_H=False)) == (('NH4p', 'WLp'), 'merged')
    # end-to-end on two synthetic molecules
    its = [dict(mid='np:X', cands=['A', 'B', 'C'], spectra=[dict(tag='H'), dict(tag='NH4p')]),
           dict(mid='np:Y', cands=['A', 'B', 'C'], spectra=[dict(tag='NH4p')]),
           dict(mid='e180:Z', cands=['A', 'B'], spectra=[dict(tag='H')])]
    out = {'np:X': mo, 'np:Y': {'cands': ['A', 'B', 'C'], 'spec': {'0:NH4p': dict(tag='NH4p', nb=1, mean=[0.1, 0.5, 0.0], merged=[0.1, 0.5, 0.0])}}}
    rows = molecule_table(its, out, done={'np:X', 'np:Y'})
    assert [r['mid'] for r in rows] == ['np:X', 'np:Y']
    x, y = rows
    assert abs(x['rr_A_H'] - 0.5) < 1e-12 and x['rr_B_NH4'] == 1.0 and x['rr_N1A'] == x['rr_A_H'] and x['has_merged_H']
    assert y['rr_A_H'] is None and abs(y['rr_N1A'] - 0.5) < 1e-12 and not y['has_H']
    p = paired(rows, 'A_H', 'B_NH4')
    assert p['n'] == 1 and abs(p['delta'] - 0.5) < 1e-12
    f = filled_delta(rows, 'A_H', 'N1A')
    assert f['n'] == 2 and abs(f['delta'] - (0.5 - rr_rand(3)) / 2) < 1e-12
    g = gates(rows)                                          # A lift < 0 here (0.5 vs rand 0.611)
    assert g['N1_NH4']['verdict'].startswith('UNDEFINED') and g['N1_WL']['verdict'] == 'NO DATA', g['N1_NH4']['verdict']
    assert g['I14b']['verdict'] == 'NO DATA'

    def row(s, a, b, d, mh=True):
        return dict(mid=f'{s}:{a}{b}{d}', set=s, rand=0.2, rr_A_H=a, rr_B_NH4=b, rr_A_Hcut=None, rr_C_WL=None,
                    rr_D_Hmerged=d, has_merged_H=mh)
    gk = gates([row('np', 1.0, 0.5, 1.0), row('np', 0.6, 0.4, 0.6), row('e180', 1.0, None, 1.0)])   # ratio 0.25/0.6
    assert gk['N1_NH4']['verdict'] == 'KILL' and abs(gk['N1_NH4']['paired']['ratio'] - 0.25 / 0.6) < 1e-12
    assert gk['I14b']['verdict'] == 'REJECT' and gk['I14b']['e180']['delta'] == 0.0      # +0.01 needed on e180
    gp = gates([row('np', 1.0, 0.9, 1.0), row('np', 0.6, 0.6, 0.5), row('e180', 0.5, None, 1.0)])   # ratio 1.1/1.2
    assert gp['N1_NH4']['verdict'] == 'PASS' and gp['I14b']['verdict'] == 'REJECT'          # np merged delta < 0
    ga = gates([row('np', 0.5, 0.5, 0.5), row('e180', 0.5, None, 0.52)])
    assert ga['I14b']['verdict'] == 'ADOPT' and abs(ga['I14b']['e180']['delta'] - 0.02) < 1e-12
    b = blind_report(rows)
    assert b['n_blind'] == 1 and b['n_blind_proxy_covered'] == 1
    sc = score_corr({'m': {'a': 1.0, 'b': 2.0, 'c': 3.0}}, {'m': {'a': 2.0, 'b': 4.0, 'c': 6.5}})
    assert sc['n_mols'] == 1 and sc['pearson'] > 0.99 and abs(sc['spearman_mean'] - 1.0) < 1e-12
    return 'glb_core selftest ok (proxy NH4/WL/Hcut, variants, random tie-break RR, aggregation, paired, gates, blind)'
