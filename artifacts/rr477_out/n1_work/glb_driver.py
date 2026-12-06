#!/usr/bin/env python
"""casmi26 kdev_glbench_n1 -- GLACIER bench driver (runs in its OWN process, like gl_runner.py).

Imports the attached casmi26-glacier gl_runner.py as a module and reuses ITS environment setup (offline wheel site,
shims, RDKit 2025.03 check), model loading, batched Predictor (canonical-SMILES dedupe, OOM split, fail-fast), query
cleaning, CE bucketing, summed-CE merge() and entropy similarity. The 'mean' mode calls gl_runner.score_molecule on
one spectrum at a time, so a molecule's mean over its [M+H]+ spectra is exactly the production gl_ex_mean.
Added: per-spectrum output, and the I14b 'merged' mode (a merged-CE eV spectrum = >= 2 distinct CE buckets is
predicted at each bucket and the predictions are merge()d like the SUM_CE path; single-CE / NCE / no-CE spectra:
merged = mean).

usage: python glb_driver.py <gl_pkg> <in.json> <out.json> [--device cuda] [--budget S] [--site DIR] [--wheels DIR]
                            [--bs 32] [--chunk-jobs 3000] [--fake]
in.json : [{"mid", "cands": [smiles], "spectra": [{"sid", "tag", "mz", "it", "prec", "adduct", "mode", "instrument",
            "ce_ev", "ce_orig", "ce_units"}]}]
out.json: {mid: {"cands": [smiles], "spec": {sid: {"tag", "nb", "mean": [sim|null], "merged": [sim|null]}}}}
          (lists aligned with "cands"; null = rejected SMILES / failed prediction)
out.json.meta.json: status, counts, timings, versions, errors, "done" = molecules fully scored (input order).
--fake: no torch / model / wheel site (local dry run): deterministic pseudo-random predictions, SMILES accepted as is.
"""
import os, sys, json, time, math, argparse, traceback, hashlib, importlib.util

sys.dont_write_bytecode = True
NEED = ('setup_env', 'load_model', 'Predictor', 'smiles_ok', '_CANON', 'molecule_jobs', 'score_molecule',
        'prep_spectrum', 'prep_query', 'entropy_sim', 'merge', 'post', 'ce_bucket', 'spectrum_ce', 'is_covered',
        'instr_token', 'SUM_CE', 'FLOOR', 'TOPK', 'POWER', 'ENTW', 'TOL', 'PPM', 'write_json', 'Log')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_gl(pkg):
    """gl_runner.py of the package as a module (no side effects beyond its imports: numpy, numba)."""
    spec = importlib.util.spec_from_file_location('gl_runner', os.path.join(pkg, 'gl_runner.py'))
    G = importlib.util.module_from_spec(spec)
    sys.modules['gl_runner'] = G
    spec.loader.exec_module(G)
    miss = [n for n in NEED if not hasattr(G, n)]
    if miss:
        raise RuntimeError(f'gl_runner API differs from the one this driver was written for: missing {miss}')
    return G


# ------------------------------------------------------------------------------------------- per-spectrum plan ----
def merged_buckets(G, sp):
    """I14b: sorted distinct CE buckets of a merged-CE eV spectrum when there are >= 2, else None."""
    if sp.get('ce_units') == 'NCE':
        return None
    b = set()
    for x in sp.get('ce_ev') or []:
        try:
            x = float(x)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x):
            cb = G.ce_bucket(x)
            if math.isfinite(cb):
                b.add(float(cb))
    return sorted(b) if len(b) >= 2 else None


def spec_plan(G, sp):
    """None if gl_runner would not score this spectrum, else {'entry': molecule_plan entry, 'mb': buckets|None}."""
    if not G.is_covered(sp):
        return None
    qm, qp = G.prep_spectrum(sp)
    return dict(entry=(qm, qp, sp['adduct'], G.instr_token(sp), G.ce_bucket(G.spectrum_ce(sp))), mb=merged_buckets(G, sp))


def spec_jobs(G, plan, cands):
    J = set(G.molecule_jobs([plan['entry']], cands))
    if plan['mb']:
        _, _, ad, ins, _ = plan['entry']
        for c in cands:
            for b in plan['mb']:
                J.add((c, ad, ins, b))
    return J


def spec_scores(G, plan, cands, cache):
    """-> (mean {c: sim|None}, merged {c: sim|None}, n_buckets)."""
    mean = G.score_molecule([plan['entry']], cands, cache)
    if not plan['mb']:
        return mean, dict(mean), 1
    qm, qp, ad, ins, _ = plan['entry']
    merged = {}
    for c in cands:
        parts = [cache.get((c, ad, ins, b)) for b in plan['mb']]
        if any(p is None for p in parts):            # = the SUM_CE path: every component must be predicted
            merged[c] = None
            continue
        pr = G.merge(parts)
        pm, pp = G.prep_query(pr[0], pr[1], G.FLOOR, G.TOPK, G.POWER, G.ENTW)
        s = float(G.entropy_sim(qm, qp, pm, pp, G.TOL, G.PPM))
        merged[c] = s if math.isfinite(s) else None
    return mean, merged, len(plan['mb'])


# ------------------------------------------------------------------------------------------------ fake mode ------
class FakePredictor:
    """Same interface as gl_runner.Predictor (predict(jobs, deadline) -> bool, .cache); deterministic random peaks."""

    def __init__(self, G):
        self.G, self.cache = G, {}
        self.n_pred = self.n_fail = self.n_feat_fail = 0
        self.t_pred, self.bs = 0.0, 0

    def predict(self, jobs, deadline):
        import numpy as np
        t0 = time.time()
        for j in sorted(jobs):
            if j in self.cache:
                continue
            if time.time() > deadline:
                self.t_pred += time.time() - t0
                return False
            c = self.G._CANON.get(j[0], (None,))[0]
            if c is None:
                self.cache[j] = None
                continue
            r = np.random.default_rng(int(hashlib.md5(repr((c, j[1], j[2], float(j[3]))).encode()).hexdigest()[:8], 16))
            mz = np.round(r.uniform(40.0, 400.0, 25), 2)
            o = self.G.post(np.stack([mz, r.uniform(0.05, 1.0, 25)], 1).astype(np.float32))
            self.cache[j] = (o[0].astype(np.float64), o[1].astype(np.float64))
            self.n_pred += 1
        self.t_pred += time.time() - t0
        return True


def fake_smiles_ok(G):
    def ok(smi):
        good = isinstance(smi, str) and bool(smi)
        G._CANON[smi] = (smi if good else None, max(1, len(smi) // 2) if good else 0, '' if good else 'empty')
        return good, ('' if good else 'empty')
    return ok


# ------------------------------------------------------------------------------------------------- self-test -----
def selftest(G):
    """Forced unit test of the merged-CE logic on a synthetic cache (no model); run by the notebook before the GPU
    job and by the local build."""
    import numpy as np
    sp = dict(mz=[50.0, 80.0, 120.0, 150.5], it=[0.2, 1.0, 0.5, 0.3], prec=151.0, adduct='[M+H]+', mode='positive',
              instrument='timsTOF', ce_ev=[20.0, 40.0, 60.0], ce_orig='20,40,60', ce_units='eV')
    p = spec_plan(G, sp)
    assert p is not None and p['mb'] == [20.0, 40.0, 60.0], p
    assert p['entry'][2:] == ('[M+H]+', 'QTOF', 40.0), p['entry'][2:]
    cands = ['CCO', 'CCC']
    J = spec_jobs(G, p, cands)
    assert J == {(c, '[M+H]+', 'QTOF', b) for c in cands for b in (20.0, 40.0, 60.0)}, J
    rng = np.random.default_rng(0)
    cache = {}
    for j in sorted(J):
        mz = np.sort(rng.choice([50.0, 80.0, 120.0, 150.5, 60.0, 99.0], 4, replace=False))
        cache[j] = (mz.astype(np.float64), rng.uniform(0.1, 1.0, 4).astype(np.float64))
    cache[('CCC', '[M+H]+', 'QTOF', 60.0)] = None
    mean, merged, nb = spec_scores(G, p, cands, cache)
    assert nb == 3 and merged['CCC'] is None and mean['CCC'] is not None and mean['CCO'] is not None, (mean, merged)
    pr = G.merge([cache[('CCO', '[M+H]+', 'QTOF', b)] for b in (20.0, 40.0, 60.0)])
    qm, qp = G.prep_spectrum(sp)
    pm, pp = G.prep_query(pr[0], pr[1], G.FLOOR, G.TOPK, G.POWER, G.ENTW)
    assert abs(merged['CCO'] - float(G.entropy_sim(qm, qp, pm, pp, G.TOL, G.PPM))) < 1e-12
    pm, pp = G.prep_query(*cache[('CCO', '[M+H]+', 'QTOF', 40.0)], G.FLOOR, G.TOPK, G.POWER, G.ENTW)
    assert abs(mean['CCO'] - float(G.entropy_sim(qm, qp, pm, pp, G.TOL, G.PPM))) < 1e-12
    p1 = spec_plan(G, dict(sp, ce_ev=[40.0]))                         # single CE: merged == mean
    m1, g1, n1 = spec_scores(G, p1, cands, cache)
    assert p1['mb'] is None and n1 == 1 and m1 == g1 and abs(m1['CCO'] - mean['CCO']) < 1e-12
    assert merged_buckets(G, dict(sp, ce_ev=[20.0, 21.0])) is None    # same bucket twice
    assert merged_buckets(G, dict(sp, ce_ev=[0.0, 20.0])) == [5.0, 20.0]
    assert merged_buckets(G, dict(sp, ce_units='NCE', ce_orig='20,40')) is None
    assert merged_buckets(G, dict(sp, ce_ev=[])) is None
    assert spec_plan(G, dict(sp, adduct='[M+NH4]+')) is None and spec_plan(G, dict(sp, mode='negative')) is None
    pn = spec_plan(G, dict(sp, ce_ev=[]))                              # no CE: SUM_CE jobs, merged == mean
    assert pn['mb'] is None and spec_jobs(G, pn, ['CCO']) == {('CCO', '[M+H]+', 'QTOF', c) for c in G.SUM_CE}
    return 'glb_driver selftest ok (merged-CE buckets, jobs, merge == SUM_CE path, single-CE identity, coverage)'


# ------------------------------------------------------------------------------------------------------ main -----
def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('pkg'); ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--budget', type=float, default=0.0)
    ap.add_argument('--site', default='/tmp/glb_site')
    ap.add_argument('--wheels', default=None)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--chunk-jobs', type=int, default=3000)
    ap.add_argument('--fake', action='store_true')
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    if not a.fake:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')   # = gl_runner.main (deterministic torch)
    t_start = time.time()
    deadline = t_start + a.budget if a.budget > 0 else float('inf')
    meta = dict(model='glacier-bench', status='init', fake=a.fake, n_mols=0, n_mols_done=0, n_spec=0, n_spec_covered=0,
                n_spec_merged=0, n_jobs=0, errors=[], done=[])
    G = None
    result = {}

    def write(status=None):
        if status:
            meta['status'] = status
        meta['seconds'] = round(time.time() - t_start, 2)
        tmp = a.out + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(result, f, allow_nan=False)
        os.replace(tmp, a.out)
        with open(a.out + '.meta.json.tmp', 'w') as f:          # atomic too: a kill mid-write never leaves bad JSON
            json.dump(meta, f, allow_nan=False)
        os.replace(a.out + '.meta.json.tmp', a.out + '.meta.json')

    def log(*x):
        print(f'[glb {time.time() - t_start:7.1f}s]', *x, file=sys.stderr, flush=True)

    try:
        mols = json.load(open(a.inp))
        meta['n_mols'] = len(mols)
        write()
        G = load_gl(a.pkg)
        meta['gl_runner_sha256'] = sha256(os.path.join(a.pkg, 'gl_runner.py'))
        if a.fake:
            meta['rdkit'] = 'fake'
            G.smiles_ok = fake_smiles_ok(G)
            pred = FakePredictor(G)
            log('FAKE mode: pseudo-random predictions, no model')
        else:
            ns = argparse.Namespace(pkg=a.pkg, site=a.site, wheels=a.wheels, any_rdkit=False)
            meta['rdkit'] = G.setup_env(ns, log)
            import torch
            meta['torch'] = torch.__version__
            dev = a.device
            if dev.startswith('cuda') and not torch.cuda.is_available():
                log('cuda unavailable -> cpu'); dev = 'cpu'
            meta['device'] = dev
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.benchmark = False
            model = G.load_model(os.path.abspath(a.pkg), dev, log)
            pred = G.Predictor(model, dev, a.bs, log)
            log(f'model loaded on {dev} (rdkit {meta["rdkit"]}, torch {torch.__version__}, numba {G.HAVE_NUMBA})')
        meta['t_load'] = round(time.time() - t_start, 2)
        okc = {}
        chunk, chunk_jobs = [], set()

        def flush():
            nonlocal chunk, chunk_jobs
            if not chunk:
                return True
            t0 = time.time()
            if not pred.predict(chunk_jobs, deadline):
                return False
            for mid, cands, plans in chunk:
                spec = {}
                for sid, tag, pl in plans:
                    try:
                        mean, merged, nb = spec_scores(G, pl, cands, pred.cache)
                    except Exception as e:
                        meta['errors'].append(f'{mid} {sid}: score {repr(e)[:200]}')
                        continue
                    spec[sid] = dict(tag=tag, nb=nb, mean=[mean.get(c) for c in result[mid]['cands']],
                                     merged=[merged.get(c) for c in result[mid]['cands']])
                result[mid]['spec'] = spec
                meta['done'].append(mid)
            meta['n_mols_done'] = len(meta['done'])
            write()
            log(f'chunk: {len(chunk)} mols {len(chunk_jobs)} jobs {time.time() - t0:.1f}s '
                f'({meta["n_mols_done"]}/{meta["n_mols"]} mols done, {pred.n_pred} predictions)')
            chunk, chunk_jobs = [], set()
            return True

        stopped = False
        for mol in mols:
            mid = str(mol['mid'])
            allc = list(dict.fromkeys(mol.get('cands') or []))
            result[mid] = dict(cands=allc, spec={})
            for c in allc:
                if c not in okc:
                    okc[c], why = G.smiles_ok(c)
                    if not okc[c] and sum(1 for v in okc.values() if not v) <= 5:
                        meta['errors'].append(f'smiles rejected ({why}): {str(c)[:100]}')
            cands = [c for c in allc if okc[c]]
            plans = []
            for sp in mol.get('spectra') or []:
                meta['n_spec'] += 1
                try:
                    pl = spec_plan(G, sp)
                except Exception as e:
                    meta['errors'].append(f'{mid} {sp.get("sid")}: plan {repr(e)[:200]}')
                    continue
                if pl is None:
                    continue
                meta['n_spec_covered'] += 1
                meta['n_spec_merged'] += int(bool(pl['mb']))
                plans.append((sp['sid'], sp.get('tag'), pl))
            if not cands or not plans:
                meta['done'].append(mid)                         # nothing GLACIER could score: done, empty
                continue
            J = set()
            for _, _, pl in plans:
                J |= spec_jobs(G, pl, cands)
            meta['n_jobs'] += len(J)
            chunk.append((mid, cands, plans))
            chunk_jobs |= J
            if len(chunk_jobs) >= a.chunk_jobs and not flush():
                stopped = True
                break
        if not stopped and not flush():
            stopped = True
        meta.update(n_pred=pred.n_pred, n_pred_fail=pred.n_fail, n_feat_fail=pred.n_feat_fail, t_pred=round(pred.t_pred, 2),
                    pred_per_s=round(pred.n_pred / max(pred.t_pred, 1e-9), 2), bs_final=pred.bs,
                    n_bad_smiles=sum(1 for v in okc.values() if not v), n_mols_done=len(meta['done']))
        if not a.fake and meta.get('device', '').startswith('cuda'):
            import torch
            meta['max_mem_gb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        write('budget' if stopped else 'ok')
        log('status', meta['status'], {k: meta[k] for k in ('n_mols', 'n_mols_done', 'n_spec_covered', 'n_spec_merged',
                                                            'n_pred', 'n_pred_fail', 'pred_per_s')})
        return 0
    except BaseException as e:                                   # never crash the notebook: status error + partial out
        meta['errors'].append(traceback.format_exc()[-3000:])
        log('ERROR', repr(e)[:300])
        try:
            write('error')
        except Exception:
            return 2
        return 0


if __name__ == '__main__':
    sys.exit(main())
