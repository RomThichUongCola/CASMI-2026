"""Virtual NP tier channel runner (own process: its casmi package is the v3 snapshot, as for the PubChem channel).
Writes a json {molecule_id: {smiles, keys, fz, prior, s, pc, n_window, fz_mean, fz_sd, best_pool_fz, target}}.
usage: python vt_runner.py <v3_code_dir> <v3_models_dir> <pool_dir> <vt_dir> <fold0.pt> <test_parquet> <out_json> <n_workers> <cfg json> <submission.csv or -> [max_mols]
cfg may hold BUDGET_S: molecules not finished after that many seconds are left out of the json (the caller keeps their lists),
and NEURAL: [[checkpoint path, weight], ...] spectrum<->structure scorers (public kit architecture) that re-order the first
NEURAL_K (40) channel candidates (vt_core.neural_rerank). A scorer failure keeps the plain order in the scoring rerun and
raises in a smoke run (max_mols given).
"""
import os, sys, json, time
import numpy as np, pandas as pd

TF_LOGODDS = [0.3349, 0.012, -0.5537, 1.5497, 0.8356, 0.4212, 0.9076, 1.1692, 0.7372, -2.5843, 0.8339, -0.707, -0.4079, -1.5684, -3.6609, -1.2318, -1.8971, -2.153, -1.303, 2.864, 0.7239, 0.5063, 1.513, -1.8454, -0.5629, -2.5182, -0.2552, -1.5874, -1.9209, -1.8493, -1.686, -1.3101, 2.9383, 2.6771, 2.7168, 2.4284, 3.7848, 4.179, 4.0729, 4.0958, 3.4503, 4.0102, 3.9344, 2.7271, 3.4293]

if __name__ == '__main__':
    V3CODE, V3MOD, POOL_DIR, VT_DIR, FOLD0, TEST, OUT, NW, CFG, SUB = sys.argv[1:11]
    MAXM = int(sys.argv[11]) if len(sys.argv) > 11 else 0
    NW = int(NW); CFG = json.loads(CFG); BUDGET = float(CFG.pop('BUDGET_S', 1e9)); STALL = float(CFG.pop('STALL_S', 900))
    NEURAL = CFG.pop('NEURAL', None) or []; NEURAL_K = int(CFG.pop('NEURAL_K', 40))
    if NEURAL:
        CFG['NFP'] = NEURAL_K
    TOWER = {}
    if SUB != '-':
        _s = pd.read_csv(SUB, dtype=str, keep_default_na=False)
        TOWER = {m: [t for t in x.split(';') if t][:25] for m, x in zip(_s.molecule_id, _s.smiles)}
    # NB = dict(edges=json {molecule: [[neighbour, cosine], ...]} (the base's N-1c network), conf=json {molecule: 1} or None, unk=0.25, top=5,
    #           w=re-order weight inside the first NEURAL_K, order=True for the probe that sorts every kept candidate by the neighbour term).
    # Anchors of a molecule = its neighbours' current answers: rank 1 of a confident neighbour (weight cos^4), the top `top` of an
    # unknown one (unk * cos^4 * normalised 1/rank). A failure keeps the plain channel, except in a smoke run or the probe.
    NB = CFG.pop('NB', None); ANCH = {}; NBMAX = {}
    if NB:
        try:
            _E = json.load(open(NB['edges'])); _conf = json.load(open(NB['conf'])) if NB.get('conf') and os.path.isfile(NB['conf']) else {}
            _unk = float(NB.get('unk', 0.25)); _top = int(NB.get('top', 5)); _nc = 0
            for _m, _nbs in _E.items():
                _acc = {}
                for _b, _w in _nbs:
                    _l = TOWER.get(str(_b), [])
                    if not _l:
                        continue
                    if _conf.get(str(_b)):
                        _acc[_l[0]] = _acc.get(_l[0], 0.0) + float(_w) ** 4; _nc += 1
                    elif _unk > 0:
                        _p = 1.0 / np.arange(1, min(_top, len(_l)) + 1); _p = _p / _p.sum()
                        for _x, _pp in zip(_l[:_top], _p):
                            _acc[_x] = _acc.get(_x, 0.0) + _unk * float(_w) ** 4 * float(_pp)
                if _acc:
                    ANCH[str(_m)] = sorted(((w, x) for x, w in _acc.items()), reverse=True)[:40]
                    NBMAX[str(_m)] = max(float(_w) for _b, _w in _nbs if TOWER.get(str(_b)))
            print(f'neighbour anchors: {len(ANCH)} molecules of {len(_E)} with edges, confident links {_nc}, confident molecules {len(_conf)}', flush=True)
        except Exception:
            import traceback; traceback.print_exc()
            if MAXM or NB.get('order'):
                raise
            ANCH = {}; print('NEIGHBOUR ANCHORS FAILED: plain channel kept', flush=True)
    # TAX = dict(fam=vt_fam.npy, bg=fam_bg.npy, names=fam_names.json, lotus=lotus_structure_genus.parquet, conf=json list of SMILES, w, kappa):
    # family profile of this test set's confident identifications; score_f = max(0, log((cnt_f + kappa) / (N*bg_f + kappa))).
    TAX = CFG.pop('TAX', None)
    if TAX:
        try:
            from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
            _names = json.load(open(TAX['names'])); _fid = {n: i for i, n in enumerate(_names)}; _bg = np.load(TAX['bg'])
            _lt = pd.read_parquet(TAX['lotus'], columns=['ik14', 'family']); _lt = _lt[_lt.family.isin(_fid)]
            _fams = _lt.groupby('ik14').family.agg(lambda x: sorted(set(x))).to_dict()
            _cnt = np.zeros(len(_names)); _hit = 0; _conf = json.load(open(TAX['conf']))
            for _smi in _conf:
                _m = Chem.MolFromSmiles(_smi); _k = Chem.MolToInchiKey(_m)[:14] if _m is not None else None
                if _k in _fams and len(_fams[_k]) <= int(TAX.get('max_fam', 15)):   # ubiquitous metabolites carry no taxonomic information
                    _hit += 1
                    for _f in _fams[_k]:
                        _cnt[_fid[_f]] += 1.0 / len(_fams[_k])
            _N = _cnt.sum(); _kap = float(TAX.get('kappa', 5.0))
            _sc = np.maximum(0.0, np.log((_cnt + _kap) / (_N * _bg + _kap))) if _N > 0 else np.zeros(len(_names))   # count-space smoothing: one hit in a rare family gives <= log 2
            _top = np.argsort(-_cnt)[:8]
            print(f'taxonomic profile: {len(_conf)} confident structures, {_hit} in LOTUS with <= {int(TAX.get("max_fam", 15))} families, top families ' +
                  ', '.join(f'{_names[i]} {_cnt[i]:.2f} (score {_sc[i]:.2f})' for i in _top), flush=True)
            assert _hit > 0 or not MAXM, 'no confident structure in LOTUS (smoke)'
            CFG['TAX'] = dict(fam=TAX['fam'], score=[round(float(x), 4) for x in _sc], w=float(TAX.get('w', 0.5))) if _N > 0 else None
            if not CFG['TAX']:
                CFG.pop('TAX')
        except Exception:
            import traceback; traceback.print_exc()
            if MAXM or TAX.get('loud'):
                raise
            CFG.pop('TAX', None); print('TAXONOMIC PROFILE FAILED: plain channel kept', flush=True)
    sys.path.insert(0, V3CODE); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import torch, glob
    import vt_core as vc
    from casmi import fpnet, chem
    T0 = time.time()
    models = sorted(glob.glob(os.path.join(V3MOD, 'fpnet_*.pt')))
    assert len(models) == 2, models
    assert os.path.isfile(FOLD0), FOLD0
    # CPU unless cfg DEVICE says otherwise: in the scoring rerun the GPU may still be held by the pipeline, and a CUDA error in a
    # forward pass would drop every molecule (FPNet logits for 400 molecules take about a minute on CPU)
    dev = CFG.pop('DEVICE', 'cpu')
    if dev == 'cuda' and not torch.cuda.is_available():
        dev = 'cpu'
    bank = fpnet.ModelBank(models + [FOLD0], device=dev)
    bits = np.load(os.path.join(POOL_DIR, 'fp_bits.npy')); nbits = len(bits)
    assert bank.nbits == nbits, (bank.nbits, nbits)
    names = json.load(open(os.path.join(VT_DIR, 'vt_tf_names.json')))
    assert len(names) == len(TF_LOGODDS), (len(names), len(TF_LOGODDS))
    pmass = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['mass']).mass.values.astype(np.float64)
    pfp = np.load(os.path.join(POOL_DIR, 'pool_fp.npy'), mmap_mode='r')
    te = pd.read_parquet(TEST)
    te['nm'] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)
    tasks, extra, KREC = [], {}, {}
    if NEURAL:
        import vt_kit_features as kf
    groups = list(te.groupby('molecule_id', sort=False))
    if MAXM:
        if ANCH:                                 # smoke run: molecules with anchors first, so the neighbour path is exercised
            groups = sorted(groups, key=lambda g: str(g[0]) not in ANCH)
        groups = groups[:MAXM]
    for mid, sub in groups:
        nms = sub.nm.values[np.isfinite(sub.nm.values)]
        if not len(nms):
            continue
        target = float(np.median(nms))
        spectra = []
        for r in sub.itertuples():
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                                mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct,
                                prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                                ce_n=int(len(ce_arr)) if len(ce_arr) else 1))
        spectra = spectra[:16]
        try:
            z = vc.molecule_logits(bank, spectra)
        except Exception as e:
            print('ERROR logits', mid, repr(e), flush=True); z = None
        if z is None:
            continue
        tol = target * 10e-6
        a = np.searchsorted(pmass, target - tol, 'left'); b = np.searchsorted(pmass, target + tol, 'right')
        if b > a:
            F = np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :nbits].astype(np.float64)
            pf = F @ z.astype(np.float64)
            best = float(pf.max()); pmean = float(pf.mean()); npool = int(b - a)
        else:
            best = float('nan'); pmean = float('nan'); npool = 0
        extra[mid] = dict(best_pool_fz=best, pool_fz_mean=pmean, n_pool=npool, target=target)
        if NEURAL:
            recs = []
            for r in sub.itertuples():
                try:
                    pk, npk = kf.peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, 96)
                    mt, ai = kf.metadata(r.precursor_mz, r.adduct, r.ionization_mode, r.collision_energy_ev)
                except Exception:
                    continue
                recs.append((pk, npk, mt, ai))
            KREC[str(mid)] = recs[:64]
        tasks.append((mid, target, z, TOWER.get(str(mid), []), ANCH.get(str(mid))))
    del bank
    if dev == 'cuda':
        torch.cuda.empty_cache()
    print(f'logits for {len(tasks)} molecules {time.time()-T0:.0f}s on {dev}', flush=True)
    res = {}; nfail = 0
    import multiprocessing as mp
    ctx = mp.get_context('fork' if sys.platform != 'win32' else 'spawn')
    with ctx.Pool(NW, initializer=vc.init_worker, initargs=(VT_DIR, os.path.join(POOL_DIR, 'fp_bits.npy'),
                                                            os.path.join(POOL_DIR, 'pool_meta.parquet'), V3CODE, TF_LOGODDS, CFG)) as P:
        it = P.imap_unordered(vc.score_one_safe, tasks, chunksize=1)
        for k in range(len(tasks)):
            try:                                 # STALL_S without any result = a lost worker: the finished molecules are kept
                mid, d = it.next(timeout=max(1.0, min(STALL, BUDGET - (time.time() - T0))))
            except mp.TimeoutError:
                print(f'  BUDGET {BUDGET:.0f}s or stall {STALL:.0f}s reached after {k}/{len(tasks)} molecules', flush=True); P.terminate(); break
            if d is None:
                nfail += 1; continue
            res[str(mid)] = dict(**d, **extra[mid])
            if (k + 1) % 25 == 0 or k + 1 == len(tasks):
                print(f'  virtual tier {k+1}/{len(tasks)} {time.time()-T0:.0f}s', flush=True)
    NF = {m: (d.pop('nfp', None), d.pop('nfp_ok', None)) for m, d in res.items()}
    NBW = float(NB.get('w', 0.0)) if NB and ANCH else 0.0
    if NB:
        _nz = sum(1 for d in res.values() if any(x > 0 for x in d.get('nb') or []))
        print(f'neighbour term non-zero for {_nz}/{len(res)} molecules ({sum(1 for m in res if m in ANCH)} had anchors)', flush=True)
        if MAXM and ANCH:
            assert _nz >= 1, 'smoke run: no molecule got a neighbour term'
    if NEURAL and res:
        try:
            from vt_kit_model import SpectrumCandidateModel
            tn = time.time(); nets = []
            for path, w in NEURAL:
                cdir = os.path.dirname(path)
                kc = next(json.load(open(os.path.join(cdir, c))) for c in ('config_used.json', 'config.json') if os.path.isfile(os.path.join(cdir, c)))
                net = SpectrumCandidateModel(kc).to(dev)
                net.load_state_dict(torch.load(path, map_location=dev, weights_only=True)['state_dict']); net.eval()
                nets.append((net, kc, float(w)))
            nre = top_moved = 0
            with torch.inference_mode():
                for m, d in res.items():
                    fpk, okf = NF[m]; recs = KREC.get(m) or []
                    if fpk is None or not recs or sum(okf) < 2:
                        continue
                    F = torch.as_tensor(np.unpackbits(fpk, axis=1)[:, :2048].astype(np.float32), device=dev)
                    T = [torch.as_tensor(np.array([r[j] for r in recs]), device=dev) for j in range(4)]
                    okm = np.asarray(okf, bool); scores = []
                    for net, kc, w in nets:
                        zq, pq = net.encode_spectra(T[0].float(), T[1].long(), T[2].float(), T[3].long())
                        zq, pq = zq.mean(0), pq.mean(0)
                        sc = ((net.encode_molecules(F) @ zq) / kc['temperature'] + kc['fp_score_weight'] * (F @ pq) / kc['fp_bits']).cpu().numpy().astype(np.float64)
                        sc[~okm] = np.nan; scores.append(sc)
                    first = d['smiles'][0]; wts = [w for _, _, w in nets]
                    if NBW and len(d.get('nb') or []) == len(d['smiles']) and any(x > 0 for x in d['nb']):
                        # neighbour term as one more re-order score; a weak best link counts less (train check 11-16: linked truths are
                        # similar mostly above cosine 0.8): weight * min(1, (best cosine / 0.9)^4)
                        scores.append(np.asarray(d['nb'], np.float64)); wts = wts + [NBW * min(1.0, (NBMAX.get(m, 0.6) / 0.9) ** 4)]
                    vc.neural_rerank(d, scores, wts, NEURAL_K)
                    nre += 1; top_moved += d['smiles'][0] != first
            print(f'neural rerank {nre}/{len(res)} molecules, top-1 changed {top_moved}, {len(nets)} scorers, {time.time()-tn:.0f}s on {dev}', flush=True)
        except Exception:
            import traceback; traceback.print_exc()
            if MAXM:
                raise
            print('NEURAL RERANK FAILED: plain channel order kept', flush=True)
    if NB and NB.get('order'):
        print('neighbour order probe: re-ordered', sum(bool(vc.nb_order(d)) for d in res.values()), 'molecules', flush=True)
    json.dump(res, open(OUT, 'w'))
    nw = np.array([v['n_window'] for v in res.values()]) if res else np.zeros(1)
    print('vt_runner done', len(res), f'failed {nfail}', f'window median {np.median(nw):.0f} mean {nw.mean():.0f} max {nw.max():.0f}', f'{time.time()-T0:.0f}s', flush=True)
