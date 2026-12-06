"""Kênh Class-3 CÓ CHẤM: chọn ứng viên sinh bằng mô hình phổ->fingerprint (fz = cfp @ z).

Vì sao: bản chèn "ứng viên sinh đầu tiên" cho 0,462 (< nền 0,464). `derive()` sinh ~90 ứng viên,
recall của cả tập là 58-78% nhưng phần tử đứng đầu thì không. Ở đây chấm từng ứng viên bằng đúng
công thức engine dùng cho ứng viên bể:
    z = 0.5 * (logits_từ_phổ_đơn.mean(0) + logits_từ_phổ_gộp.mean(0))
    score(candidate) = unpackbits(raw_fingerprint(smiles))[bits] @ z
rồi chèn ứng viên điểm cao nhất vào hạng POS khi lib_max < TAU.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "kaggle", "submit-pubv28")
DST = os.environ.get("C3_OUT") or os.path.join(ROOT, "kaggle", "submit-pubv28-c3sc")
C3_ID = os.environ.get("C3_ID", "cngnguynhuuz/casmi26-sub-c3sc")

LIB_TAU = float(os.environ.get("C3_LIB_TAU", "0.9"))
K = int(os.environ.get("C3_K", "20"))
CAP = int(os.environ.get("C3_CAP", "300"))
POS = int(os.environ.get("C3_POS", "3"))
N_INS = int(os.environ.get("C3_INSERTS", "1"))
BUDGET = int(os.environ.get("C3_BUDGET_S", "2400"))

CELL = r'''
# ---- Class-3 channel, SCORED: pick generated candidate by spectrum->FP model ----
def _c3_scored():
    import glob as _glob, json as _json, time as _time
    import numpy as _np, pandas as _pd, torch as _torch
    from casmi import fpnet as _fpnet, chem as _chem
    from casmi.engine import Engine as _Engine, EngineCfg as _EngineCfg
    from casmi.spectra import merge_spectra as _merge
    _TAU = __TAU__
    _K = __K__
    _CAP = __CAP__
    _POS = __POS__
    _N_INS = __N_INS__
    _BUDGET = __BUDGET__
    _dev = 'cuda' if _torch.cuda.is_available() else 'cpu'
    _paths = sorted(_glob.glob('/kaggle/input/**/fpnet_full1.pt', recursive=True))
    if not _paths:
        _paths = sorted(_glob.glob('/kaggle/input/**/fpnet_*.pt', recursive=True))
    if not _paths:
        print('C3SC: khong tim thay fpnet checkpoint', flush=True)
        return
    _bank = _fpnet.ModelBank([_paths[0]], device=_dev)
    _bits = _np.load('work/fp_bits.npy')
    print('C3SC: bank', _paths[0], '| bits', len(_bits), '| dev', _dev, flush=True)
    _IDENT = globals().get('metric_identity') or (lambda _s: _chem.score_key(_s))
    _eng = _Engine(L, P, tfp, _EngineCfg(generate=True, gen_n_analog=_K, gen_max_total=_CAP,
                                        gen_max_per_parent=60, gen_min_sim=0.3),
                   bank=None, verbose=False)
    _sub = _pd.read_csv('submission.csv', dtype=str, keep_default_na=False)
    _aud = dict(weak_rows=0, processed=0, gen_nonempty=0, scored_candidates=0, inserted=0,
                already_present=0, bank_fail=0, no_vec=0, errors=0, seconds=0.0, best_scores=[])
    _t0 = _time.time()
    for _i, _row in _sub.iterrows():
        if _time.time() - _t0 > _BUDGET:
            _aud['budget_hit'] = 1
            break
        _mid = str(_row.molecule_id)
        _b = BASE.get(_mid) if 'BASE' in globals() else None
        if not _b or len(_b) < 3 or float(_b[2]) >= _TAU:
            continue
        _aud['weak_rows'] += 1
        _toks = [x for x in str(_row.smiles).split(';') if x]
        _ks = [_IDENT(x) for x in _toks]
        try:
            _g = te[te.molecule_id == _row.molecule_id]
            _spectra = []
            for _r in _g.itertuples():
                _ce = getattr(_r, 'collision_energy_ev', None)
                try:
                    _cev = float(_np.mean(_np.atleast_1d(_ce))) if _ce is not None else None
                except Exception:
                    _cev = None
                _spectra.append(dict(mz=_np.asarray(_r.ms2_mzs, _np.float32),
                                     it=_np.asarray(_r.ms2_normalized_intensities, _np.float32),
                                     prec=float(_r.precursor_mz), adduct=str(_r.adduct),
                                     ce=_cev, ce_n=1,
                                     mode=int(1 if str(_r.ionization_mode).lower().startswith('pos') else -1)))
            _nms = _chem.neutral_mass(_g.precursor_mz.values.astype(_np.float64),
                                      _g.adduct.astype(str).values)
            _nms = _nms[_np.isfinite(_nms)]
            if not len(_nms):
                continue
            _tgt = float(_np.median(_nms))
            _analogs = _eng.analogs(_spectra, _tgt, exclude=None)
            _win = P.window(_tgt, 10.0)
            if not len(_win):
                _win = P.window(_tgt, 30.0)
            _gen = _eng.generate(_analogs, _tgt, set(P.key[_c] for _c in _win))
            _aud['processed'] += 1
            if not _gen:
                continue
            _aud['gen_nonempty'] += 1
            # ---- điểm phổ -> fingerprint ----
            _items_s = []
            for _s in _spectra:
                _pm, _pi = _fpnet.prep_peaks(_s['mz'], _s['it'], _s['prec'])
                _ok = _s['ce'] is not None and not _np.isnan(_s['ce'])
                _items_s.append(dict(mz=_pm, it=_pi, prec=_s['prec'],
                                     adduct_ix=_chem.adduct_index(_s['adduct']),
                                     ce=float(_s['ce']) if _ok else 0.0,
                                     ce_known=1.0 if _ok else 0.0,
                                     n_merged=1, mode=float(_s['mode'])))
            _items_m = []
            for _md in (1, -1):
                _grp = [_s for _s in _spectra if _s['mode'] == _md]
                if not _grp:
                    continue
                _mm, _ii = _merge([(_s['mz'], _s['it']) for _s in _grp])
                _prec = float(_np.median([_s['prec'] for _s in _grp]))
                _pm, _pi = _fpnet.prep_peaks(_mm, _ii, _prec)
                _ces = [_s['ce'] for _s in _grp if _s['ce'] is not None and not _np.isnan(_s['ce'])]
                _ads = [_s['adduct'] for _s in _grp]
                _ad = max(set(_ads), key=_ads.count)
                _items_m.append(dict(mz=_pm, it=_pi, prec=_prec,
                                     adduct_ix=_chem.adduct_index(_ad),
                                     ce=float(_np.mean(_ces)) if _ces else 0.0,
                                     ce_known=1.0 if _ces else 0.0,
                                     n_merged=min(len(_grp), 8), mode=float(_md)))
            try:
                _zs, _ = _bank.logits_el(_items_s)
                _zm, _ = _bank.logits_el(_items_m)
                _z = 0.5 * (_zs.mean(0) + _zm.mean(0))
            except Exception as _e:
                _aud['bank_fail'] += 1
                if _aud['bank_fail'] <= 2:
                    print('C3SC bank fail', _mid, repr(_e), flush=True)
                continue
            _scored = []
            _picked = set()
            for _cand in _gen:
                _ck = _cand.get('key')
                if not _ck or not _cand.get('smiles'):
                    continue
                if _ck in _ks:
                    _aud['already_present'] += 1
                    continue
                _fp = _chem.raw_fingerprint(str(_cand['smiles']))
                if _fp is None:
                    _aud['no_vec'] += 1
                    continue
                _vec = _np.unpackbits(_np.packbits(_fp))[:_chem.FP_RAW_BITS][_bits].astype(_np.float32)
                _scored.append((float(_vec @ _z), str(_cand['smiles']), _ck))
                _aud['scored_candidates'] += 1
            if not _scored:
                continue
            _scored.sort(key=lambda _t: -_t[0])
            _picks = []
            for _s, _smi, _ck in _scored:
                if _ck in _picked:
                    continue
                _picked.add(_ck); _picks.append((_s, _smi))
                if len(_picks) >= _N_INS:
                    break
            _aud['best_scores'].append(round(_picks[0][0], 2))
            _head = _toks[:_POS - 1]
            _out = list(_head) + [_smi for _s, _smi in _picks]
            _seen2 = {x for x in _ks[:_POS - 1] if x is not None} | _picked
            for _x, _kx in zip(_toks[len(_head):], _ks[len(_head):]):
                if len(_out) >= 25:
                    break
                if _kx is None or _kx in _seen2:
                    continue
                _seen2.add(_kx); _out.append(_x)
            _sub.at[_i, 'smiles'] = ';'.join(_out)
            _aud['inserted'] += 1
        except Exception as _e:
            _aud['errors'] += 1
            if _aud['errors'] <= 3:
                print('C3SC row error', _mid, repr(_e), flush=True)
    _aud['seconds'] = round(_time.time() - _t0, 1)
    _bs = _aud.pop('best_scores')
    if _bs:
        _aud['best_score_mean'] = round(float(_np.mean(_bs)), 3)
        _aud['best_score_min'] = round(float(_np.min(_bs)), 3)
        _aud['best_score_max'] = round(float(_np.max(_bs)), 3)
    _sub.to_csv('submission.csv', index=False)
    with open('c3_scored.json', 'w') as _f:
        _json.dump(_aud, _f, indent=1)
    print('C3 SCORED', _aud, flush=True)

try:
    _c3_scored()
except Exception as _e:
    import traceback as _tb
    _tb.print_exc()
    print('C3 SCORED FAILED', repr(_e), flush=True)
'''.replace("__TAU__", repr(LIB_TAU)).replace("__K__", str(K)).replace("__CAP__", str(CAP)) \
   .replace("__POS__", str(POS)).replace("__BUDGET__", str(BUDGET)).replace("__N_INS__", str(N_INS))

nb = json.load(open(os.path.join(SRC, "notebook.ipynb")))
os.makedirs(DST, exist_ok=True)
nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                    "source": CELL.splitlines(keepends=True)})
with open(os.path.join(DST, "notebook.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False)

meta = json.load(open(os.path.join(SRC, "kernel-metadata.json")))
meta["id"] = C3_ID
meta["title"] = C3_ID.split("/")[-1]
meta["code_file"] = "notebook.ipynb"
with open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

print("wrote", DST, f"TAU={LIB_TAU} K={K} CAP={CAP} POS={POS} BUDGET={BUDGET}s")
