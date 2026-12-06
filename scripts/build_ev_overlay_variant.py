"""Dựng biến thể Enveda overlay: khớp phổ chính xác với Enveda-180 (CC-BY-4.0).

Sau khi pipeline ghi submission.csv, với mỗi phân tử test:
  - lấy khối lượng trung tính (median từ precursor + adduct)
  - tìm phổ Enveda trong +-10 ppm (fallback 50 ppm), cùng phân cực
  - cosine >= 0.99 -> đặt cấu trúc khớp lên hạng 1
Toàn bộ overlay nằm trong try/except: lỗi overlay KHÔNG được làm kernel ERROR.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "kaggle", "submit-pubv28")
DST = os.path.join(ROOT, "kaggle", "submit-pubv28-ev")
os.makedirs(DST, exist_ok=True)

OVERLAY = r'''
# ---- BEGIN Enveda-180 external reference overlay (CC-BY-4.0, Zenodo 21346580) ----
def _enveda_overlay():
    import glob as _glob, json as _json, os as _os
    import numpy as _np, pandas as _pd
    from casmi import spectra as _spmod
    _EV = sorted(_glob.glob('/kaggle/input/**/ev_mass.npy', recursive=True))
    if not _EV:
        print('ENVEDA OVERLAY: index khong duoc mount -> bo qua', flush=True)
        return
    _D = _os.path.dirname(_EV[0])
    _emass = _np.load(_os.path.join(_D, 'ev_mass.npy'))
    _eoff = _np.load(_os.path.join(_D, 'ev_off.npy'))
    _emz = _np.load(_os.path.join(_D, 'ev_mz.npy'))
    _eit = _np.load(_os.path.join(_D, 'ev_it.npy'))
    _emeta = _pd.read_parquet(_os.path.join(_D, 'ev_meta.parquet'))
    print('ENVEDA OVERLAY: index', len(_emass), 'spectra /', _emeta.key14.nunique(), 'structures', flush=True)

    _IDENT = globals().get('metric_identity') or (lambda _s: chem.score_key(_s))
    _train_keys = set(str(x) for x in L.struct_key) if 'L' in globals() else set()
    _recs = []
    for _mid, _g in te.groupby('molecule_id', sort=False):
        _nms = chem.neutral_mass(_g.precursor_mz.values.astype(_np.float64), _g.adduct.astype(str).values)
        _nms = _nms[_np.isfinite(_nms)]
        if not len(_nms):
            continue
        _t = float(_np.median(_nms))
        _a = _b = 0
        for _ppm in (10.0, 50.0):
            _tol = _t * _ppm * 1e-6
            _a = int(_np.searchsorted(_emass, _t - _tol, 'left'))
            _b = int(_np.searchsorted(_emass, _t + _tol, 'right'))
            if _b > _a:
                break
        _modes = _emeta['mode'].values
        best = (0.0, None)
        for _r in _g.itertuples():
            _mode = 1 if str(_r.ionization_mode).lower().startswith('pos') else -1
            _qm, _qi = _spmod.prep_query(_np.asarray(_r.ms2_mzs, _np.float64),
                                         _np.asarray(_r.ms2_normalized_intensities, _np.float64),
                                         0.002, 256, 1.0, True)
            if len(_qm) == 0:
                continue
            _idx = _np.arange(_a, _b)
            _idx = _idx[_modes[_idx] == _mode]
            if not len(_idx):
                continue
            _sc = _spmod.search(_qm, _qi, _idx, _eoff, _emz, _eit,
                                0.01, 20.0, 0.002, 256, 1.0, True, 0)
            _k = int(_np.argmax(_sc))
            _c = float(_sc[_k])
            if _c > best[0]:
                best = (_c, int(_idx[_k]))
        if best[1] is not None:
            _k = str(_emeta.key14.iloc[best[1]])
            _recs.append(dict(mid=str(_mid), sim=float(best[0]), key14=_k,
                              smiles=str(_emeta.smiles.iloc[best[1]]),
                              in_train=bool(_k in _train_keys), n_window=int(_b - _a)))

    _sub = _pd.read_csv('submission.csv', dtype=str, keep_default_na=False)
    _by_mid = {r['mid']: r for r in _recs if r['sim'] >= 0.99}
    _changed = 0
    for _i, _row in _sub.iterrows():
        _r = _by_mid.get(str(_row.molecule_id))
        if not _r:
            continue
        _k = _IDENT(_r['smiles'])
        if _k is None:
            continue
        _toks = [x for x in str(_row.smiles).split(';') if x]
        _seen = {_k}; _out = [_r['smiles']]
        for _x in _toks:
            _kx = _IDENT(_x)
            if _kx is None or _kx in _seen:
                continue
            _seen.add(_kx); _out.append(_x)
            if len(_out) == 25:
                break
        _new = ';'.join(_out)
        if _new != ';'.join(_toks):
            _sub.at[_i, 'smiles'] = _new
            _changed += 1
    _sub.to_csv('submission.csv', index=False)

    _aud = dict(index_spectra=int(len(_emass)), molecules_scanned=int(te.molecule_id.nunique()),
                matched=len(_recs), changed=_changed,
                ge_090=int(sum(r['sim'] >= 0.90 for r in _recs)),
                ge_095=int(sum(r['sim'] >= 0.95 for r in _recs)),
                ge_099=int(sum(r['sim'] >= 0.99 for r in _recs)),
                ge_099_not_in_train=int(sum(r['sim'] >= 0.99 and not r['in_train'] for r in _recs)),
                per_molecule=_recs)
    with open('enveda_overlay.json', 'w') as _f:
        _json.dump(_aud, _f, indent=1)
    print('ENVEDA OVERLAY', {k: _aud[k] for k in ('molecules_scanned', 'ge_090', 'ge_095', 'ge_099', 'ge_099_not_in_train', 'changed')}, flush=True)

try:
    _enveda_overlay()
except Exception as _e:
    import traceback as _tb
    _tb.print_exc()
    print('ENVEDA OVERLAY FAILED', repr(_e), flush=True)
# ---- END Enveda overlay ----
'''

nb = json.load(open(os.path.join(SRC, "notebook.ipynb")))
nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                    "source": OVERLAY.splitlines(keepends=True)})
with open(os.path.join(DST, "notebook.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False)

meta = json.load(open(os.path.join(SRC, "kernel-metadata.json")))
meta["id"] = "cngnguynhuuz/casmi26-sub-ev"
meta["title"] = "casmi26-sub-ev"
meta["code_file"] = "notebook.ipynb"
ds = [d for d in meta.get("dataset_sources", []) if d != "cngnguynhuuz/enveda180-index"]
ds.append("cngnguynhuuz/enveda180-index")
meta["dataset_sources"] = ds
with open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

print("wrote", DST, "| datasets", len(ds))
