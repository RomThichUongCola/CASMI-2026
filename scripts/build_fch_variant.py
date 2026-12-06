"""Overlay: kênh LỌC CÔNG THỨC + chấm bằng mảnh phổ, chèn vào danh sách cuối.

Cơ chế duy nhất có dấu dương trong các phép đo offline (kernel `c2-formula-ret`):
  - quét cửa sổ ±10 ppm trong bể PubChem (106 triệu), giải mã SMILES,
  - GIỮ các cấu trúc trùng CÔNG THỨC với truy vấn (công thức suy từ precursor + adduct),
  - chấm bằng `f_comb_max`, chèn top-K vào vị trí P.
Mô phỏng trên 248 cấu trúc Class-2 thật: +0,0031 MRR (P=8, K=5) ⇒ ước +0,001 LB.

Đây KHÔNG phải kỳ vọng thắng; đây là phép thử xem đo offline có ánh xạ sang LB không.

Dùng:
    uv run python -I scripts/build_fch_variant.py
    kaggle kernels push -p kaggle/fork-fch
"""

from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.environ.get("FCH_SRC") or os.path.join(ROOT, "kaggle", "fork-m477")
NB_FILE = os.environ.get("FCH_NB", "notebook.ipynb")
DST = os.environ.get("FCH_OUT") or os.path.join(ROOT, "kaggle", "fork-fch")
KID = os.environ.get("FCH_ID", "cngnguynhuuz/casmi26-fork-fch")
POS = int(os.environ.get("FCH_POS", "8"))
K = int(os.environ.get("FCH_K", "5"))
PPM = float(os.environ.get("FCH_PPM", "10"))
MAXC = int(os.environ.get("FCH_MAXC", "40000"))
BUDGET = int(os.environ.get("FCH_BUDGET_S", "3000"))

RR = open(os.path.join(ROOT, "kaggle", "rrpack", "rr_features_runtime.py"), encoding="utf-8").read()

CELL = r'''
# ===== fch overlay: kênh lọc CÔNG THỨC từ bể PubChem, chèn top-K ở vị trí P =====
_RR_SRC = r''' + "'''" + RR.replace("'''", "\\'\\'\\'") + "'''" + r'''
def _fch_overlay():
    import glob as _glob, json as _jsonm, os as _os, sys as _sys, time as _t
    import numpy as _np, pandas as _pd
    from rdkit import Chem as _C, RDLogger as _RL
    from rdkit.Chem import rdMolDescriptors as _RDM
    _RL.DisableLog('rdApp.*')
    _t0 = _t.monotonic()
    _aud = dict(status='started', pos=__POS__, k=__K__, inserted=0, processed=0,
                formula_match=0, errors=0, budget_hit=0, seconds=0.0)

    def _find(n):
        h = sorted(_glob.glob('/kaggle/input/**/' + n, recursive=True), key=len)
        return h[0] if h else None

    _mass_p, _off_p, _smi_p = _find('pc_mass.npy'), _find('pc_off.npy'), _find('pc_smiles.npy')
    if not (_mass_p and _off_p and _smi_p):
        _aud['status'] = 'skipped: no pubchem arrays'; return _aud
    _os.makedirs('/kaggle/working/fch', exist_ok=True)
    open('/kaggle/working/fch/rr_features_runtime.py', 'w', encoding='utf-8').write(_RR_SRC)
    _sys.path.insert(0, '/kaggle/working/fch')
    import rr_features_runtime as RR

    _comp = None
    for p in ('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra',
              '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra'):
        if _os.path.exists(_os.path.join(p, 'test.parquet')):
            _comp = p; break
    if _comp is None:
        _aud['status'] = 'skipped: no competition data'; return _aud
    _te = _pd.read_parquet(_os.path.join(_comp, 'test.parquet'))

    _AD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218,
           '[M+NH4]+': 18.033823, '[M+K]+': 38.963158, '[M]+': 0.0, '[M]-': 0.0,
           '[M+CH2O2-H]-': 44.997655, '[M+CH3COO]-': 59.013851, '[M+H-H2O]+': -17.00274,
           '[M+Cl]-': 34.969402}
    _mass = _np.load(_mass_p, mmap_mode='r')
    _off = _np.load(_off_p, mmap_mode='r')
    _smi = _np.load(_smi_p, mmap_mode='r')
    _order = _np.argsort(_np.asarray(_mass, dtype=_np.float64), kind='stable')
    _ms = _np.asarray(_mass, dtype=_np.float64)[_order]
    print(f'[fch] đã sắp xếp PubChem {len(_ms):,}', flush=True)

    def _smiles_at(i):
        a, b = int(_off[i]), int(_off[i + 1])
        if not (0 < b - a <= 400): return None
        return bytes(_np.asarray(_smi[a:b])).decode('utf-8', 'replace')

    def _k14(s):
        m = _C.MolFromSmiles(s)
        if m is None: return None
        try: v = _C.MolToInchiKey(m)
        except Exception: return None
        return v[:14] if v else None

    def _sqrt(it):
        w = _np.sqrt(_np.clip(_np.asarray(it, float), 0, None)); s = w.sum()
        return w / s if s > 0 else w

    _sub = _pd.read_csv('submission.csv', dtype=str, keep_default_na=False)
    _spec = {}
    for r in _te.itertuples(index=False):
        _spec.setdefault(str(r.molecule_id), []).append(dict(
            mz=_np.asarray(r.ms2_mzs, float), it=_sqrt(r.ms2_normalized_intensities),
            prec=float(r.precursor_mz), adduct=str(r.adduct),
            mode=1 if str(r.ionization_mode).lower().startswith('pos') else -1))

    for _i, _row in _sub.iterrows():
        if _t.monotonic() - _t0 > __BUDGET__:
            _aud['budget_hit'] = 1; break
        _mid = str(_row.molecule_id)
        _sp = _spec.get(_mid)
        if not _sp: continue
        _toks = [x for x in str(_row.smiles).split(';') if x]
        if len(_toks) < __POS__: continue
        _nm = []
        for _s in _sp:
            _d = _AD.get(_s['adduct'])
            if _d is not None: _nm.append(_s['prec'] - _d)
        if not _nm: continue
        _target = float(_np.median(_nm))
        _want = None
        try:
            _m0 = _C.MolFromSmiles(_toks[0])
            _want = _RDM.CalcMolFormula(_m0) if _m0 is not None else None
        except Exception:
            _want = None
        _aud['processed'] += 1
        if _want is None: continue
        _have = {_k14(x) for x in _toks}
        _pick = []
        _seen = set()
        for _sh in (0.0, 1.007276):
            _c0 = _target + _sh
            _lo = _c0 * (1 - __PPM__ * 1e-6); _hi = _c0 * (1 + __PPM__ * 1e-6)
            _i0 = int(_np.searchsorted(_ms, _lo, 'left'))
            _i1 = int(_np.searchsorted(_ms, _hi, 'right'))
            if _i1 - _i0 > __MAXC__: _i1 = _i0 + __MAXC__
            for _j in range(_i0, _i1):
                _s = _smiles_at(int(_order[_j]))
                if _s is None or _s in _seen: continue
                _seen.add(_s)
                _m = _C.MolFromSmiles(_s)
                if _m is None: continue
                try:
                    if _RDM.CalcMolFormula(_m) != _want: continue
                except Exception:
                    continue
                _k = _k14(_s)
                if _k is None or _k in _have: continue
                _inf = RR.frag_info(_s)
                if _inf is None: continue
                _masses, _mm, _nf, _nr, _pairs = _inf
                try:
                    _fe = RR.features_for(_masses, _pairs, _sp, ppm=__PPM__)
                except Exception:
                    continue
                _pick.append((float(_fe.get('f_comb_max', 0.0)), _s))
                if len(_pick) >= 400: break
            if len(_pick) >= 400: break
        _aud['formula_match'] += len(_pick)
        if not _pick: continue
        _pick.sort(key=lambda t: -t[0])
        _add = [s for _sc, s in _pick[:__K__]]
        if not _add: continue
        _out = _toks[:__POS__ - 1] + _add + _toks[__POS__ - 1:]
        _seen2 = []; _res = []
        for _x in _out:
            _k = _k14(_x)
            if _k and _k in _seen2: continue
            if _k: _seen2.append(_k)
            _res.append(_x)
        if len(_res) < len(_toks):
            for _x in _toks:
                if _x not in _res: _res.append(_x)
        if _res[:25] != _toks[:25]:
            _sub.at[_i, 'smiles'] = ';'.join(_res[:25])
            _aud['inserted'] += 1
    _aud['seconds'] = round(_t.monotonic() - _t0, 1)
    _sub.to_csv('submission.csv', index=False)
    _jsonm.dump(_aud, open('fch_overlay.json', 'w'), indent=1)
    print('[fch] overlay', _aud, flush=True)
    return _aud

try:
    _fch_overlay()
except Exception as _e:
    import traceback as _tb
    _tb.print_exc()
    print('[fch] overlay FAILED', repr(_e), flush=True)
'''

CELL = CELL.replace("__POS__", str(POS)).replace("__K__", str(K))
CELL = CELL.replace("__PPM__", str(PPM)).replace("__MAXC__", str(MAXC))
CELL = CELL.replace("__BUDGET__", str(BUDGET))

nb = json.load(open(os.path.join(SRC, NB_FILE)))
nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {},
                    "outputs": [], "source": CELL.splitlines(keepends=True)})
os.makedirs(DST, exist_ok=True)
json.dump(nb, open(os.path.join(DST, "notebook.ipynb"), "w", encoding="utf-8"),
          ensure_ascii=False)

meta = json.load(open(os.path.join(SRC, "kernel-metadata.json")))
meta["id"] = KID
meta["title"] = KID.split("/")[-1].replace("-", " ")
meta["code_file"] = "notebook.ipynb"
meta.pop("id_no", None)
ds = [d for d in meta["dataset_sources"] if d]
if "ahmedberatozer/casmi26-pubchem-tier" not in ds:
    ds.append("ahmedberatozer/casmi26-pubchem-tier")
meta["dataset_sources"] = ds
json.dump(meta, open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print("wrote", DST, f"| POS {POS} K {K} ppm {PPM} | datasets {len(ds)}")
