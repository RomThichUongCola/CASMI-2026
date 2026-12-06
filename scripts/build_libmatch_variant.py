"""Overlay: TRA CỨU THƯ VIỆN PHỔ MỞ (GNPS 344k + MassBank 59k + MultiMS2 19k).

Cơ chế khác hẳn mọi thứ đã thử: không mô hình, không xếp lại — chỉ so phổ.
Với một phân tử, lọc thư viện theo CÔNG THỨC của ứng viên hạng nhất, so cosine với
mọi phổ cùng công thức, và nếu khớp đủ mạnh thì chèn cấu trúc đó vào.

Số đo (2026-11-01, kernel `libmatch-train`): 2.000 phổ train có cấu trúc trong thư viện,
đã loại bản ghi trùng (cos>0.999): top-1 0,62, top-5 0,708, MRR 0,659, hạng trung vị 1.

Độ phủ phụ thuộc nguồn: enveda-180 chỉ 1,2% nhưng enveda-np-examples 94,4%.
Đây là đòn đánh cược có kiểm soát: nếu tập ẩn giống enveda-180 thì overlay không đổi gì.

Dùng:
    FCH_SRC=artifacts/public_nb/midx479 FCH_NB=casmi26-midx-exact-dedup-fill-0-479.ipynb \
      uv run python -I scripts/build_libmatch_variant.py
"""

from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.environ.get("FCH_SRC") or os.path.join(ROOT, "artifacts", "public_nb", "midx479")
NB_FILE = os.environ.get("FCH_NB", "casmi26-midx-exact-dedup-fill-0-479.ipynb")
DST = os.environ.get("LBM_OUT") or os.path.join(ROOT, "kaggle", "fork-libmatch")
KID = os.environ.get("LBM_ID", "cngnguynhuuz/casmi26-fork-libmatch")
POS = int(os.environ.get("LBM_POS", "2"))
COS_T = float(os.environ.get("LBM_COS", "0.90"))
PPM = float(os.environ.get("LBM_PPM", "10"))
ADDUCT = os.environ.get("LBM_ADDUCT", "1")

CELL = r'''
# ===== libmatch overlay: TRA CỨU thư viện phổ mở, chèn khi cosine đủ mạnh =====
def _lbm_overlay():
    import glob as _g, json as _jm, os as _o, time as _t
    import numpy as _np, pandas as _pd
    from rdkit import Chem as _C, RDLogger as _RL
    from rdkit.Chem import rdMolDescriptors as _RDM
    _RL.DisableLog('rdApp.*')
    _t0 = _t.monotonic()
    _aud = dict(status='started', lib_rows=0, processed=0, matched=0, inserted=0,
                max_cos=[], seconds=0.0)

    def _find(n):
        h = sorted(_g.glob('/kaggle/input/**/' + n, recursive=True), key=len)
        return h[0] if h else None

    _lp = _find('public_spectra.parquet')
    if not _lp:
        _aud['status'] = 'skipped: no library'; return _aud
    LIB = _pd.read_parquet(_lp)
    _aud['lib_rows'] = len(LIB)
    mzc = [c for c in LIB.columns if 'mz' in c.lower() and 'prec' not in c.lower() and 'err' not in c.lower()]
    itc = [c for c in LIB.columns if ('int' in c.lower() or c.lower().endswith('_it')) and 'point' not in c.lower()]
    MZ, IT = mzc[0], itc[0]
    LIB = LIB[LIB[MZ].notna() & LIB[IT].notna()].reset_index(drop=True)
    print(f'[lbm] thư viện {len(LIB):,} phổ', flush=True)

    def _vec(mz, it):
        mz = _np.asarray(mz, float); it = _np.asarray(it, float)
        if not len(mz):
            return _np.zeros(0), _np.zeros(0)
        w = _np.sqrt(_np.clip(it, 0, None))
        m = mz > 0; mz, w = mz[m], w[m]
        if not len(mz):
            return _np.zeros(0), _np.zeros(0)
        o = _np.argsort(mz); mz, w = mz[o], w[o]
        keep = _np.ones(len(mz), bool)
        for _i in range(1, len(mz)):
            if mz[_i] <= mz[_i - 1] * (1 + 10e-6):
                keep[_i] = False; w[_i - 1] += w[_i]
        mz, w = mz[keep], w[keep]
        s = _np.sqrt((w ** 2).sum())
        return mz, (w / s if s > 0 else w)

    _byf = {}
    for _i, _f in zip(LIB.index, LIB.formula.astype(str)):
        _byf.setdefault(_f, []).append(_i)
    _V = {}
    def _lv(i):
        v = _V.get(i)
        if v is None:
            v = _vec(LIB.at[i, MZ], LIB.at[i, IT]); _V[i] = v
        return v

    def _cos(a, b, ppm=__PPM__):
        am, aw = a; bm, bw = b
        if not len(am) or not len(bm):
            return 0.0
        lo = bm * (1 - ppm * 1e-6); hi = bm * (1 + ppm * 1e-6)
        j0 = _np.searchsorted(am, lo, 'left'); j1 = _np.searchsorted(am, hi, 'right')
        ok = j1 > j0
        if not ok.any():
            return 0.0
        idx = _np.clip(j0, 0, len(am) - 1)
        return float((bw[ok] * aw[idx[ok]]).sum())

    # ---- phổ truy vấn ----
    _te_p = None
    for _c in ('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet',
               '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'):
        if _o.path.exists(_c):
            _te_p = _c; break
    if _te_p is None:
        _te_p = _find('test.parquet')
    _te = _pd.read_parquet(_te_p)
    _q = {}
    for _r in _te.itertuples(index=False):
        _q.setdefault(str(_r.molecule_id), []).append(
            _vec(_r.ms2_mzs, _r.ms2_normalized_intensities))

    _sub_p = '/kaggle/working/submission.csv' if _o.path.exists('/kaggle/working/submission.csv') else 'submission.csv'
    _sub = _pd.read_csv(_sub_p, dtype=str, keep_default_na=False)

    _AD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218,
           '[M+NH4]+': 18.033823, '[M+K]+': 38.963158, '[M]+': 0.0, '[M]-': 0.0,
           '[M+CH2O2-H]-': 44.997655, '[M+CH3COO]-': 59.013851, '[M+H-H2O]+': -17.00274,
           '[M+Cl]-': 34.969402}

    _idx = {str(r.molecule_id): i for i, r in _sub.iterrows()}
    for _mid, _qs in _q.items():
        if _mid not in _idx:
            continue
        _i = _idx[_mid]
        _toks = [x for x in str(_sub.at[_i, 'smiles']).split(';') if x]
        if len(_toks) < 2:
            continue
        _aud['processed'] += 1
        try:
            _m0 = _C.MolFromSmiles(_toks[0])
            _f = _RDM.CalcMolFormula(_m0) if _m0 is not None else None
        except Exception:
            _f = None
        if not _f:
            continue
        _cand = _byf.get(_f, [])
        if not _cand:
            continue
        _best, _bi = 0.0, None
        for _i2 in _cand:
            _v = _lv(_i2)
            for _qu in _qs:
                _s = _cos(_qu, _v)
                if _s > _best:
                    _best, _bi = _s, _i2
            if _best >= 0.999:
                break
        _aud['max_cos'].append(round(_best, 3))
        if _bi is None or _best < __COS_T__:
            continue
        _aud['matched'] += 1
        _smi = str(LIB.at[_bi, 'smiles'])
        _k = None
        try:
            _mm = _C.MolFromSmiles(_smi)
            if _mm is not None:
                _C.RemoveStereochemistry(_mm)
                _vv = _C.MolToInchiKey(_mm); _k = _vv[:14] if _vv else None
        except Exception:
            _k = None
        if _k is None:
            continue
        _have = set()
        for _x in _toks:
            try:
                _xm = _C.MolFromSmiles(_x)
                if _xm is not None:
                    _C.RemoveStereochemistry(_xm)
                    _xv = _C.MolToInchiKey(_xm)
                    if _xv: _have.add(_xv[:14])
            except Exception:
                pass
        if _k in _have:
            continue
        _out = _toks[:__POS__ - 1] + [_smi] + _toks[__POS__ - 1:]
        _seen, _res = [], []
        for _x in _out:
            try:
                _xm = _C.MolFromSmiles(_x)
                _C.RemoveStereochemistry(_xm) if _xm is not None else None
                _xv = _C.MolToInchiKey(_xm) if _xm is not None else None
                _xk = _xv[:14] if _xv else None
            except Exception:
                _xk = None
            if _xk and _xk in _seen:
                continue
            if _xk:
                _seen.append(_xk)
            _res.append(_x)
        if _res[:25] != _toks[:25]:
            _sub.at[_i, 'smiles'] = ';'.join(_res[:25])
            _aud['inserted'] += 1

    _mc = _aud.pop('max_cos')
    _aud['cos_median'] = round(float(_np.median(_mc)), 3) if _mc else None
    _aud['cos_ge_thr'] = int(sum(1 for x in _mc if x >= __COS_T__))
    _aud['seconds'] = round(_t.monotonic() - _t0, 1)
    _sub.to_csv('submission.csv', index=False)
    _jm.dump(_aud, open('libmatch_overlay.json', 'w'), indent=1)
    print('[lbm] overlay', _aud, flush=True)
    return _aud

try:
    _lbm_overlay()
except Exception as _e:
    import traceback as _tb
    _tb.print_exc()
    print('[lbm] overlay FAILED', repr(_e), flush=True)
'''

CELL = (CELL.replace("__POS__", str(POS)).replace("__COS_T__", str(COS_T))
        .replace("__PPM__", str(PPM)))

nb = json.load(open(os.path.join(SRC, NB_FILE)))
nb["cells"] = [c for c in nb["cells"]
               if 'fch overlay' not in ''.join(c.get("source", []))
               and 'glf overlay' not in ''.join(c.get("source", []))]
nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {},
                    "outputs": [], "source": CELL.splitlines(keepends=True)})
os.makedirs(DST, exist_ok=True)
json.dump(nb, open(os.path.join(DST, "notebook.ipynb"), "w", encoding="utf-8"), ensure_ascii=False)

meta = json.load(open(os.path.join(SRC, "kernel-metadata.json")))
meta["id"] = KID
meta["title"] = KID.split("/")[-1].replace("-", " ")
meta["code_file"] = "notebook.ipynb"
meta.pop("id_no", None)
ds = [d for d in meta["dataset_sources"] if d]
if "sergiomalv/casmi-open-msms-spectra" not in ds:
    ds.append("sergiomalv/casmi-open-msms-spectra")
meta["dataset_sources"] = ds
json.dump(meta, open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print("wrote", DST, f"| POS {POS} | cosine >= {COS_T} | datasets {len(ds)}")
