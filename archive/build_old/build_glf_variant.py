"""Overlay: xếp hạng ứng viên ĐỒNG CÔNG THỨC lấy từ PubChem bằng mô hình phổ DỰ ĐOÁN.

Khác kênh `fch` ở đúng một chỗ: bộ chấm. `fch` chấm bằng mảnh phổ (f_comb_max); ở đây
chấm bằng GLACIER — mô hình mà chính notebook nền dùng, nhưng chưa ai đem nó chấm ứng
viên NGOÀI bể.

Số đo (2026-11-01):
  - 68 ca Class-2 mất đáp án, kênh công thức tìm thấy 44.
  - Xếp nhóm đồng phân bằng GLACIER trên phổ timsTOF thật của cuộc thi (miền tập ẩn):
    top-5 0,378, hạng trung vị 8,0 — so với f_comb 0,061 / 55,0.
  - Chiếu lên 248 ca Class-2 có tính chi phí đẩy lùi: +0,0135 MRR ở K=5, P=8.
  - MassBank cho top-5 0,848 nhưng đó là ghi nhớ một phần; dùng số timsTOF mới là thật.

Dùng:
    FCH_SRC=artifacts/public_nb/midx479 FCH_NB=casmi26-midx-exact-dedup-fill-0-479.ipynb \
      uv run python -I scripts/build_glf_variant.py
"""

from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.environ.get("FCH_SRC") or os.path.join(ROOT, "kaggle", "fork-479fch")
NB_FILE = os.environ.get("FCH_NB", "notebook.ipynb")
DST = os.environ.get("GLF_OUT") or os.path.join(ROOT, "kaggle", "fork-glf")
KID = os.environ.get("GLF_ID", "cngnguynhuuz/casmi26-fork-glf")
POS = int(os.environ.get("GLF_POS", "8"))
K = int(os.environ.get("GLF_K", "5"))
PPM = float(os.environ.get("GLF_PPM", "10"))
MAXC = int(os.environ.get("GLF_MAXC", "40000"))
MAXMATCH = int(os.environ.get("GLF_MAXMATCH", "400"))
GLK = int(os.environ.get("GLF_GLK", "60"))
SCAN_BUDGET = int(os.environ.get("GLF_SCAN_S", "2400"))
GL_BUDGET = int(os.environ.get("GLF_GL_S", "3600"))
LIB_TAU = float(os.environ.get("GLF_LIB_TAU", "0.90"))

RR = open(os.path.join(ROOT, "kaggle", "rrpack", "rr_features_runtime.py"), encoding="utf-8").read()

CELL = r'''
# ===== glf overlay: xếp hạng ứng viên ĐỒNG CÔNG THỨC từ PubChem bằng phổ DỰ ĐOÁN =====
_RR_SRC = r''' + "'''" + RR.replace("'''", "\\'\\'\\'") + "'''" + r'''
def _glf_overlay():
    import glob as _g, json as _jm, os as _o, sys as _s, time as _t
    import numpy as _np, pandas as _pd
    from rdkit import Chem as _C, RDLogger as _RL
    from rdkit.Chem import rdMolDescriptors as _RDM
    _RL.DisableLog('rdApp.*')
    _t0 = _t.monotonic()
    _aud = dict(status='started', gated=0, processed=0, formula_match=0, gl_scored=0,
                inserted=0, fcomb_fallback=0, budget_hit=0, seconds=0.0)

    def _find(n):
        h = sorted(_g.glob('/kaggle/input/**/' + n, recursive=True), key=len)
        return h[0] if h else None

    _mp, _op, _sp = _find('pc_mass.npy'), _find('pc_off.npy'), _find('pc_smiles.npy')
    if not (_mp and _op and _sp):
        _aud['status'] = 'skipped: no pubchem arrays'; return _aud

    _o.makedirs('/kaggle/working/glf', exist_ok=True)
    open('/kaggle/working/glf/rr_features_runtime.py', 'w', encoding='utf-8').write(_RR_SRC)
    _s.path.insert(0, '/kaggle/working/glf')
    import rr_features_runtime as RR

    if _o.path.exists('/kaggle/working/submission.csv'):
        _sub_p = '/kaggle/working/submission.csv'
    elif _o.path.exists('submission.csv'):
        _sub_p = 'submission.csv'
    else:
        _aud['status'] = 'skipped: no submission'; return _aud
    _sub = _pd.read_csv(_sub_p, dtype=str, keep_default_na=False)

    _te_p = None
    for _c in ('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet',
               '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'):
        if _o.path.exists(_c):
            _te_p = _c; break
    if _te_p is None:
        _te_p = _find('test.parquet')
    _te = _pd.read_parquet(_te_p)
    _e = _te

    # ---- cổng: chỉ chạy nơi bằng chứng thư viện yếu (Class 2/3), giữ Class 1 nguyên vẹn ----
    _lib = {}
    _nf = None
    for _candp in ('/kaggle/working/neural_candidate_features.parquet',
                   'neural_candidate_features.parquet'):
        if _o.path.exists(_candp):
            _nf = _candp; break
    if _nf is None:
        _nf = _find('neural_candidate_features.parquet')
    if _nf:
        try:
            _d = _pd.read_parquet(_nf, columns=['molecule_id', 'library_max'])
            _lib = {str(m): float(v) for m, v in _d.groupby('molecule_id', sort=False).library_max.max().items()}
        except Exception as _e:
            print('[glf] không đọc được lib_max:', repr(_e), flush=True)
    _mids = [str(m) for m in _sub.molecule_id]
    if _lib:
        _want = [m for m in _mids if _lib.get(m, 0.0) < __LIB_TAU__]
    else:
        _want = list(_mids)
        print('[glf] KHÔNG có lib_max -> áp cho mọi phân tử', flush=True)
    _aud['gated'] = len(_want)
    print(f'[glf] {len(_want)}/{len(_mids)} phân tử qua cổng lib_max<{__LIB_TAU__}', flush=True)

    def _glf_sqrt(v):
        _w = _np.sqrt(_np.clip(_np.asarray(v, float), 0.0, None))
        _t = _w.sum()
        return _w / _t if _t > 0 else _w

    _spec = {}
    for _r in _te.itertuples(index=False):
        _mid = str(_r.molecule_id)
        if _mid not in set(_want):
            continue
        _spec.setdefault(_mid, []).append(dict(
            mz=_np.asarray(_r.ms2_mzs, float),
            it=_glf_sqrt(_np.asarray(_r.ms2_normalized_intensities, float)),
            prec=float(_r.precursor_mz), adduct=str(_r.adduct),
            mode=1 if str(_r.ionization_mode).lower().startswith('pos') else -1))
    print(f'[glf] te {len(_e)} hàng | _spec {len(_spec)} | _want {len(_want)}', flush=True)
    _ids_te = set(str(x) for x in _e['molecule_id']) if 'molecule_id' in _e.columns else set()
    print('[glf] id te mẫu', list(_ids_te)[:3], '| id sub mẫu', _mids[:3], flush=True)
    _ads = _pd.Series([x['adduct'] for _v in _spec.values() for x in _v])
    print('[glf] adduct', _ads.value_counts().head(8).to_dict() if len(_ads) else 'RỖNG', flush=True)
    _want = [m for m in _want if m in _spec]

    # ---- quét PubChem, lọc công thức, sơ tuyển bằng mảnh phổ ----
    _mass = _np.load(_mp, mmap_mode='r')
    _off = _np.load(_op, mmap_mode='r')
    _smi = _np.load(_sp, mmap_mode='r')
    _order = _np.argsort(_np.asarray(_mass, dtype=_np.float64), kind='stable')
    _ms = _np.asarray(_mass, dtype=_np.float64)[_order]
    print(f'[glf] PubChem {len(_ms):,}', flush=True)

    def _smiles_at(i):
        a, b = int(_off[i]), int(_off[i + 1])
        if not (0 < b - a <= 400):
            return None
        return bytes(_np.asarray(_smi[a:b])).decode('utf-8', 'replace')

    def _k14(x):
        try:
            _m = _C.MolFromSmiles(x)
            if _m is None:
                return None
            _C.RemoveStereochemistry(_m)
            _v = _C.MolToInchiKey(_m)
            return _v[:14] if _v else None
        except Exception:
            return None

    _AD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218,
           '[M+NH4]+': 18.033823, '[M+K]+': 38.963158, '[M]+': 0.0, '[M]-': 0.0,
           '[M+CH2O2-H]-': 44.997655, '[M+CH3COO]-': 59.013851, '[M+H-H2O]+': -17.00274,
           '[M+Cl]-': 34.969402}
    _rows = {str(r.molecule_id): (i, str(r.smiles)) for i, r in _sub.iterrows()}

    _cands, _fc = {}, {}
    for _mid in _want:
        if _t.monotonic() - _t0 > __SCAN_BUDGET__:
            _aud['budget_hit'] = 1; break
        _sp_list = _spec.get(_mid)
        if not _sp_list or _mid not in _rows:
            continue
        _toks = [x for x in _rows[_mid][1].split(';') if x]
        if len(_toks) < __POS__:
            continue
        _nm = [s['prec'] - _AD[s['adduct']] for s in _sp_list if s['adduct'] in _AD]
        if not _nm:
            continue
        _target = float(_np.median(_nm))
        try:
            _m0 = _C.MolFromSmiles(_toks[0])
            _want_f = _RDM.CalcMolFormula(_m0) if _m0 is not None else None
        except Exception:
            _want_f = None
        _aud['processed'] += 1
        if _want_f is None:
            continue
        _have = {_k14(x) for x in _toks}
        _matches, _seen = [], set()
        for _sh in (0.0, 1.007276):
            _c0 = _target + _sh
            _i0 = int(_np.searchsorted(_ms, _c0 * (1 - __PPM__ * 1e-6), 'left'))
            _i1 = int(_np.searchsorted(_ms, _c0 * (1 + __PPM__ * 1e-6), 'right'))
            if _i1 - _i0 > __MAXC__:
                _i1 = _i0 + __MAXC__
            for _j in range(_i0, _i1):
                _sm = _smiles_at(int(_order[_j]))
                if _sm is None or _sm in _seen:
                    continue
                _seen.add(_sm)
                _mm = _C.MolFromSmiles(_sm)
                if _mm is None:
                    continue
                try:
                    if _RDM.CalcMolFormula(_mm) != _want_f:
                        continue
                except Exception:
                    continue
                if _k14(_sm) in _have:
                    continue
                _matches.append(_sm)
                if len(_matches) >= __MAXMATCH__:
                    break
            if len(_matches) >= __MAXMATCH__:
                break
        _aud['formula_match'] += len(_matches)
        if len(_matches) < 2:
            continue
        _scored = []
        for _sm in _matches:
            _inf = RR.frag_info(_sm)
            if _inf is None:
                continue
            _msx, _mmx, _nf, _nr, _pairs = _inf
            try:
                _fe = RR.features_for(_msx, _pairs, _sp_list, ppm=__PPM__)
            except Exception:
                continue
            _scored.append((float(_fe.get('f_comb_max', 0.0)), _sm))
        if not _scored:
            continue
        _scored.sort(key=lambda q: -q[0])
        _cands[_mid] = [s for _sc, s in _scored[:__GLK__]]
        _fc[_mid] = {s: v for v, s in _scored[:__GLK__]}
    print(f'[glf] quét xong {len(_cands)} phân tử | {_aud}', flush=True)

    # ---- chấm bằng phổ dự đoán ----
    _GL = {}
    try:
        from pip._vendor.packaging.tags import sys_tags
        from pip._vendor.packaging.utils import parse_wheel_filename

        def _rdkit_wheel(pkg):
            comp = set(sys_tags())
            for _p in (sorted(_g.glob(_o.path.join(pkg, 'wheels', 'rdkit-2025.3.6-*.whl*'))) +
                       sorted(_g.glob('/kaggle/input/**/rdkit-2025.3.6-*.whl', recursive=True))):
                _nmf = _o.path.basename(_p).removesuffix('.ice')
                _, _v, _, _tg = parse_wheel_filename(_nmf)
                if str(_v) == '2025.3.6' and comp.intersection(_tg):
                    return _p
            raise FileNotFoundError('rdkit 2025.3.6 wheel')

        def _preseed(pkg, site):
            import shutil as _sh, subprocess as _sbp
            _src = sorted(_g.glob(_o.path.join(pkg, 'wheels', '*.whl.ice')) +
                          _g.glob(_o.path.join(pkg, 'wheels', '*.whl')))
            _keep = [w for w in _src if not _o.path.basename(w).lower().startswith('rdkit')]
            _keep = _keep + [_rdkit_wheel(pkg)]
            _o.makedirs(site, exist_ok=True)
            _wd = _o.path.join(site, '.wheels'); _o.makedirs(_wd, exist_ok=True)
            _whl = []
            for _w in _keep:
                _dst = _o.path.join(_wd, _o.path.basename(_w).removesuffix('.ice'))
                if not _o.path.exists(_dst):
                    _sh.copyfile(_w, _dst)
                _whl.append(_dst)
            _sbp.run([_s.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
                      '--target', site] + _whl, check=False)
            return site

        _ICE = _o.path.dirname(_find('casmi26-iceberg/**/ice_runner.py'))
        _GLP = _o.path.dirname(_find('casmi26-glacier/**/gl_runner.py'))
        _SITE = '/kaggle/working/glf_site'
        _preseed(_ICE, _SITE)
        _s.path.append(_ICE)
        import fuse as _ice_fuse
        _s.path.append(_GLP)
        import gl_fuse
        _te2 = _te[_te.molecule_id.astype(str).isin(set(_cands))].copy()
        _items = _ice_fuse.build_ice_input(_te2, _cands)
        _items = [dict(it, spectra=[x for x in it['spectra'] if x.get('adduct') == '[M+H]+'])
                  for it in _items]
        _items = [it for it in _items if it['spectra']]
        print(f'[glf] GLACIER chấm {len(_items)} phân tử, '
              f'{sum(len(it["cands"]) for it in _items)} ứng viên', flush=True)
        if _items:
            _GL = gl_fuse.run_gl(_GLP, _items, workdir='/kaggle/working/glf_work',
                                 device='cuda', budget_s=__GL_BUDGET__, site=_SITE,
                                 wheels=_o.path.join(_ICE, 'wheels'), extra_args=['--any-rdkit'])
        _aud['gl_scored'] = len(_GL)
        print(f'[glf] GLACIER trả về {len(_GL)} phân tử', flush=True)
    except Exception as _e:
        import traceback as _tb
        _tb.print_exc()
        print('[glf] GLACIER LỖI -> rơi về f_comb', repr(_e), flush=True)

    # ---- chèn ----
    for _mid, (_i, _smi_txt) in _rows.items():
        _cd = _cands.get(_mid)
        if not _cd:
            continue
        _toks = [x for x in _smi_txt.split(';') if x]
        _score = _GL.get(_mid) or {}
        if _score:
            _rank = [s for s, _v in sorted(_score.items(), key=lambda q: -q[1])]
        else:
            _rank = sorted(_fc.get(_mid, {}), key=lambda s: -_fc[_mid][s])
            _aud['fcomb_fallback'] += 1
        _pick, _have = [], {_k14(x) for x in _toks}
        for _sm in _rank:
            _k = _k14(_sm)
            if _k is None or _k in _have:
                continue
            _have.add(_k); _pick.append(_sm)
            if len(_pick) >= __K__:
                break
        if not _pick:
            continue
        _out = _toks[:__POS__ - 1] + _pick + _toks[__POS__ - 1:]
        _seen2, _res = [], []
        for _x in _out:
            _k = _k14(_x)
            if _k and _k in _seen2:
                continue
            if _k:
                _seen2.append(_k)
            _res.append(_x)
        if _res[:25] != _toks[:25]:
            _sub.at[_i, 'smiles'] = ';'.join(_res[:25])
            _aud['inserted'] += 1
    _aud['seconds'] = round(_t.monotonic() - _t0, 1)
    _sub.to_csv('submission.csv', index=False)
    _jm.dump(_aud, open('glf_overlay.json', 'w'), indent=1)
    print('[glf] overlay', _aud, flush=True)
    return _aud

try:
    _glf_overlay()
except Exception as _e:
    import traceback as _tb
    _tb.print_exc()
    print('[glf] overlay FAILED', repr(_e), flush=True)
'''

CELL = (CELL.replace("__POS__", str(POS)).replace("__K__", str(K))
        .replace("__PPM__", str(PPM)).replace("__MAXC__", str(MAXC))
        .replace("__MAXMATCH__", str(MAXMATCH)).replace("__GLK__", str(GLK))
        .replace("__SCAN_BUDGET__", str(SCAN_BUDGET)).replace("__GL_BUDGET__", str(GL_BUDGET))
        .replace("__LIB_TAU__", str(LIB_TAU)))

nb = json.load(open(os.path.join(SRC, NB_FILE)))
# bỏ ô fch nếu nguồn đã có (kênh GL thay thế nó, không cộng dồn hai lần quét PubChem)
nb["cells"] = [c for c in nb["cells"]
               if 'fch overlay' not in ''.join(c.get("source", []))]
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
print("wrote", DST, f"| P {POS} K {K} GLK {GLK} | lib_tau {LIB_TAU} | datasets {len(ds)}")
