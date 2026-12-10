"""Overlay reranker CÙNG CÔNG THỨC cho bản fork 0,472.

Luật:
  - chỉ đụng phân tử có bằng chứng thư viện YẾU (lib_max < LIB_TAU, lấy từ
    frozen_candidate_evidence.parquet do pipeline xuất ra),
  - chỉ HOÁN VỊ trong nhóm ứng viên CÙNG CÔNG THỨC đã có trong danh sách 25,
  - không thêm cấu trúc mới, không đổi sang công thức khác, không đụng hạng 1 của
    phân tử có bằng chứng mạnh.
Model: LightGBM lambdarank trên đặc trưng mảnh phổ (dataset cngnguynhuuz/casmi26-reranker-pack).
"""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.environ.get("RR_SRC_DIR", "fork-lb472")
SRC = os.path.join(ROOT, "kaggle", SRC_DIR, "notebook.ipynb")
DST = os.path.join(ROOT, "kaggle", os.environ.get("RR_DST_DIR", "fork-rr"))
KID = os.environ.get("RR_KID", "cngnguynhuuz/casmi26-fork-rr")
os.makedirs(DST, exist_ok=True)

LIB_TAU = float(os.environ.get("RR_LIB_TAU", "0.9"))
MIN_GROUP = int(os.environ.get("RR_MIN_GROUP", "2"))

CELL = r"""
# ===== rr overlay: reranker CUNG CONG THUC, chi hoan vi trong nhom dong phan =====
_RR_LIB_TAU = __TAU__
_RR_MIN_GROUP = __MIN_GROUP__
def _rr_overlay(work='/kaggle/working', inp='/kaggle/input'):
    import glob as _glob, json as _json, os as _os, sys as _sys, time as _t
    import numpy as _np, pandas as _pd
    _t0 = _t.monotonic()
    def _find(pat):
        h = sorted(_glob.glob(inp + '/**/' + pat, recursive=True), key=len)
        return h[0] if h else None
    _pk = None
    for _c in sorted(_glob.glob(inp + '/**/rr_features_runtime.py', recursive=True), key=len):
        _pk = _os.path.dirname(_c); break
    if _pk is None:
        print('[rr] skipped: reranker pack not attached', flush=True); return
    _cfg = _json.load(open(_os.path.join(_pk, 'config.json')))
    _sys.path.insert(0, _pk)
    import rr_features_runtime as F
    import lightgbm as lgb
    _model = lgb.Booster(model_file=_os.path.join(_pk, 'model.txt'))
    _feats = list(_cfg['features'])
    # ---- du lieu: pool + danh sach cuoi ----
    _pool_p = _find('pool_meta.parquet')
    _pool = _pd.read_parquet(_pool_p, columns=['key', 'smiles', 'formula'])
    _pool = _pool.dropna(subset=['smiles', 'formula']).drop_duplicates('key')
    _k2smi = dict(zip(_pool.key.astype(str), _pool.smiles.astype(str)))
    _k2f = dict(zip(_pool.key.astype(str), _pool.formula.astype(str)))
    _ev_p = _os.path.join(work, 'frozen_candidate_evidence.parquet')
    if not _os.path.exists(_ev_p):
        print('[rr] skipped: khong thay frozen_candidate_evidence.parquet', flush=True); return
    _ev = _pd.read_parquet(_ev_p, columns=['molecule_id', 'library_max'])
    _libmax = _ev.groupby('molecule_id', sort=False).library_max.first().to_dict()
    # ---- pho ----
    _tp = None
    for _c in sorted(_glob.glob(inp + '/**/test.parquet', recursive=True), key=len):
        if 'mass-spectra' in _c.lower(): _tp = _c; break
    _tp = _tp or _find('test.parquet')
    _te = _pd.read_parquet(_tp)
    _spec = {}
    for _r in _te.itertuples(index=False):
        _spec.setdefault(str(_r.molecule_id), []).append(dict(
            mz=_np.asarray(_r.ms2_mzs, _np.float64),
            it=_np.asarray(_r.ms2_normalized_intensities, _np.float64),
            prec=float(_r.precursor_mz), adduct=str(_r.adduct),
            mode=1 if str(_r.ionization_mode).lower().startswith('pos') else -1))
    # ---- ap dung ----
    # KHONG phu thuoc casmi: tien trinh chinh khong import duoc casmi (pipeline chay o tien trinh con).
    # Nhom theo CONG THUC tinh tu SMILES; chong trung bang SMILES chuan hoa cua RDKit.
    def _canon(_x):
        try:
            _m = F.Chem.MolFromSmiles(str(_x))
            return F.Chem.MolToSmiles(_m) if _m is not None else None
        except Exception:
            return None
    _sub = _pd.read_csv('submission.csv', dtype=str, keep_default_na=False)
    _aud = dict(rows=0, weak=0, regroups=0, changed=0, changed_top1=0, fails=0, seconds=0.0)
    for _i, _row in _sub.iterrows():
        _mid = str(_row.molecule_id)
        _lm = _libmax.get(_mid)
        if _lm is None:
            _lm = _libmax.get(_row.molecule_id)
        if _lm is None or float(_lm) >= _RR_LIB_TAU:
            continue
        _aud['weak'] += 1
        _sp = _spec.get(_mid)
        if not _sp:
            continue
        _toks = [x for x in str(_row.smiles).split(';') if x]
        if len(_toks) < 2:
            continue
        _keys = [_canon(_x) for _x in _toks]
        # cong thuc lay TU SMILES cua ung vien (khong phu thuoc ung vien den tu dau)
        _forms = []
        for _x in _toks:
            _f = None
            try:
                _m = F.Chem.MolFromSmiles(str(_x))
                if _m is not None:
                    _f = F.CalcMolFormula(_m)
            except Exception:
                _f = None
            _forms.append(_f)
        # nhom theo cong thuc, chi nhom co >= MIN_GROUP va co trong pool
        _groups = {}
        for _j, (_k, _f) in enumerate(zip(_keys, _forms)):
            if _k is None or _f is None:
                continue
            _groups.setdefault(_f, []).append(_j)
        _order = {j: j for j in range(len(_toks))}
        _moved = 0
        for _f, _idx in _groups.items():
            if len(_idx) < _RR_MIN_GROUP:
                continue
            _aud['regroups'] += 1
            _X = []
            for _j in _idx:
                _inf = F.frag_info(_k2smi.get(_keys[_j]) or _toks[_j])
                if _inf is None:
                    _X.append(None); continue
                _masses, _molm, _nfrag, _nring, _pairs = _inf
                _fe = F.features_for(_masses, _pairs, _sp, ppm=_cfg.get('ppm', 10.0))
                _fe['f_nring'] = float(_nring)
                _fe['f_log_nsp'] = 0.0
                _X.append(_fe)
            _ok = [(_j, _x) for _j, _x in zip(_idx, _X) if _x is not None]
            if len(_ok) < 2:
                continue
            _mat = _pd.DataFrame([_x for _, _x in _ok])[_feats]
            _sc = _model.predict(_mat)
            _slots = sorted([j for j, _ in _ok])
            _ranked = [j for j, _ in sorted(zip(_slots, _sc.tolist()), key=lambda t: -t[1])]
            for _slot, _src in zip(_slots, _ranked):
                if _slot != _src:
                    _moved += 1
                _order[_slot] = _src
        if _moved == 0:
            continue
        # gom lai: giu cac vi tri ngoai nhom, thay bang thu tu moi trong nhom
        _new = [_toks[_order[j]] for j in range(len(_toks))]
        _seen = []; _out = []
        for _x in _new:
            _k = _canon(_x)
            if _k and _k in _seen:
                continue
            if _k: _seen.append(_k)
            _out.append(_x)
        if len(_out) < len(_toks):
            for _x in _toks:
                if _x not in _out:
                    _out.append(_x)
        if _out[:1] != _toks[:1]:
            _aud['changed_top1'] += 1
        if _out != _toks:
            _sub.at[_i, 'smiles'] = ';'.join(_out[:25])
            _aud['changed'] += 1
            _aud['rows'] += 1
    _aud['seconds'] = round(_t.monotonic() - _t0, 1)
    _sub.to_csv('submission.csv', index=False)
    _json.dump(_aud, open('rr_overlay.json', 'w'), indent=1)
    print('[rr] overlay', _aud, flush=True)

try:
    _rr_overlay()
except Exception as _e:
    import traceback as _tb
    _tb.print_exc()
    print('[rr] overlay FAILED', repr(_e), flush=True)
""".replace("__TAU__", repr(LIB_TAU)).replace("__MIN_GROUP__", str(MIN_GROUP))

nb = json.load(open(SRC))
nb["cells"].append(
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": CELL.splitlines(keepends=True),
    }
)
with open(os.path.join(DST, "notebook.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False)

meta = json.load(open(os.path.join(ROOT, "kaggle", SRC_DIR, "kernel-metadata.json")))
meta["id"] = KID
meta["title"] = KID.split("/")[-1].replace("-", " ")
meta["code_file"] = "notebook.ipynb"
meta.pop("id_no", None)
ds = [d for d in meta["dataset_sources"] if d]
if "cngnguynhuuz/casmi26-reranker-pack" not in ds:
    ds.append("cngnguynhuuz/casmi26-reranker-pack")
meta["dataset_sources"] = ds
with open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

print("wrote", DST, f"LIB_TAU={LIB_TAU} MIN_GROUP={MIN_GROUP} | datasets {len(ds)}")
