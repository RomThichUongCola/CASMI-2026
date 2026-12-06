"""Overlay: Documentation Prior tren hang 2-25 (y tuong tu notebook cong khai 0.479).

Giu NGUYEN hang 1, chi xep lai hang 2-25 bang:
    1/(3+hang) + POP_W*(pop/20) + SPEC_W*co_thu_vien + NP_W*co_tu_nhien
voi pop = ln(1+SID)+ln(1+PMID) tu PubChem (pool_popularity.csv).

ĐO OFFLINE TRÊN 248 CẤU TRÚC CLASS-2 THẬT: −0,0059 MRR tại đúng trọng số của họ, giảm đơn
điệu theo trọng số. Nguyên nhân: chỉ 13% ứng viên tra được trong bảng prior, vì tập đó được
chọn đúng vì VẮNG khỏi bể ⇒ đáp án có pop=0, decoy có pop>0.

Vẫn nộp vì: (a) cơ chế công khai đã cho 0,479, (b) chỉ đụng hạng 2–25 nên thiệt hại bị chặn
ở 0,2/phân tử, (c) tập đo duy nhất ta có không đại diện cho Class 1 — nơi prior có thể có lợi.
Đây là phép thử, không phải kỳ vọng.

Dùng:
    uv run python -I scripts/build_prior_variant.py
    kaggle kernels push -p kaggle/fork-prior
"""

from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "kaggle", "fork-m477")
DST = os.environ.get("PR_OUT") or os.path.join(ROOT, "kaggle", "fork-prior")
KID = os.environ.get("PR_ID", "cngnguynhuuz/casmi26-fork-prior")
POP_W = float(os.environ.get("PR_POP", "0.10"))
SPEC_W = float(os.environ.get("PR_SPEC", "0.05"))
NP_W = float(os.environ.get("PR_NP", "0.02"))

CELL = r'''
# ===== prior overlay: Documentation Prior tren hang 2-25, giu nguyen hang 1 =====
def _prior_overlay():
    import glob as _glob, json as _jm, os as _os, time as _t
    import numpy as _np, pandas as _pd
    from rdkit import Chem as _C, RDLogger as _RL
    _RL.DisableLog('rdApp.*')
    _t0 = _t.monotonic()
    _aud = dict(status='started', rows=0, reordered=0, covered=0, total=0,
                errors=0, pop_w=__POPW__, spec_w=__SPECW__, np_w=__NPW__)
    _hits = sorted(_glob.glob('/kaggle/input/**/pool_popularity.csv', recursive=True), key=len)
    if not _hits:
        _aud['status'] = 'skipped: no pool_popularity.csv'; return _aud
    _pr = _pd.read_csv(_hits[0], usecols=['inchikey14','pop','src_spectral_library',
                                          'np_coconut','np_lotus','src_natural_product'])
    _K = _pr.inchikey14.astype(str)
    _POP = dict(zip(_K, _pr['pop'].fillna(0).astype(float)))
    _SPEC = dict(zip(_K, _pr.src_spectral_library.fillna(0).astype(float)))
    _npv = _np.maximum.reduce([_pr[c].fillna(0).to_numpy(float)
                               for c in ('np_coconut','np_lotus','src_natural_product')])
    _NP = dict(zip(_K, _npv))
    _aud['prior_rows'] = len(_pr)
    print(f'[prior] {len(_pr):,} dòng prior', flush=True)

    _cache = {}
    def _k14(s):
        if s in _cache: return _cache[s]
        m = _C.MolFromSmiles(s)
        try: v = _C.MolToInchiKey(m)[:14] if m is not None else None
        except Exception: v = None
        _cache[s] = v; return v

    _sub = _pd.read_csv('submission.csv', dtype=str, keep_default_na=False)
    for _i, _row in _sub.iterrows():
        _toks = [x for x in str(_row.smiles).split(';') if x]
        if len(_toks) < 3: continue
        _aud['rows'] += 1
        _head, _rest = _toks[0], _toks[1:]
        _idx = {s: j for j, s in enumerate(_toks)}
        def _sc(s):
            _k = _k14(s)
            _v = 1.0 / (3.0 + _idx[s] + 1.0)
            _v += __POPW__ * (_POP.get(_k, 0.0) / 20.0)
            _v += __SPECW__ * _SPEC.get(_k, 0.0)
            _v += __NPW__ * _NP.get(_k, 0.0)
            return _v
        _new = sorted(_rest, key=_sc, reverse=True)
        _aud['total'] += len(_rest)
        _aud['covered'] += sum(1 for s in _rest if _k14(s) in _POP)
        if _new != _rest:
            _aud['reordered'] += 1
        _out = [_head] + _new
        _seen = []; _res = []
        for _x in _out:
            _k = _k14(_x)
            if _k and _k in _seen: continue
            if _k: _seen.append(_k)
            _res.append(_x)
        if len(_res) < len(_toks):
            for _x in _toks:
                if _x not in _res: _res.append(_x)
        _sub.at[_i, 'smiles'] = ';'.join(_res[:25])
    _aud['seconds'] = round(_t.monotonic() - _t0, 1)
    _sub.to_csv('submission.csv', index=False)
    _jm.dump(_aud, open('prior_overlay.json', 'w'), indent=1)
    print('[prior] overlay', _aud, flush=True)
    return _aud

try:
    _prior_overlay()
except Exception as _e:
    import traceback as _tb
    _tb.print_exc()
    print('[prior] overlay FAILED', repr(_e), flush=True)
'''

CELL = (CELL.replace("__POPW__", str(POP_W)).replace("__SPECW__", str(SPEC_W))
        .replace("__NPW__", str(NP_W)))

nb = json.load(open(os.path.join(SRC, "notebook.ipynb")))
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
if "metric/rdkit-2026-3-3-wheel" not in ds:
    ds.append("metric/rdkit-2026-3-3-wheel")
meta["dataset_sources"] = ds
json.dump(meta, open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print("wrote", DST, f"| POP {POP_W} SPEC {SPEC_W} NP {NP_W}")
