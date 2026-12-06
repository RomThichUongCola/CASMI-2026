"""Overlay: xếp lại TOP-8 ứng viên của submission bằng GLACIER áp TOÀN CỤC.

Khác `fork-glf` ở hai điểm:
  1. glf chấm ứng viên ĐỒNG CÔNG THỨC lấy từ PubChem rồi chèn vào hạng P — nó không bao
     giờ chạm tới ứng viên KHÁC công thức. Ở đây chấm đúng 25 ứng viên đang có.
  2. glf chèn; ở đây trộn RRF (w=0.5) giữa thứ hạng hiện tại và thứ hạng GLACIER, chỉ
     trong top-8 — phần đuôi giữ nguyên.

Số đo (2026-11-03, 248 ca Class-2 thật, phổ timsTOF của chính cuộc thi):
  - 163 ca không đạt hạng 1: 82 lỗi ĐỒNG PHÂN (rank 1 cùng công thức) và 81 lỗi ISOBAR
    (rank 1 khác công thức nhưng |Δmass| <= 10 ppm, trung vị 3,3 ppm).
  - GLACIER toàn cục đưa đúng 14/81 ca isobar lên hạng 1 (từ 0) — nhóm mà mọi bộ chấm có
    cổng công thức không chạm tới.
  - Trộn RRF w=0.5 trong top-8: MRR 0,4509 -> 0,4656, top1 0,343 -> 0,355; sửa 5 phá 5 ở
    w=0.3, sửa 4 phá 2 ở w=0.2. Chia đôi 3 seed: nửa A dương cả 3, nửa B dương 2/3.
  - Trên 209 ca GLACIER phủ được: 0,4416 -> 0,4591.
Cổng lib_max < 0.9 giữ Class-1 (có phổ tham chiếu) ra ngoài — GLACIER vốn giúp Class-2
và hại Class-1.

Dùng:
    uv run python -I scripts/build_glrr_variant.py
    kaggle kernels push -p kaggle/fork-glrr
"""

from __future__ import annotations

import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.environ.get("GLRR_SRC") or os.path.join(ROOT, "kaggle", "fork-479fch")
OUT = os.environ.get("GLRR_OUT") or os.path.join(ROOT, "kaggle", "fork-glrr25")
KID = os.environ.get("GLRR_ID", "cngnguynhuuz/casmi26-fork-glrr25")
TOP = int(os.environ.get("GLRR_TOP", "12"))
W = float(os.environ.get("GLRR_W", "0.5"))
LIB_TAU = float(os.environ.get("GLRR_LIB_TAU", "0.90"))
GL_BUDGET = int(os.environ.get("GLRR_GL_S", "5400"))
ANCHOR = "# [glrr]"

CELL = r'''# [glrr] GLACIER khoa hang 1: xep lai top-__TOP__ bang RRF w=__W__, cong lib_max<__TAU__
import glob as _g
import json as _jm
import os as _o
import sys as _s
import time as _t

import numpy as _np
import pandas as _pd


def _glrr():
    _t0 = _t.monotonic()
    _aud = dict(status='started', rows=0, gated=0, gl_scored=0, changed=0,
                changed_top1=0, skipped=[], seconds=0.0)

    def _find(n):
        h = sorted(_g.glob('/kaggle/input/**/' + n, recursive=True), key=len)
        return h[0] if h else None

    _sub = _pd.read_csv('submission.csv', dtype=str, keep_default_na=False)
    _aud['rows'] = len(_sub)
    _toks = {str(r.molecule_id): [x for x in str(r.smiles).split(';') if x][:25]
             for r in _sub.itertuples(index=False)}

    _lib = {}
    _nf = None
    for _p in ('/kaggle/working/neural_candidate_features.parquet',
               'neural_candidate_features.parquet'):
        if _o.path.exists(_p):
            _nf = _p
            break
    if _nf is None:
        _nf = _find('neural_candidate_features.parquet')
    if _nf:
        try:
            _d = _pd.read_parquet(_nf, columns=['molecule_id', 'library_max'])
            _lib = {str(m): float(v) for m, v in
                    _d.groupby('molecule_id', sort=False).library_max.max().items()}
        except Exception as _e:
            _aud['skipped'].append('lib_max: ' + repr(_e))
    _want = [m for m in _toks if _lib.get(m, 0.0) < __TAU__] if _lib else list(_toks)
    _aud['gated'] = len(_want)
    print(f'[glrr] {len(_want)}/{len(_toks)} phan tu qua cong lib_max<__TAU__', flush=True)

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
            import shutil as _sh
            import subprocess as _sbp
            _src = sorted(_g.glob(_o.path.join(pkg, 'wheels', '*.whl.ice')) +
                          _g.glob(_o.path.join(pkg, 'wheels', '*.whl')))
            _keep = [w for w in _src if not _o.path.basename(w).lower().startswith('rdkit')]
            _keep = _keep + [_rdkit_wheel(pkg)]
            _o.makedirs(site, exist_ok=True)
            _wd = _o.path.join(site, '.wheels')
            _o.makedirs(_wd, exist_ok=True)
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
        _SITE = '/kaggle/working/glrr_site'
        _preseed(_ICE, _SITE)
        _s.path.append(_ICE)
        import fuse as _ice_fuse
        _s.path.append(_GLP)
        import gl_fuse

        _cands = {m: _toks[m] for m in _want if _toks.get(m)}
        # `te` cua notebook nen song trong namespace cua mot cell khac — tu doc thang
        # test.parquet tu duong dan cuoc thi (giong fork-glf), dung glob mo de tranh
        _te_p = None
        for _c in ('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet',
                   '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'):
            if _o.path.exists(_c):
                _te_p = _c
                break
        if _te_p is None:
            _te_p = _find('test.parquet')
        assert _te_p, 'khong thay test.parquet'
        _te = _pd.read_parquet(_te_p)
        _hit = len(set(_te.molecule_id.astype(str)) & set(_cands))
        print(f'[glrr] test.parquet {_te_p} | {_te.shape} | id khop {_hit}/{len(_cands)}', flush=True)
        assert _hit > 0, 'test.parquet khong chua molecule_id nao cua submission'
        _te2 = _te[_te.molecule_id.astype(str).isin(set(_cands))].copy()
        _items = _ice_fuse.build_ice_input(_te2, _cands)
        _n0 = len(_items)
        _items = [dict(it, spectra=[x for x in it['spectra'] if x.get('adduct') == '[M+H]+'])
                  for it in _items]
        _items = [it for it in _items if it['spectra']]
        _aud['skipped'].append(f'adduct [M+H]+: {_n0} -> {len(_items)}')
        print(f'[glrr] GLACIER cham {len(_items)} phan tu,',
              sum(len(it['cands']) for it in _items), 'ung vien', flush=True)
        if _items:
            _GL = gl_fuse.run_gl(_GLP, _items, workdir='/kaggle/working/glrr_work',
                                 device='cuda', budget_s=__GL_BUDGET__, site=_SITE,
                                 wheels=_o.path.join(_ICE, 'wheels'),
                                 extra_args=['--any-rdkit'])
        _aud['gl_scored'] = len(_GL)
        print('[glrr] GLACIER tra ve', len(_GL), flush=True)
    except Exception as _e:
        import traceback as _tb
        _tb.print_exc()
        _aud['skipped'].append('glacier: ' + repr(_e))

    _nchg = _n1 = 0
    for _i, _r in enumerate(_sub.itertuples(index=False)):
        _mid = str(_r.molecule_id)
        _old = _toks.get(_mid) or []
        _raw = _GL.get(_mid) or {}
        _sc = {}
        for _a, _b in _raw.items():
            if _b is None:
                continue
            try:
                _f = float(_b)
            except (TypeError, ValueError):
                continue
            if _f == _f:
                _sc[str(_a)] = _f
        if not _sc or len(_old) < 2:
            continue
        # KHOA HANG 1: chi xep lai hang 2..TOP, giu nguyen leader
        _head = _old[1:__TOP__]
        if not _head:
            continue
        _gr = sorted(_head, key=lambda s: -_sc.get(s, -9e9))
        _grk = {s: j + 1 for j, s in enumerate(_gr)}
        _mix = {s: (1.0 - __W__) / (60 + j + 1) + __W__ / (60 + _grk.get(s, 99))
                for j, s in enumerate(_head)}
        _new = [_old[0]] + [s for s in sorted(_head, key=lambda s: -_mix[s])] + _old[__TOP__:]
        if _new[:25] != _old[:25]:
            _sub.at[_i, 'smiles'] = ';'.join(_new[:25])
            _nchg += 1
            if _new and _old and _new[0] != _old[0]:
                _n1 += 1
    _sub.to_csv('submission.csv', index=False)
    _aud.update(changed=_nchg, changed_top1=_n1, seconds=round(_t.monotonic() - _t0, 1))
    _jm.dump(_aud, open('glrr_overlay.json', 'w'), indent=1)
    print('[glrr] overlay', _aud, flush=True)


try:
    _glrr()
except Exception as _e:
    import traceback as _tb
    _tb.print_exc()
    print('[glrr] FAILED', repr(_e), flush=True)
'''

CELL = (CELL.replace("__TOP__", str(TOP)).replace("__W__", repr(W))
            .replace("__TAU__", repr(LIB_TAU)).replace("__GL_BUDGET__", str(GL_BUDGET)))


def main() -> None:
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    shutil.copytree(SRC, OUT)
    p = os.path.join(OUT, "notebook.ipynb")
    with open(p, encoding="utf-8") as f:
        nb = json.load(f)
    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert joined.count(ANCHOR) == 0, "anchor da ton tai"
    compile(CELL, "<glrr>", "exec")

    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {},
                        "outputs": [], "source": CELL.splitlines(keepends=True)})
    for c in nb["cells"]:
        if isinstance(c["source"], str):
            c["source"] = c["source"].splitlines(keepends=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

    mp = os.path.join(OUT, "kernel-metadata.json")
    with open(mp, encoding="utf-8") as f:
        meta = json.load(f)
    meta["id"] = KID
    meta["title"] = "casmi26 fork glrr25"
    meta["code_file"] = "notebook.ipynb"
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    size = os.path.getsize(p)
    print(f"-> {OUT} | {len(nb['cells'])} cells | {size/1e6:.2f} MB | {KID} | top{TOP} w={W}")
    assert size < 1e6


if __name__ == "__main__":
    main()
