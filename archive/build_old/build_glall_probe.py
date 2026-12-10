"""Đo GLACIER áp TOÀN CỤC trên 248 ca Class-2 thật.

Vì sao: memory đã ghi "GLACIER chỉ xáo trong nhóm cùng công thức — không bao giờ sửa
được lỗi hạng 1 khác công thức; muốn dùng thì phải áp toàn cục", nhưng chưa ai làm.
Đo lại trên chính 248 ca: 163 ca không đạt hạng 1, trong đó 82 ca lỗi ĐỒNG PHÂN
(rank 1 cùng công thức) và 81 ca lỗi ISOBAR (rank 1 khác công thức nhưng |Δmass| ≤ 10 ppm,
trung vị 3,3 ppm). Nhóm isobar là thứ mọi bộ chấm có cổng công thức đều không chạm tới.

Cell này chấm GLACIER cho TOÀN BỘ 25 ứng viên của submission (không cổng lib_max,
không ràng buộc cùng công thức) và ghi điểm thô ra JSON để chấm offline.
"""
from __future__ import annotations

import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "kaggle", "ho-c2proxy")
OUT = os.path.join(ROOT, "kaggle", "ho-glall")
KID = "cngnguynhuuz/casmi26-ho-glall"
ANCHOR = "# [gla]"

CELL = r'''# [gla] GLACIER toan cuc: cham MOI ung vien trong 25, khong cong, khong rang buoc cong thuc
import glob as _g
import json as _j
import os as _o
import sys as _s

import pandas as _pd

_GLA = {}
try:
    def _find(pat):
        _h = sorted(_g.glob('/kaggle/input/**/' + pat, recursive=True))
        assert _h, 'khong thay ' + pat
        return _h[0]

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
    _SITE = '/kaggle/working/gla_site'
    _preseed(_ICE, _SITE)
    _s.path.append(_ICE)
    import fuse as _ice_fuse
    _s.path.append(_GLP)
    import gl_fuse

    _sub = _pd.read_csv('submission.csv', dtype=str, keep_default_na=False)
    _cands = {str(r.molecule_id): [x for x in str(r.smiles).split(';') if x][:25]
              for r in _sub.itertuples(index=False)}
    _te2 = te[te.molecule_id.astype(str).isin(set(_cands))].copy()
    _items = _ice_fuse.build_ice_input(_te2, _cands)
    _items = [dict(it, spectra=[x for x in it['spectra'] if x.get('adduct') == '[M+H]+'])
              for it in _items]
    _items = [it for it in _items if it['spectra']]
    print('[gla] cham', len(_items), 'phan tu,',
          sum(len(it['cands']) for it in _items), 'ung vien', flush=True)
    if _items:
        _GLA = gl_fuse.run_gl(_GLP, _items, workdir='/kaggle/working/gla_work',
                              device='cuda', budget_s=int(_o.environ.get('GLA_BUDGET', '5400')),
                              site=_SITE, wheels=_o.path.join(_ICE, 'wheels'),
                              extra_args=['--any-rdkit'])
    print('[gla] GLACIER tra ve', len(_GLA), 'phan tu', flush=True)
except Exception as _e:
    import traceback as _tb
    _tb.print_exc()
    print('[gla] LOI', repr(_e), flush=True)

# GLACIER tra None cho vai ung vien khong cham duoc (5222/5225) — bo han cap do
_out = {}
for _k, _v in _GLA.items():
    _d = {}
    for _a, _b in (_v or {}).items():
        if _b is None:
            continue
        try:
            _f = float(_b)
        except (TypeError, ValueError):
            continue
        if _f == _f:
            _d[str(_a)] = _f
    _out[str(_k)] = _d
_j.dump(_out, open('/kaggle/working/glall_scores.json', 'w'))
print('[gla] ghi xong', len(_out), 'phan tu,',
      sum(len(v) for v in _out.values()), 'ung vien', flush=True)
'''


def main() -> None:
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    shutil.copytree(SRC, OUT)
    p = os.path.join(OUT, "notebook.ipynb")
    with open(p, encoding="utf-8") as f:
        nb = json.load(f)
    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert joined.count(ANCHOR) == 0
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
    meta["title"] = "casmi26 ho glall"
    meta["code_file"] = "notebook.ipynb"
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    size = os.path.getsize(p)
    print(f"-> {OUT} | {len(nb['cells'])} cells | {size/1e6:.2f} MB | {KID}")
    assert size < 1e6


if __name__ == "__main__":
    main()
