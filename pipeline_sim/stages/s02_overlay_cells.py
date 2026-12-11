"""Stage s02: chạy các outer overlay cells sau runner baseline (35..44).

Cơ chế: giống runner.py — một subprocess chạy từng cell code bằng exec() vào
scope chung, path /kaggle/working → work_dir (sim mount). Cell 43 (H20c) là
lớn nhất và phụ thuộc gl/ice site + checkpoints từ dataset mount.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

from pipeline_sim import registry

OVERLAY_CELL_ORDER = [33, 34, 35, 36, 37, 38, 39, 40, 42, 43, 44]

_DRIVER = textwrap.dedent(
    """
    import json, sys, os, traceback
    from pathlib import Path
    work = Path(sys.argv[1])
    notebook = Path(sys.argv[2])
    cells = json.loads(sys.argv[3])
    code_dir = Path(sys.argv[4])
    sys.path.insert(0, str(code_dir))
    # Ghi đè path: mỗi cell exec trong scope có __work__ thay /kaggle/working
    scope = {'__name__': '__main__'}
    # OURS_BUNDLE: bundle của notebook riêng (chấm candidate) — đường dẫn host thật.
    # Trên Kaggle nó do dataset mount; ở local/vast1 dùng ours_bundle/ cạnh repo root.
    import os as _os_pre
    scope['OURS_BUNDLE'] = _os_pre.environ.get(
        'PSIM_OURS_BUNDLE',
        str((_builtins.__file__ if False else None) or (_os_pre.path.abspath('ours_bundle'))),
    )
    if not _os_pre.path.isfile(_os_pre.path.join(scope['OURS_BUNDLE'], 'final_model.pt')):
        scope['OURS_BUNDLE'] = '/missing_ours_bundle'  # giữ nguyên default để cell tự skip
    # IS_RERUN: overlay cells đọc global này từ runner context (cell 30 commit switch).
    # False = SMOKE mode (12 visible) — đúng replay Kaggle commit run.
    scope['IS_RERUN'] = bool(_os_pre.environ.get('PSIM_IS_RERUN'))
    # NB_T0: session start từ outer cell 3 — overlay dùng cho time-guard logging.
    import time as _time_pre
    scope['NB_T0'] = _time_pre.time()
    # COMP: competition data dir (cell 26 frozen dùng find('test.parquet')).
    # S02 driver dùng glob ngắn nhất trỏ đúng competition mount.
    import glob as _glob_pre
    import pathlib as _pathlib_pre
    _comp_hits = sorted(
        _glob_pre.glob('/kaggle/input/**/sample_submission.csv', recursive=True), key=len
    )
    if _comp_hits and 'enveda-CASMI26' in _comp_hits[0]:
        scope['COMP'] = _pathlib_pre.Path(_comp_hits[0]).parent
    else:
        scope['COMP'] = _pathlib_pre.Path(_os_pre.path.abspath('data/raw'))
    # Remap path /kaggle/working → work ngay tầng I/O: blob cells decode rồi exec
    # với path literal bên trong — replace source ngoài không chạm tới. Hook open
    # qua builtins + Path để mọi mở file qua /kaggle/working trỏ về work.
    import io as _io
    import builtins as _builtins

    _real_open = _builtins.open

    def _remap_open(file, *a, **k):
        if isinstance(file, str) and '/kaggle/working' in file:
            # Chỉ remap khi path gốc KHÔNG tồn tại (artifact của cell) — path thật dưới
            # /kaggle/working (vd fiora_site cho TorchScript source access) đi qua nguyên vẹn.
            if not _os_path_exists(file):
                file = file.replace('/kaggle/working', str(work))
        return _real_open(file, *a, **k)

    _builtins.open = _remap_open
    import pathlib as _pathlib
    import os as _osremap

    def _os_path_exists(path):
        try:
            return _osremap.path.exists(path)
        except Exception:
            return False

    _orig_open_path = _pathlib.Path.open

    def _path_open(self, *a, **k):
        s = str(self)
        if '/kaggle/working' in s and not _os_path_exists(s):
            self = _pathlib.Path(s.replace('/kaggle/working', str(work)))
        return _orig_open_path(self, *a, **k)

    _pathlib.Path.open = _path_open
    # Patch os.path.join để makedirs / chdir / symlink cũng remap
    import os as _os
    _orig_join = _os.path.join

    def _remap_join(*parts):
        joined = _orig_join(*parts)
        if isinstance(joined, str) and '/kaggle/working' in joined:
            return joined.replace('/kaggle/working', str(work))
        return joined

    _os.path.join = _remap_join
    # multiprocessing pickle hàm theo "__main__.<name>" — biến scope exec thành
    # module thật đăng ký vào sys.modules, nếu không cell 43 (H20c) ném
    # PicklingError: attribute lookup _feat_worker on __main__ failed.
    import types as _types
    _main_mod = _types.ModuleType('__main__')
    _main_mod.__dict__.update(scope)
    sys.modules['__main__'] = _main_mod
    scope = _main_mod.__dict__
    src = notebook.read_text()
    for idx in cells:
        cell = json.loads(src)['cells'][idx]
        assert cell['cell_type'] == 'code', f'cell {idx} không phải code'
        code = ''.join(cell['source']).replace('/kaggle/working', str(work))
        # pyteomics wheel (py3-nspkg .pth không activate với pip --target) sinh
        # version.py __new__ NoneType trên py3.13 — pyteomics PyPI py313 đã cài vào
        # site-packages; giữ site không có bản cũ mỗi cell.
        import shutil as _shpre, glob as _gpre
        for _pt in _gpre.glob('/kaggle/working/fiora_site/pyteomics*'):
            _shpre.rmtree(_pt, ignore_errors=True)
        print(f'OVERLAY CELL {idx} START', flush=True)
        try:
            exec(compile(code, f'overlay_cell_{idx}', 'exec'), scope)
            print(f'OVERLAY CELL {idx} DONE', flush=True)
        except Exception:
            traceback.print_exc()
            raise
    """
)


@registry.register("s02_overlay_cells")
def s02(ctx: dict) -> dict:
    """Chạy 11 overlay cells (33–44 trừ 41) trong subprocess, work_dir = cache_dir/work."""
    work = Path(ctx["work_dir"])
    code_dir = Path(ctx["engine_path"])
    log = work / "overlay_cells.log"
    with log.open("w") as h:
        env = dict(os.environ)
        # libgomp (lightgbm): torch lib bundle có sẵn — thêm vào LD_LIBRARY_PATH nếu thiếu.
        torch_lib = (
            Path(sys.executable).parent.parent
            / "lib/python3.13/site-packages/torch/lib"
        )
        if torch_lib.is_dir():
            ld = env.get("LD_LIBRARY_PATH", "")
            if str(torch_lib) not in ld:
                env["LD_LIBRARY_PATH"] = f"{torch_lib}{':' + ld if ld else ''}"
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _DRIVER,
                work.as_posix(),
                "kaggle/phase-h20d-0531-pillar2/notebook.ipynb",
                json.dumps(OVERLAY_CELL_ORDER),
                code_dir.as_posix(),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        for line in proc.stdout:
            h.write(line)
            h.flush()
        proc.wait()
    if proc.returncode != 0:
        tail = log.read_text().splitlines()[-30:]
        raise RuntimeError(f"overlay cells exit {proc.returncode}:\n" + "\n".join(tail))
    sub = work / "submission.csv"
    if not sub.exists():
        raise RuntimeError("overlay xong nhưng submission.csv biến mất")
    ctx["submission_csv"] = str(sub)
    return ctx
