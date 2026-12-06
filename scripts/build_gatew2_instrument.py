"""gatew2: dụng cụ đo — tìm ĐÚNG tệp mô-đun engine và đếm lời gọi thật.

gatew vá `<V4CODE>/casmi/engine.py` nhưng không in ra GATE_STATS, tức hoặc tiến trình con
nạp một bản casmi khác, hoặc `Engine.generate` không hề được gọi. Ở đây:
  1. in `casmi.engine.__file__` thật (sau khi mọi sys.path đã dựng xong),
  2. vá chính tệp đó (nếu ghi được; nếu không thì copy cả gói casmi ra thư mục ghi được
     và chèn lên đầu sys.path để tiến trình con thừa hưởng),
  3. bọc run/analogs/generate/candidates/features bằng bộ đếm và in khi tiến trình thoát.

Không nộp — chỉ đọc log.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "kaggle", "submit-pubv28")
DST = os.path.join(ROOT, "kaggle", "submit-pubv28-gatew2")
os.makedirs(DST, exist_ok=True)

nb = json.load(open(os.path.join(SRC, "notebook.ipynb")))

ANCHOR = "sys.path.insert(0, V4CODE)\n"
tgt = None
for c in nb["cells"]:
    if ANCHOR in "".join(c["source"]):
        tgt = c
        break
assert tgt is not None, "khong tim thay o chen sys.path"

INSTR = ANCHOR + r'''
# --- gatew2: dinh vi module engine that va dem loi goi ---
def _gw2_install():
    import importlib, os, shutil, sys
    import casmi.engine as _ce
    path = _ce.__file__
    print('GW2 ENGINE_FILE', path, flush=True)
    code = r"""


# ---- gatew2 instrumentation (appended) ----
_GW2 = {'run': 0, 'analogs': 0, 'generate': 0, 'candidates': 0, 'features': 0, 'gen_items': 0}
def _gw2_wrap(name):
    _orig = getattr(Engine, name, None)
    if _orig is None or getattr(_orig, '_gw2', False):
        return
    def _w(self, *a, **k):
        _GW2[name] += 1
        out = _orig(self, *a, **k)
        if name == 'generate':
            try:
                _GW2['gen_items'] += len(out)
            except Exception:
                pass
        return out
    _w._gw2 = True
    setattr(Engine, name, _w)
for _n in ('run', 'analogs', 'generate', 'candidates', 'features'):
    _gw2_wrap(_n)
import atexit as _atexit, os as _os
_atexit.register(lambda: print('GW2_STATS', _GW2, _os.getpid(), flush=True))
"""
    try:
        with open(path, 'a') as f:
            f.write(code)
        print('GW2 patched in place:', path, flush=True)
        return
    except Exception as exc:
        print('GW2 in-place failed:', type(exc).__name__, exc, flush=True)
    dst = '/kaggle/working/casmi_gw2'
    src_root = os.path.dirname(os.path.dirname(path))
    if os.path.exists(dst):
        shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src_root, dst)
    with open(os.path.join(dst, 'casmi', 'engine.py'), 'a') as f:
        f.write(code)
    sys.path.insert(0, dst)
    for mod in [m for m in list(sys.modules) if m == 'casmi' or m.startswith('casmi.')]:
        del sys.modules[mod]
    importlib.invalidate_caches()
    import casmi.engine as _ce2
    print('GW2 copied package, now:', _ce2.__file__, flush=True)

_gw2_install()
'''

src = "".join(tgt["source"])
assert src.count(ANCHOR) == 1, "anchor sys.path khong khop 1 lan"
tgt["source"] = src.replace(ANCHOR, INSTR).splitlines(keepends=True)

with open(os.path.join(DST, "notebook.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False)

meta = json.load(open(os.path.join(SRC, "kernel-metadata.json")))
meta["id"] = "cngnguynhuuz/casmi26-sub-gatew2"
meta["title"] = "casmi26-sub-gatew2"
meta["code_file"] = "notebook.ipynb"
with open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

print("wrote", DST)
