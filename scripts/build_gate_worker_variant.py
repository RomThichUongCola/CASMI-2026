"""Cổng analog worker-safe: vá vào TỆP casmi/engine.py để tiến trình con cũng nạp.

Bài học 26/10: `Engine.generate` bị patch trong tiến trình chính không có tác dụng —
engine chạy ở tiến trình con (spawn), con nạp lại mô-đun từ đĩa. Bằng chứng: bản ghi
`_GEN_STORE` rỗng, và gk20 chỉ đổi điểm nhờ `E.cfg.gen_n_analog = 20` đi theo cfg,
tức thực chất là K=20 KHÔNG cổng (trùng v17 = 0,456).

Ở đây: chèn wrapper vào cuối `<V4CODE>/casmi/engine.py` (V4CODE đã là bản sao ghi được
do patch v43 tạo ra) kèm atexit in GATE_STATS, để log kernel chứng minh cổng có chạy
trong tiến trình con hay không.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "kaggle", "submit-pubv28")
DST = os.path.join(ROOT, "kaggle", "submit-pubv28-gatew")

WEAK_K = int(os.environ.get("GATE_K", "20"))
TAU = float(os.environ.get("GATE_TAU", "0.6"))

nb = json.load(open(os.path.join(SRC, "notebook.ipynb")))
os.makedirs(DST, exist_ok=True)

ANCHOR = "V4CODE = V43_DETERMINISM['work_source_root']\n"
tgt = None
for c in nb["cells"]:
    if ANCHOR in "".join(c["source"]):
        tgt = c
        break
assert tgt is not None, "khong tim thay o dat V4CODE sau patch v43"

PATCH = ANCHOR + '''
# --- worker-safe analog gate: vá TỆP mô-đun để tiến trình con (spawn) cũng nạp ---
_GF_PATH = os.path.join(V4CODE, 'casmi', 'engine.py')
_GF_CODE = """


# ---- worker-safe analog gate (appended by notebook) ----
_GF_ORIG_GENERATE = Engine.generate
_GF_STATS = {'calls': 0, 'weak': 0, 'gen': 0}
def _gf_generate(self, analogs, target, exclude_keys):
    _keep = self.cfg.gen_n_analog
    _weak = (not analogs) or (float(analogs[0][1]) < __TAU__)
    self.cfg.gen_n_analog = __WEAK_K__ if _weak else min(_keep, 6)
    try:
        _out = _GF_ORIG_GENERATE(self, analogs, target, exclude_keys)
    finally:
        self.cfg.gen_n_analog = _keep
    _GF_STATS['calls'] += 1
    _GF_STATS['weak'] += int(_weak)
    _GF_STATS['gen'] += len(_out)
    return _out
Engine.generate = _gf_generate
import atexit as _atexit
_atexit.register(lambda: print('GATE_STATS', _GF_STATS, flush=True))
""".replace('__WEAK_K__', str(__WEAK_K__)).replace('__TAU__', repr(__TAU__))
if '_GF_STATS' not in open(_GF_PATH).read():
    with open(_GF_PATH, 'a') as _f:
        _f.write(_GF_CODE)
print('worker-safe gate appended to', _GF_PATH, flush=True)
'''.replace("__WEAK_K__", str(WEAK_K)).replace("__TAU__", repr(TAU))

src = "".join(tgt["source"])
assert src.count(ANCHOR) == 1
tgt["source"] = src.replace(ANCHOR, PATCH).splitlines(keepends=True)

with open(os.path.join(DST, "notebook.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False)

meta = json.load(open(os.path.join(SRC, "kernel-metadata.json")))
meta["id"] = "cngnguynhuuz/casmi26-sub-gatew"
meta["title"] = "casmi26-sub-gatew"
meta["code_file"] = "notebook.ipynb"
with open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

print("wrote", DST, f"WEAK_K={WEAK_K} TAU={TAU}")
