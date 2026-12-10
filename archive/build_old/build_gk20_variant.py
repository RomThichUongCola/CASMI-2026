"""Dựng biến thể gk20: mở 20 parent CHỈ khi analog mạnh nhất yếu.

Cơ chế: rig Class-3 đo được K=6 -> 20 tăng recall 54% -> 68%, nhưng public v17
(mở 20 toàn cục) mất 0,008 vì phá các ca retrieval đã đúng. Cổng theo độ mạnh
analog giữ K=6 ở ca mạnh và chỉ mở rộng ở ca yếu.
"""
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "kaggle", "submit-pubv28")
DST = os.path.join(ROOT, "kaggle", "submit-pubv28-gk20")
os.makedirs(DST, exist_ok=True)

nb = json.load(open(os.path.join(SRC, "notebook.ipynb")))
cell = nb["cells"][51]
src = "".join(cell["source"])

ANCHOR_IMPORT = "from casmi.engine import Engine, EngineCfg, FEATURES\n"
PATCH = ANCHOR_IMPORT + """
# --- gk20: mo rong parent co cong, chi khi analog manh nhat yeu ---
_GK20_K = 20
_GK20_TAU = 0.6
_ORIG_GENERATE = Engine.generate
def _gated_generate(self, analogs, target, exclude_keys):
    keep = self.cfg.gen_n_analog
    weak = (not analogs) or (float(analogs[0][1]) < _GK20_TAU)
    wanted = _GK20_K if weak else min(keep, 6)
    self.cfg.gen_n_analog = wanted
    try:
        out = _ORIG_GENERATE(self, analogs, target, exclude_keys)
    finally:
        self.cfg.gen_n_analog = keep
    _GK20_STATS.append((1 if weak else 0, len(out)))
    return out
Engine.generate = _gated_generate
_GK20_STATS = []
print('gk20 gate ON: K=20 khi top analog sim < %.2f, nguoc lai K=6' % _GK20_TAU, flush=True)
"""
assert src.count(ANCHOR_IMPORT) == 1, "anchor import khong khop 1 lan"
src = src.replace(ANCHOR_IMPORT, PATCH)

ANCHOR_ENGINE = "L, E = _external_reference_engine(_EXTERNAL_REFERENCE_STATE, L, P, tfp, bank)\n"
assert src.count(ANCHOR_ENGINE) == 1, "anchor engine khong khop 1 lan"
src = src.replace(ANCHOR_ENGINE, ANCHOR_ENGINE + "E.cfg.gen_n_analog = _GK20_K\n")

cell["source"] = src.splitlines(keepends=True)

with open(os.path.join(DST, "notebook.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False)

meta = json.load(open(os.path.join(SRC, "kernel-metadata.json")))
meta["id"] = "cngnguynhuuz/casmi26-sub-gk20"
meta["title"] = "casmi26-sub-gk20"
meta["code_file"] = "notebook.ipynb"
with open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

print("wrote", DST)
