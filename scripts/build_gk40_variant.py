"""Dựng biến thể gk40: mở 40 parent + trần sinh 600 CHỈ khi analog mạnh nhất yếu.

Nối tiếp gk20. Rig Class-3 cho thấy recall tăng đơn điệu theo K (6 -> 20: 60% -> 68%)
và chưa từng đo K=40/cap=600 trên LB. Cổng theo độ mạnh analog giữ nguyên K=6 ở ca
mạnh nên không đụng tới các ca retrieval đã đúng.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "kaggle", "submit-pubv28")
DST = os.path.join(ROOT, "kaggle", "submit-pubv28-gk40")
os.makedirs(DST, exist_ok=True)

K = int(os.environ.get("GK_K", "40"))
CAP = int(os.environ.get("GK_CAP", "600"))

nb = json.load(open(os.path.join(SRC, "notebook.ipynb")))
cell = nb["cells"][51]
src = "".join(cell["source"])

ANCHOR_IMPORT = "from casmi.engine import Engine, EngineCfg, FEATURES\n"
PATCH = ANCHOR_IMPORT + """
# --- gk40: mo rong parent + tran sinh CO CONG, chi khi analog manh nhat yeu ---
_GK_K = __K__
_GK_CAP = __CAP__
_GK_TAU = 0.6
_GK_STATS = []
_ORIG_GENERATE = Engine.generate
def _gated_generate(self, analogs, target, exclude_keys):
    keep_k = self.cfg.gen_n_analog
    keep_cap = self.cfg.gen_max_total
    weak = (not analogs) or (float(analogs[0][1]) < _GK_TAU)
    if weak:
        self.cfg.gen_n_analog = _GK_K
        self.cfg.gen_max_total = max(keep_cap, _GK_CAP)
    else:
        self.cfg.gen_n_analog = min(keep_k, 6)
    try:
        out = _ORIG_GENERATE(self, analogs, target, exclude_keys)
    finally:
        self.cfg.gen_n_analog = keep_k
        self.cfg.gen_max_total = keep_cap
    _GK_STATS.append((int(weak), len(out)))
    return out
Engine.generate = _gated_generate
print('gk40 gate ON: K=__K__/cap=__CAP__ khi top analog sim < 0.60, nguoc lai K=6', flush=True)
""".replace("__K__", str(K)).replace("__CAP__", str(CAP))
assert src.count(ANCHOR_IMPORT) == 1, "anchor import khong khop 1 lan"
src = src.replace(ANCHOR_IMPORT, PATCH)

ANCHOR_ENGINE = "L, E = _external_reference_engine(_EXTERNAL_REFERENCE_STATE, L, P, tfp, bank)\n"
assert src.count(ANCHOR_ENGINE) == 1, "anchor engine khong khop 1 lan"
src = src.replace(ANCHOR_ENGINE, ANCHOR_ENGINE + "E.cfg.gen_n_analog = _GK_K\n")
# KHONG dat tran toan cuc: ca manh phai giu nguyen tran goc 150, chi nhanh yeu moi len 300

# ghi lại thống kê cổng để biết nhánh yếu có kích hoạt trên tập đang chạy hay không
cell["source"] = src.splitlines(keepends=True)
nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                    "source": r'''
# ---- gk40 gate statistics ----
try:
    import json as _js
    _weak = [n for w, n in _GK_STATS if w]
    _strong = [n for w, n in _GK_STATS if not w]
    _js.dump(dict(calls=len(_GK_STATS), weak=len(_weak), strong=len(_strong),
                  mean_gen_weak=(sum(_weak) / max(1, len(_weak))),
                  mean_gen_strong=(sum(_strong) / max(1, len(_strong))),
                  K=_GK_K, CAP=_GK_CAP, tau=_GK_TAU),
             open('gk40_stats.json', 'w'), indent=1)
    print('GK40 GATE', dict(calls=len(_GK_STATS), weak=len(_weak), strong=len(_strong)), flush=True)
except Exception as _e:
    print('gk40 stats failed', repr(_e), flush=True)
'''.splitlines(keepends=True)})

with open(os.path.join(DST, "notebook.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False)

meta = json.load(open(os.path.join(SRC, "kernel-metadata.json")))
meta["id"] = "cngnguynhuuz/casmi26-sub-gk40"
meta["title"] = "casmi26-sub-gk40"
meta["code_file"] = "notebook.ipynb"
with open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

print("wrote", DST, f"K={K} cap={CAP}")
