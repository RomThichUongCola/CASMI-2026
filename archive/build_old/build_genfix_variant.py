"""genfix-lite: giữ nguyên danh sách, chỉ KÉO cấu trúc sinh tốt nhất lên hạng 3.

Vì sao: gk20 (K=20 có cổng) = 0,457 và v17 (K=20 không cổng) = 0,456, trong khi rig cho
thấy recall sinh TĂNG theo K. Vậy thiệt hại nằm ở khâu chấm lại: ứng viên sinh mới làm
ranker xáo top-5. Biến thể này không thêm ứng viên nào — chỉ hoán vị trong 25 hạng đầu:
với phân tử có lib_max < 0.9 (bằng chứng thư viện yếu), tìm cấu trúc sinh xếp hạng cao
nhất trong danh sách hiện tại và chuyển nó lên hạng 3. Hạng 1-2 không đổi.

Đúng mẫu c3r3 mà một đội công khai đã đo là có lợi.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "kaggle", "submit-pubv28")
DST = os.path.join(ROOT, "kaggle", "submit-pubv28-genfix")

LIB_TAU = float(os.environ.get("GENFIX_LIB_TAU", "0.9"))
POS = int(os.environ.get("GENFIX_POS", "3"))

nb = json.load(open(os.path.join(SRC, "notebook.ipynb")))
os.makedirs(DST, exist_ok=True)

# --- 1) thu khoá cấu trúc do Engine.generate sinh ra, theo khối lượng trung tính ---
cell = nb["cells"][51]
src = "".join(cell["source"])
ANCHOR = "from casmi.engine import Engine, EngineCfg, FEATURES\n"
PATCH = ANCHOR + """
# --- genfix-lite: thu khoa cau truc sinh, khong doi cau hinh engine ---
_GEN_STORE = {}
if not getattr(Engine.generate, '_genfix', False):
    _ORIG_GEN = Engine.generate
    def _rec_generate(self, analogs, target, exclude_keys):
        out = _ORIG_GEN(self, analogs, target, exclude_keys)
        try:
            _GEN_STORE.setdefault(round(float(target), 3), set()).update(
                str(g['key']) for g in out if g.get('key'))
        except Exception as _e:
            print('genfix record failed', repr(_e), flush=True)
        return out
    _rec_generate._genfix = True
    Engine.generate = _rec_generate
print('genfix-lite ON: chi keo cau truc sinh len hang %d khi lib_max < %.2f' % (__POS__, __TAU__), flush=True)
""".replace("__POS__", str(POS)).replace("__TAU__", repr(LIB_TAU))
assert src.count(ANCHOR) == 1, "anchor import khong khop"
cell["source"] = src.replace(ANCHOR, PATCH).splitlines(keepends=True)

# --- 2) ô cuối: hoán vị trong 25 hạng, không thêm ứng viên ---
FINAL = r'''
# ---- genfix-lite: promote best generated candidate to rank N on weak-library rows ----
def _genfix():
    import json as _json
    import numpy as _np, pandas as _pd
    _POS = __POS__
    _TAU = __TAU__
    _sub = _pd.read_csv('submission.csv', dtype=str, keep_default_na=False)
    _nms = te.groupby('molecule_id').nm.median().to_dict()
    _keys_all = sorted(_GEN_STORE)
    _aud = dict(promoted=0, gen_hit_weak=0, gen_hit_all=0, weak_rows=0, missing_store=0)
    if not _keys_all:
        print('GENFIX: khong thu duoc cau truc sinh nao', flush=True)
        return
    for _i, _row in _sub.iterrows():
        _mid = str(_row.molecule_id)
        _b = BASE.get(_mid) if 'BASE' in globals() else None
        if not _b or len(_b) < 3:
            continue
        _t = _nms.get(_mid)
        if _t is None or not _np.isfinite(_t):
            continue
        _t = round(float(_t), 3)
        _gk = _GEN_STORE.get(_t)
        if not _gk:
            _near = [k for k in _keys_all if abs(k - _t) <= 0.003]
            if len(_near) == 1:
                _gk = _GEN_STORE[_near[0]]
        if not _gk:
            _aud['missing_store'] += 1
            continue
        _aud['gen_hit_all'] += 1
        if float(_b[2]) >= _TAU:
            continue
        _aud['weak_rows'] += 1
        _aud['gen_hit_weak'] += 1
        _toks = [x for x in str(_row.smiles).split(';') if x]
        _IDENT = globals().get('metric_identity') or (lambda _s: chem.score_key(_s))
        _ks = [_IDENT(x) for x in _toks]
        _idx = next((_j for _j in range(_POS - 1, len(_toks)) if _ks[_j] in _gk), None)
        if _idx is None or _idx <= _POS - 1:
            continue
        _x = _toks.pop(_idx)
        _toks.insert(_POS - 1, _x)
        _sub.at[_i, 'smiles'] = ';'.join(_toks)
        _aud['promoted'] += 1
    _sub.to_csv('submission.csv', index=False)
    with open('genfix_audit.json', 'w') as _f:
        _json.dump(_aud, _f, indent=1)
    print('GENFIX', _aud, flush=True)

try:
    _genfix()
except Exception as _e:
    import traceback as _tb
    _tb.print_exc()
    print('GENFIX FAILED', repr(_e), flush=True)
'''.replace("__POS__", str(POS)).replace("__TAU__", repr(LIB_TAU))

nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                    "source": FINAL.splitlines(keepends=True)})
with open(os.path.join(DST, "notebook.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False)

meta = json.load(open(os.path.join(SRC, "kernel-metadata.json")))
meta["id"] = "cngnguynhuuz/casmi26-sub-genfix"
meta["title"] = "casmi26-sub-genfix"
meta["code_file"] = "notebook.ipynb"
with open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

print("wrote", DST, f"LIB_TAU={LIB_TAU} POS={POS}")
