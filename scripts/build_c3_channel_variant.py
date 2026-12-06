"""Kênh Class-3 tự chứa: tự dựng Engine riêng trong ô cuối và gọi thẳng analogs/generate.

Vì sao không dùng patch: engine nền chạy trong tiến trình con và (theo bằng chứng ngày
26/10) không rõ có gọi `Engine.generate` hay không. Ở đây ta KHÔNG cần biết: tự tạo
`Engine(L, P, tfp, EngineCfg(generate=True), bank)` ngay trong ô cuối rồi gọi
`analogs()` + `generate()` bằng chính tiến trình đó — đúng đường đi mà rig Class-3 đã đo
(recall 58,5% / 69,5% / 78,0% với K=6/20/40).

Luật chèn: giữ nguyên hạng 1-2 (không bao giờ đụng top), chèn 1 cấu trúc sinh vào hạng 3
khi bằng chứng thư viện yếu (lib_max < LIB_TAU). Có trần thời gian để không đội runtime.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "kaggle", "submit-pubv28")
DST = os.environ.get("C3_OUT") or os.path.join(ROOT, "kaggle", "submit-pubv28-c3ch")
C3_ID = os.environ.get("C3_ID", "cngnguynhuuz/casmi26-sub-c3ch")

LIB_TAU = float(os.environ.get("C3_LIB_TAU", "0.9"))
K = int(os.environ.get("C3_K", "20"))
CAP = int(os.environ.get("C3_CAP", "300"))
POS = int(os.environ.get("C3_POS", "3"))
BUDGET = int(os.environ.get("C3_BUDGET_S", "1500"))

CELL = r'''
# ---- Class-3 channel: indépendant engine, insert generated structure at rank POS ----
def _c3_channel():
    import json as _json, time as _time
    import numpy as _np, pandas as _pd
    from casmi.engine import Engine, EngineCfg
    _TAU = __TAU__
    _K = __K__
    _CAP = __CAP__
    _POS = __POS__
    _BUDGET = __BUDGET__
    _IDENT = globals().get('metric_identity') or (lambda _s: chem.score_key(_s))
    _eng = Engine(L, P, tfp, EngineCfg(generate=True, gen_n_analog=_K, gen_max_total=_CAP,
                                       gen_max_per_parent=60, gen_min_sim=0.3),
                  bank=None, verbose=False)
    _sub = _pd.read_csv('submission.csv', dtype=str, keep_default_na=False)
    _aud = dict(weak_rows=0, processed=0, gen_nonempty=0, inserted=0, already_present=0,
                budget_hit=0, errors=0, seconds=0.0)
    _t0 = _time.time()
    for _i, _row in _sub.iterrows():
        if _time.time() - _t0 > _BUDGET:
            _aud['budget_hit'] = 1
            break
        _mid = str(_row.molecule_id)
        _b = BASE.get(_mid) if 'BASE' in globals() else None
        if not _b or len(_b) < 3 or float(_b[2]) >= _TAU:
            continue
        _aud['weak_rows'] += 1
        _toks = [x for x in str(_row.smiles).split(';') if x]
        _ks = [_IDENT(x) for x in _toks]
        try:
            _g = te[te.molecule_id == _row.molecule_id]
            _nms = chem.neutral_mass(_g.precursor_mz.values.astype(_np.float64),
                                     _g.adduct.astype(str).values)
            _nms = _nms[_np.isfinite(_nms)]
            if not len(_nms):
                continue
            _tgt = float(_np.median(_nms))
            _spectra = [dict(mz=_np.asarray(_r.ms2_mzs, _np.float32),
                             it=_np.asarray(_r.ms2_normalized_intensities, _np.float32),
                             mode=int(1 if str(_r.ionization_mode).lower().startswith('pos') else -1))
                        for _r in _g.itertuples()]
            _analogs = _eng.analogs(_spectra, _tgt, exclude=None)
            _win = P.window(_tgt, 10.0)
            if not len(_win):
                _win = P.window(_tgt, 30.0)
            _seen = set(P.key[_c] for _c in _win)
            _gen = _eng.generate(_analogs, _tgt, _seen)
            _aud['processed'] += 1
            if not _gen:
                continue
            _aud['gen_nonempty'] += 1
            _pick = None
            for _cand in _gen:
                _ck = _cand.get('key')
                if not _ck:
                    continue
                if _ck in _ks:
                    _aud['already_present'] += 1
                    continue
                _pick = _cand
                break
            if _pick is None:
                continue
            _head = _toks[:_POS - 1]
            _out = list(_head) + [str(_pick['smiles'])]
            _seen2 = {x for x in _ks[:_POS - 1] if x is not None}
            for _x, _kx in zip(_toks[len(_head):], _ks[len(_head):]):
                if len(_out) >= 25:
                    break
                if _kx is None or _kx in _seen2:
                    continue
                _seen2.add(_kx); _out.append(_x)
            _sub.at[_i, 'smiles'] = ';'.join(_out)
            _aud['inserted'] += 1
        except Exception as _e:
            _aud['errors'] += 1
            if _aud['errors'] <= 3:
                print('C3 row error', _mid, repr(_e), flush=True)
    _aud['seconds'] = round(_time.time() - _t0, 1)
    _sub.to_csv('submission.csv', index=False)
    with open('c3_channel.json', 'w') as _f:
        _json.dump(_aud, _f, indent=1)
    print('C3 CHANNEL', _aud, flush=True)

try:
    _c3_channel()
except Exception as _e:
    import traceback as _tb
    _tb.print_exc()
    print('C3 CHANNEL FAILED', repr(_e), flush=True)
'''.replace("__TAU__", repr(LIB_TAU)).replace("__K__", str(K)).replace("__CAP__", str(CAP)) \
   .replace("__POS__", str(POS)).replace("__BUDGET__", str(BUDGET))

nb = json.load(open(os.path.join(SRC, "notebook.ipynb")))
os.makedirs(DST, exist_ok=True)
nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                    "source": CELL.splitlines(keepends=True)})
with open(os.path.join(DST, "notebook.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False)

meta = json.load(open(os.path.join(SRC, "kernel-metadata.json")))
meta["id"] = C3_ID
meta["title"] = C3_ID.split("/")[-1]
meta["code_file"] = "notebook.ipynb"
with open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

print("wrote", DST, f"LIB_TAU={LIB_TAU} K={K} CAP={CAP} POS={POS} BUDGET={BUDGET}s")
