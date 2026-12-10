"""Fork chèn Class-3 vào HẠNG 5, xếp ứng viên sinh theo hạng parent.

Vì sao thiết kế này khác ba lượt nộp trước:
  - Ba lượt trước lấy `_gen[0]` — ứng viên đầu danh sách sinh, gần như ngẫu nhiên.
    Rig đo lại (29/10): chọn ngẫu nhiên trong ~100 ứng viên ⇒ đúng ~1%.
  - Xếp theo **hạng của parent** (analog đã sinh ra ứng viên đó) cho `top1 = 0,172` ở
    M=0 — gấp 4 lần bộ chọn mảnh phổ, và không cần mô hình nào.
  - Vị trí chèn: hạng 5. Đo trên holdout, chi phí chèn ở hạng 5 là −0,0005/phân tử
    (so với −0,392 ở hạng 1, −0,0101 ở hạng 3). Hạng 5 là chỗ gần như miễn phí.

Lợi ích kỳ vọng tính từ rig: f · p / r = 0,32 × 0,172 / 5 ≈ +0,011.

Ràng buộc kỹ thuật đã biết: pipeline chạy trong tiến trình con nên ô overlay KHÔNG có
`L, P, tfp`. Cell này tự dựng Library/Pool/Engine từ asset v4g — đúng đường đi mà rig
Class-3 đã chạy được.
"""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "kaggle", "fork-m477")
DST = os.environ.get("C3_OUT") or os.path.join(ROOT, "kaggle", "fork-c3r5")
KID = os.environ.get("C3_ID", "cngnguynhuuz/casmi26-fork-c3r5")

K = int(os.environ.get("C3_K", "20"))
CAP = int(os.environ.get("C3_CAP", "150"))
POS = int(os.environ.get("C3_POS", "5"))
BUDGET = int(os.environ.get("C3_BUDGET_S", "2400"))
# Cổng chèn. "none" = chèn mọi phân tử có ứng viên sinh (bản c3r1/c3r5).
# "formula" = chỉ chèn khi ứng viên sinh CÙNG CÔNG THỨC với hạng-1 của pipeline — biến
# phép chèn thành "thay đồng phân", và không đụng hạng 1 khi pipeline đã đúng.
GATE = os.environ.get("C3_GATE", "none")

CELL = (
    r"""
# ── Class-3 channel: sinh ứng viên, xếp theo hạng parent, chèn hạng __POS__ ───────────────────
# Nguồn ý tưởng: rig Class-3 (scripts/class3_rig.py). Đo trên rig: recall 0,776 và
# `top1` theo hạng parent = 0,172 (so với 0,043 nếu xếp bằng đặc trưng mảnh phổ, và ~0,01
# nếu lấy ứng viên đầu danh sách). Vị trí chèn chọn bằng chi phí đo trên holdout.
def _c3_rank_channel():
    import glob as _glob, json as _json, os as _os, sys as _sys, time as _time
    import numpy as _np, pandas as _pd

    from pathlib import Path as _Path
    from rdkit import Chem as _Chem, RDLogger as _RDLogger
    from rdkit.Chem import rdMolDescriptors as _RDM
    _RDLogger.DisableLog('rdApp.*')

    _K, _CAP, _POS, _BUDGET = __K__, __CAP__, __POS__, __BUDGET__
    _GATE = __GATE__
    _aud = dict(status='started', inserted=0, processed=0, gen_nonempty=0,
                already_present=0, errors=0, budget_hit=0, seconds=0.0,
                gate_blocked=0, pos=_POS, k=_K, cap=_CAP, gate=_GATE)
    _t0 = _time.time()

    def _canon(s):
        try:
            m = _Chem.MolFromSmiles(str(s))
            return _Chem.MolToSmiles(m) if m is not None else None
        except Exception:
            return None

    # 1) dữ liệu thi đấu
    _comp = next((p for p in (_Path('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra'),
                              _Path('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra'))
                  if (p / 'test.parquet').is_file()), None)
    if _comp is None:
        raise FileNotFoundError('competition data not mounted')
    _te = _pd.read_parquet(_comp / 'test.parquet')

    # 2) asset + engine (tự dựng, vì pipeline chạy ở tiến trình con)
    def _find(name):
        hits = _glob.glob(_os.path.join('/kaggle/input', '**', name), recursive=True)
        if not hits:
            raise FileNotFoundError(name)
        return sorted(hits, key=len)[0]

    _CODE = _os.path.dirname(_os.path.dirname(_find('casmi26-v4b-models/code/casmi/engine.py')))
    _sys.path.insert(0, _CODE)
    from casmi.build import build_spec_cache as _bsc
    from casmi.library import Library as _Library
    from casmi.pool import Pool as _Pool
    from casmi.engine import Engine as _Engine, EngineCfg as _EngineCfg
    from casmi import chem as _chem

    _POOL = _os.path.dirname(_find('pool_meta.parquet'))
    _WORK = '/kaggle/tmp/c3work'
    _os.makedirs(_WORK, exist_ok=True)
    for _n in ('pool_meta.parquet', 'pool_fp.npy', 'fp_bits.npy',
               'train_structs.parquet', 'train_fp_sel.npy'):
        _dst = _os.path.join(_WORK, _n)
        if not _os.path.exists(_dst):
            _os.symlink(_os.path.join(_POOL, _n), _dst)
    _bsc(str(_comp / 'train.parquet'), _WORK)

    _L = _Library(_WORK)
    _P = _Pool(_WORK, load_frag=False)
    _tfp = _np.load(_os.path.join(_WORK, 'train_fp_sel.npy'))
    _eng = _Engine(_L, _P, _tfp,
                   _EngineCfg(generate=True, gen_n_analog=_K, gen_max_total=_CAP,
                              gen_max_per_parent=60, gen_min_sim=0.3),
                   bank=None, verbose=False)
    _aud['engine_seconds'] = round(_time.time() - _t0, 1)

    # 3) chèn
    _sub = _pd.read_csv('submission.csv', dtype=str, keep_default_na=False)
    for _i, _row in _sub.iterrows():
        if _time.time() - _t0 > _BUDGET:
            _aud['budget_hit'] = 1
            break
        _mid = str(_row.molecule_id)
        _toks = [x for x in str(_row.smiles).split(';') if x]
        if not _toks:
            continue
        try:
            _g = _te[_te.molecule_id == _row.molecule_id]
            if not len(_g):
                continue
            _nm = _chem.neutral_mass(_g.precursor_mz.values.astype(_np.float64),
                                     _g.adduct.astype(str).values)
            _nm = _nm[_np.isfinite(_nm)]
            if not len(_nm):
                continue
            _target = float(_np.median(_nm))
            _spectra = [dict(mz=_np.asarray(_r.ms2_mzs, _np.float32),
                             it=_np.asarray(_r.ms2_normalized_intensities, _np.float32),
                             mode=int(1 if str(_r.ionization_mode).lower().startswith('pos') else -1))
                        for _r in _g.itertuples()]
            _analogs = _eng.analogs(_spectra, _target, exclude=None)
            _win = _P.window(_target, 10.0)
            if not len(_win):
                _win = _P.window(_target, 30.0)
            _seen = set(_P.key[_c] for _c in _win)
            _gen = _eng.generate(_analogs, _target, _seen)
            _aud['processed'] += 1
            if not _gen:
                continue
            _aud['gen_nonempty'] += 1
            # xếp theo HẠNG PARENT — tín hiệu mạnh nhất đo được trên rig
            _pos_of = {_s: _j for _j, _s in enumerate([_a[0] for _a in _analogs])}
            _gen = sorted(_gen, key=lambda _x: _pos_of.get(_x.get('parent'), 10 ** 6))
            _have = {_canon(_t) for _t in _toks}
            _pick = None
            for _cand in _gen:
                _cs = _canon(_cand.get('smiles'))
                if not _cs:
                    continue
                if _cs in _have:
                    _aud['already_present'] += 1
                    continue
                _pick = str(_cand['smiles'])
                break
            if _pick is None:
                continue
            # Chỉ áp cổng khi danh sách là THẬT (>=5 ứng viên). Ở lượt commit, pipeline chạy
            # chế độ smoke và phần lớn danh sách chỉ có 1 placeholder — áp cổng ở đó sẽ chặn
            # gần như tất cả và làm audit commit trông như overlay không chạy.
            if _GATE == 'formula' and len(_toks) >= 5:
                # Cổng: ứng viên sinh phải CÙNG CÔNG THỨC với hạng-1 của pipeline.
                # Khi đó phép chèn là thay đồng phân (đúng chế độ lỗi thật của bộ chấm),
                # và nếu hạng-1 của pipeline đúng thì hạng 1 vẫn không bị đụng.
                _f1 = _fp = None
                try:
                    _m1 = _Chem.MolFromSmiles(str(_toks[0]))
                    _mp = _Chem.MolFromSmiles(str(_pick))
                    _f1 = _RDM.CalcMolFormula(_m1) if _m1 is not None else None
                    _fp = _RDM.CalcMolFormula(_mp) if _mp is not None else None
                except Exception:
                    _f1 = _fp = None
                if _f1 is None or _fp is None or _f1 != _fp:
                    _aud['gate_blocked'] += 1
                    continue
            _out = _toks[:_POS - 1] + [_pick] + _toks[_POS - 1:]
            _res, _seen_c = [], set()
            for _x in _out:
                _cx = _canon(_x)
                if _cx is None:
                    continue
                if _cx in _seen_c:
                    continue
                _seen_c.add(_cx)
                _res.append(_x)
                if len(_res) >= 25:
                    break
            if _canon(_pick) not in {_canon(_x) for _x in _res}:
                continue                      # cấu trúc sinh bị khử trùng lặp mất
            _have2 = {_canon(_x) for _x in _toks}
            if _canon(_pick) in _have2:
                continue                      # không thêm được gì mới
            _sub.at[_i, 'smiles'] = ';'.join(_res)
            _aud['inserted'] += 1
        except Exception as _e:
            _aud['errors'] += 1
            if _aud['errors'] <= 3:
                print('C3 row error', _mid, repr(_e), flush=True)

    _sub.to_csv('submission.csv', index=False)
    _aud['status'] = 'applied'
    _aud['seconds'] = round(_time.time() - _t0, 1)
    with open('c3_rank_channel.json', 'w') as _f:
        _json.dump(_aud, _f, indent=1)
    print('C3 RANK CHANNEL', _aud, flush=True)


try:
    _c3_rank_channel()
except Exception as _e:
    import traceback as _tb
    _tb.print_exc()
    print('C3 RANK CHANNEL FAILED', repr(_e), flush=True)
    try:
        import json as _j
        with open('c3_rank_channel.json', 'w') as _f:
            _j.dump(dict(status='failed', exception=repr(_e)[:600]), _f, indent=1)
    except Exception:
        pass
""".replace("__K__", str(K))
    .replace("__CAP__", str(CAP))
    .replace("__POS__", str(POS))
    .replace("__BUDGET__", str(BUDGET))
    .replace("__GATE__", repr(GATE))
)

nb = json.load(open(os.path.join(SRC, "notebook.ipynb")))
os.makedirs(DST, exist_ok=True)
nb["cells"].append(
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": CELL.splitlines(keepends=True),
    }
)
with open(os.path.join(DST, "notebook.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False)

meta = json.load(open(os.path.join(SRC, "kernel-metadata.json")))
meta["id"] = KID
meta["title"] = KID.split("/")[-1]
meta["code_file"] = "notebook.ipynb"
# Rig Class-3 lấy pool_meta.parquet / pool_fp.npy / train_fp_sel.npy từ dataset này; fork
# 0,477 không gắn sẵn nó. Thiếu là ô overlay chết ở bước _find('pool_meta.parquet').
_need = "ahmedberatozer/casmi26-v2-pool"
_src = list(meta.get("dataset_sources") or [])
if _need not in _src:
    _src.append(_need)
meta["dataset_sources"] = _src
with open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

print("wrote", DST, f"K={K} CAP={CAP} POS={POS} BUDGET={BUDGET}s")
