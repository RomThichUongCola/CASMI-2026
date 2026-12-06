"""Notebook: đo TRẦN THẬT của Class 3 — đáp án có nằm trong danh sách 25 không?

Khác mọi lần trước: tập truy vấn KHÔNG lấy từ train. Đây là 31 cấu trúc MassBank thật
sự vắng khỏi **cả** bể ứng viên 710k **lẫn** PubChem (đo ở 10 ppm, cửa sổ 150–1250 Da),
kèm phổ MS2 thật của chính chúng. Đó là xấp xỉ Class-3 trung thực nhất dữ liệu cho phép:
rig Class-3 cũ dùng phân tử train nên đáp án là bản sao gần trùng của hàng xóm, và nó
lạc quan ~10 lần trên LB.

Dựng từ notebook holdout (đã có sẵn cơ chế thay `test.parquet` + tính lại E004_PREFLIGHT),
thay ô HOLDOUT bằng ô dựng tập c3proxy:

  - `train.parquet`: symlink nguyên bản (không lọc gì — truy vấn vốn không nằm trong train)
  - `test.parquet`: 31 phổ MassBank, cường độ chuẩn hoá về max = 1 như định dạng cuộc thi
  - `sample_submission.csv`: 31 id

Đo: recall@25, MRR, phân bố hạng. Đây là phép đo QUYẾT ĐỊNH giữa hai hướng:
  recall cao  -> nút thắt là BỘ CHỌN  -> xây bộ chọn, đáng làm;
  recall thấp -> nút thắt là ĐỘ PHỦ/SINH -> dự án nhiều ngày, đừng tiêu lượt nộp.

Dùng:
    uv run python -I scripts/build_c3proxy_notebook.py
    kaggle kernels push -p kaggle/ho-c3proxy
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(
    ROOT, "kaggle", "holdout", "casmi26-ho-apexfull_ds_pub_tb5", "notebook.ipynb"
)
PROXY = os.environ.get(
    "PROXY_SET", "c3"
)  # 'c3' = vắng cả bể lẫn PubChem, 'c2' = có trong PubChem
TAG = os.environ.get("PROXY_TAG", "c3proxy" if PROXY == "c3" else "c2proxy")
OUT = os.path.join(ROOT, "kaggle", os.environ.get("PROXY_OUT", f"ho-{TAG}"))
KID = os.environ.get("C3P_ID", f"cngnguynhuuz/casmi26-ho-{TAG}")
ANCHOR = "HOLDOUT switch (thay cho SMOKE)"

if PROXY == "e180":
    # Enveda thật: phổ timsTOF do Enveda tự đo, đáp án có, 99,5% nằm trong bể 710k
    # nhưng chỉ 1,2% có trong thư viện công khai.
    # đọc theo lô: cả train.parquet không vừa bộ nhớ (2,5 triệu dòng có mảng đỉnh)
    import pyarrow.parquet as _pqr, pyarrow as _par
    _N = int(os.environ.get("E180_N", "250"))
    _pf = _pqr.ParquetFile(os.path.join(ROOT, "data", "raw", "train.parquet"))
    _cols = ["ingest_lib", "inchikey14", "molecular_formula", "adduct", "precursor_mz",
             "ionization_mode", "ms2_mzs", "ms2_normalized_intensities", "num_peaks",
             "instrument_type"]
    _rows, _seen = [], set()
    for _b in _pf.iter_batches(batch_size=20000, columns=_cols):
        _t = _par.Table.from_batches([_b]).to_pandas()
        _t = _t[_t.ingest_lib.astype(str) == "enveda-180"]
        for _r in _t.itertuples(index=False):
            _k = str(_r.inchikey14)
            if _k in _seen or _k == "None":
                continue
            _seen.add(_k); _rows.append(_r)
            if len(_rows) >= _N:
                break
        if len(_rows) >= _N:
            break
    d = pd.DataFrame([r._asdict() for r in _rows])
    print(f"lay {len(d)} phan tu enveda-180 (doc theo lo)", flush=True)
    d["key14"] = d.inchikey14.astype(str)
    d["formula"] = d.molecular_formula.astype(str)
    d["ms2_it"] = d.ms2_normalized_intensities
    d["ion_mode"] = d.ionization_mode.astype(str).str.lower().str.startswith("pos").astype(int)
    d["instrument"] = d.instrument_type.astype(str)
    PREFIX, LABEL = "e1", "Enveda-180 thật (99,5% trong bể, 1,2% thư viện công khai)"
elif PROXY == "c3":
    d = pd.read_parquet(os.path.join(ROOT, "artifacts", "class3_proxy.parquet"))
    PREFIX, LABEL = "c3p", "Class-3 thật (vắng cả bể lẫn PubChem)"
else:
    # Class 2 thật: cấu trúc CÓ trong PubChem nhưng không có phổ tham chiếu trong train.
    # Không lọc theo bể: cấu trúc có thể nằm trong COCONUT/ChEBI mà vẫn là Class 2.
    _pc = pd.read_csv(
        os.path.join(ROOT, "artifacts", "pubchem_cov", "pubchem_coverage_rows.csv")
    )
    _pc["found"] = _pc.found.astype(str).str.lower().isin(("true", "1"))
    d = pd.read_parquet(os.path.join(ROOT, "artifacts", "validation_external.parquet"))
    d = d.drop_duplicates("key14")
    d = d[d.key14.astype(str).isin(set(_pc.loc[_pc.found, "key14"].astype(str)))]
    PREFIX, LABEL = "c2p", "Class-2 thật (có trong PubChem, không có phổ trong train)"

items = []
MAXPEAK = int(os.environ.get("E180_PEAKS", "80"))
for i, r in enumerate(d.itertuples(index=False)):
    mz = np.asarray(r.ms2_mzs, float)
    it = np.asarray(r.ms2_it, float)
    mx = float(it.max()) if len(it) else 0.0
    it = it / mx if mx > 0 else it
    if len(mz) > MAXPEAK:                 # giữ đỉnh mạnh nhất: cắt bớt để notebook < 1 MB
        top = np.sort(np.argsort(it)[-MAXPEAK:])
        mz, it = mz[top], it[top]
    mz = np.round(mz, 4); it = np.round(it, 5)
    order = np.argsort(mz)
    items.append(
        dict(
            mid=f"{PREFIX}{i:03d}",
            k=str(r.key14),
            f=str(r.formula),
            p=round(float(r.precursor_mz), 5),
            a=str(r.adduct),
            m="positive" if int(r.ion_mode) > 0 else "negative",
            ins=str(r.instrument),
            x=mz[order].tolist(),
            y=it[order].tolist(),
        )
    )
print(f"{len(items)} phân tử | {LABEL} | adduct: {sorted({x['a'] for x in items})}")

CELL = r'''
"""C3PROXY switch: truy vấn = cấu trúc vắng cả bể 710k lẫn PubChem, phổ MassBank thật.

Không lọc train: truy vấn vốn không nằm trong train, nên train.parquet dùng nguyên bản
(chỉ symlink để khỏi nhân đôi 3 GB).
"""
import glob as _glob, json as _json, os as _os
import numpy as _np, pandas as _pd, pyarrow as _pa, pyarrow.parquet as _pq

P = _json.loads(__PAYLOAD__)
_auth = _os.path.realpath(COMP)          # thư mục dữ liệu thi đấu gốc, TRƯỚC khi bị ghi đè

_tmp = '/kaggle/temp'
if not (_os.path.isdir(_tmp) and _os.access(_tmp, _os.W_OK)):
    _tmp = '/kaggle/working'
SM = _os.path.join(_tmp, 'c3proxy_comp')
_os.makedirs(SM, exist_ok=True)

_tr = _os.path.join(SM, 'train.parquet')
if not _os.path.exists(_tr):
    # QUAN TRONG: phân tử truy vấn NẰM TRONG train.parquet (đó là nguồn phổ Enveda).
    # Không lọc thì pipeline khớp chính nó -> top-1 = 1,0 gia tao. Bỏ mọi phổ của chúng.
    _excl = set(x['k'] for x in P)
    import pyarrow.parquet as _pq2
    _f = _pq2.ParquetFile(_os.path.join(_auth, 'train.parquet'))
    _w = None; _kept = 0; _drop = 0
    for _b in _f.iter_batches(batch_size=100000):
        _t = _pa.Table.from_batches([_b])
        _mask = _pa.array([str(k) not in _excl for k in _t.column('inchikey14').to_pylist()])
        _t2 = _t.filter(_mask)
        _kept += _t2.num_rows; _drop += (_t.num_rows - _t2.num_rows)
        if _w is None:
            _w = _pq2.ParquetWriter(_tr, _t2.schema)
        if _t2.num_rows:
            _w.write_table(_t2)
    if _w is not None:
        _w.close()
    print(f'train DA LOC: giu {_kept:,} bo {_drop:,} (khoa truy van {len(_excl)})', flush=True)
    assert _drop > 0, 'khong bo duoc hang nao — kiem lai khoa'
print('train:', _tr, '->', _os.path.realpath(_tr), flush=True)

_rows = []
for _x in P:
    _rows.append(dict(
        molecule_id=_x['mid'], spectrum_id='s' + _x['mid'],
        ms2_mzs=_np.asarray(_x['x'], _np.float64),
        ms2_normalized_intensities=_np.asarray(_x['y'], _np.float64),
        base_peak_intensity=1.0,
        adduct=_x['a'], ionization_mode=_x['m'], instrument_type=_x['ins'],
        precursor_mz=_x['p'], collision_energy_orig=_np.nan,
        collision_energy_ev=_np.nan, collision_energy_orig_units=''))
_te = _pd.DataFrame(_rows)
_pq.write_table(_pa.Table.from_pandas(_te, preserve_index=False),
                _os.path.join(SM, 'test.parquet'))
_ids = sorted(_te.molecule_id.unique().tolist())
_pd.DataFrame({'molecule_id': _ids, 'smiles': 'CCO'}).to_csv(
    _os.path.join(SM, 'sample_submission.csv'), index=False)
print(f'c3proxy: {len(_te)} phổ / {len(_ids)} phân tử | '
      f'đỉnh trung vị {_te.ms2_mzs.apply(len).median():.0f}', flush=True)

_json.dump({m: 'C3' for m in _ids}, open('/kaggle/working/holdout_groups.json', 'w'))
_json.dump({x['mid']: x['k'] for x in P}, open('/kaggle/working/c3proxy_truth.json', 'w'))

COMP = SM
IS_RERUN = True

import platform as _platform, subprocess as _sp, rdkit as _rdkit
assert _platform.python_version_tuple()[:2] == ('3', '12')
_gpu = _sp.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                        text=True).strip()
E004_PREFLIGHT = dict(runtime_input_path=COMP, input_ids=_ids,
                      python=_platform.python_version(),
                      rdkit=_rdkit.__version__, gpu=_gpu)
print('C3PROXY', IS_RERUN, '| COMP', COMP, '| phân tử', len(_ids), flush=True)
'''

SCORE = r'''
"""Đo trần thật của Class 3: đáp án có trong danh sách 25 không, và ở hạng nào."""
import json as _j, collections as _c
import numpy as _np, pandas as _pd
from rdkit import Chem as _Chem, RDLogger as _RL
_RL.DisableLog('rdApp.*')

_truth = _j.load(open('/kaggle/working/c3proxy_truth.json'))
_sub = _pd.read_csv('submission.csv', dtype=str, keep_default_na=False)
_k = {str(r.molecule_id): [x for x in str(r.smiles).split(';') if x] for r in _sub.itertuples()}

def _k14(s):
    m = _Chem.MolFromSmiles(s)
    if m is None:
        return None
    try:
        v = _Chem.MolToInchiKey(m)
    except Exception:
        return None
    return v[:14] if v else None

rows = []
for _mid, _gk in _truth.items():
    toks = _k.get(_mid) or []
    ks = [_k14(x) for x in toks]
    rk = next((i + 1 for i, v in enumerate(ks) if v == _gk), None)
    rows.append(dict(m=_mid, n=len(toks), rank=rk))
df = _pd.DataFrame(rows)
v = df['rank'].fillna(99).values
rep = dict(n_mol=int(len(df)),
           n_cand_median=float(df.n.median()),
           n_cand_min=int(df.n.min()),
           recall25=round(float((df['rank'].notna()).mean()), 3),
           top1=round(float((v == 1).mean()), 3),
           top3=round(float((v <= 3).mean()), 3),
           mrr=round(float((1.0 / v).mean()), 4),
           rank_hist={str(a): b for a, b in sorted(_c.Counter(df['rank'].fillna(-1).astype(int)).items())})
_j.dump(rep, open('/kaggle/working/c3proxy_result.json', 'w'), indent=1)
print('\n=== TRẦN CLASS-3 THẬT (31 cấu trúc vắng cả bể lẫn PubChem) ===')
print(_j.dumps(rep, indent=1), flush=True)
# Nếu danh sách quá ngắn, khả năng cao là chế độ smoke, không phải pipeline hỏng.
assert rep['n_cand_median'] >= 20, 'danh sách ứng viên quá ngắn — nghi chế độ smoke, số liệu vô nghĩa'
'''


def code(src):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


nb = json.load(open(SRC))
# Khẳng định "engine-2 phủ mọi phân tử" đúng với holdout (mọi phân tử đều ở trong train),
# nhưng SAI về bản chất với Class-3 thật: engine-2 lấy ứng viên từ bể 710k, mà tập này
# được chọn đúng vì vắng bể. Ghi lại độ phủ thay vì chết.
_OLD = "assert _active <= set(map(str, ENG)), 'Engine 2 did not cover all active molecules'"
_NEW = (
    "_eng_cover = len(_active & set(map(str, ENG)))\n"
    "print(f'engine-2 phu {_eng_cover}/{len(_active)} phan tu "
    "(thap la DUNG voi Class-3 that)', flush=True)"
)
_hits = [
    i
    for i, c in enumerate(nb["cells"])
    if c["cell_type"] == "code" and _OLD in "".join(c["source"])
]
assert len(_hits) == 1, f"anchor engine-2 khớp {len(_hits)} lần, cần đúng 1"
_ci = _hits[0]
nb["cells"][_ci]["source"] = (
    "".join(nb["cells"][_ci]["source"]).replace(_OLD, _NEW).splitlines(True)
)
_OLD2 = (
    "assert _stage_meta['ice'].get('status') == 'ok', _stage_meta['ice']\n"
    "if (te.adduct == '[M+H]+').any():\n"
    "    assert _stage_meta['glacier'].get('status') == 'ok', _stage_meta['glacier']"
)
_NEW2 = (
    "_stages = {k: v.get('status') for k, v in _stage_meta.items()}\n"
    "print('stage meta:', _stages, flush=True)\n"
    "json.dump(_stages, open('/kaggle/working/c3proxy_stages.json', 'w'))"
)
_h2 = [
    i
    for i, c in enumerate(nb["cells"])
    if c["cell_type"] == "code" and _OLD2 in "".join(c["source"])
]
assert len(_h2) == 1, f"anchor stage-meta khớp {len(_h2)} lần, cần đúng 1"
_c2 = _h2[0]
nb["cells"][_c2]["source"] = (
    "".join(nb["cells"][_c2]["source"]).replace(_OLD2, _NEW2).splitlines(True)
)

_OLD3 = "    assert processed <= set(map(str, eng))"
_NEW3 = (
    "    _eng_uncov = sorted(processed - set(map(str, eng)))\n"
    "    if _eng_uncov:\n"
    "        print(f'E004: engine-2 khong phu {len(_eng_uncov)}/{len(processed)} "
    "phan tu (dung voi Class-3 that)', flush=True)\n"
    "        scope['ENG_UNCOVERED'] = len(_eng_uncov)"
)
_h3 = [
    i
    for i, c in enumerate(nb["cells"])
    if c["cell_type"] == "code" and _OLD3 in "".join(c["source"])
]
assert len(_h3) == 1, f"anchor postflight khớp {len(_h3)} lần, cần đúng 1"
_c3 = _h3[0]
nb["cells"][_c3]["source"] = (
    "".join(nb["cells"][_c3]["source"]).replace(_OLD3, _NEW3).splitlines(True)
)

_OLD5 = (
    "        'prefusion': {mid: scope['PREFUSION_LISTS'][mid] for mid in sorted(processed)},\n"
    "        'engine2': {mid: eng[mid] for mid in sorted(processed)},\n"
    "        'pubchem': {mid: pc.get(mid, {}) for mid in sorted(processed)},\n"
    "        'base_tail': {mid: scope['BASE_TAIL_CANDIDATES'][mid] for mid in sorted(processed)},"
)
_NEW5 = (
    "        'prefusion': {mid: scope['PREFUSION_LISTS'].get(mid, []) for mid in sorted(processed)},\n"
    "        'engine2': {mid: eng.get(mid, {}) for mid in sorted(processed)},\n"
    "        'pubchem': {mid: pc.get(mid, {}) for mid in sorted(processed)},\n"
    "        'base_tail': {mid: scope['BASE_TAIL_CANDIDATES'].get(mid, []) "
    "for mid in sorted(processed)},"
)
_h5 = [
    i
    for i, c in enumerate(nb["cells"])
    if c["cell_type"] == "code" and _OLD5 in "".join(c["source"])
]
assert len(_h5) == 1, f"anchor payload khớp {len(_h5)} lần, cần đúng 1"
_c5 = _h5[0]
nb["cells"][_c5]["source"] = (
    "".join(nb["cells"][_c5]["source"]).replace(_OLD5, _NEW5).splitlines(True)
)

_SIMPLE = [
    (
        "engine2_nonempty=sum(bool(eng[mid]['smiles']) for mid in processed),",
        "engine2_nonempty=sum(bool(eng.get(mid, {}).get('smiles')) for mid in processed),",
    ),
    (
        "assert all(eng[mid]['smiles'] and pc.get(mid, {}).get('pc') for mid in processed)",
        "assert all(eng.get(mid, {}).get('smiles') and pc.get(mid, {}).get('pc') "
        "for mid in processed)",
    ),
    (
        "_first = [s for s in PREFUSION_LISTS[_mid] if s and s != 'CCO']",
        "_first = [s for s in PREFUSION_LISTS.get(_mid, []) if s and s != 'CCO']",
    ),
]
for _o, _n in _SIMPLE:
    _hs = [
        i
        for i, c in enumerate(nb["cells"])
        if c["cell_type"] == "code" and _o in "".join(c["source"])
    ]
    assert len(_hs) == 1, f"anchor khớp {len(_hs)} lần (cần 1): {_o[:60]}"
    _c = _hs[0]
    nb["cells"][_c]["source"] = (
        "".join(nb["cells"][_c]["source"]).replace(_o, _n).splitlines(True)
    )

idx = [
    i
    for i, c in enumerate(nb["cells"])
    if c["cell_type"] == "code" and ANCHOR in "".join(c["source"])
]
assert len(idx) == 1, f"anchor khớp {len(idx)} lần, cần đúng 1"
ci = idx[0]
_CELL_S = CELL.replace("c3proxy", TAG).replace("C3PROXY", TAG.upper())
_SCORE_S = SCORE.replace("c3proxy", TAG).replace(
    "TRẦN CLASS-3 THẬT (31 cấu trúc vắng cả bể lẫn PubChem)", f"TRẦN {LABEL}"
)
nb["cells"][ci] = code(_CELL_S.replace("__PAYLOAD__", repr(json.dumps(items))))
nb["cells"].append(code(_SCORE_S))

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "notebook.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False)

meta = json.load(
    open(
        os.path.join(
            ROOT,
            "kaggle",
            "holdout",
            "casmi26-ho-apexfull_ds_pub_tb5",
            "kernel-metadata.json",
        )
    )
)
meta["id"] = KID
meta["title"] = KID.split("/")[-1].replace("-", " ")
meta["code_file"] = "notebook.ipynb"
meta["is_private"] = True
meta["enable_gpu"] = True
meta.pop("id_no", None)
ds = [
    d
    for d in meta["dataset_sources"]
    if d and not d.startswith("cngnguynhuuz/casmi26-holdout")
]
meta["dataset_sources"] = ds
with open(os.path.join(OUT, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)
print("wrote", OUT, "| datasets", len(ds), "| cell thay thế", ci)
