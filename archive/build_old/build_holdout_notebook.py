"""Dựng notebook chạy đánh giá đầu-cuối trên holdout, từ notebook E006 đang dùng.

Chỉ thay ĐÚNG MỘT ô: ô 10 (công tắc SMOKE). Bản đồ notebook cho thấy cả hai engine
đều đọc `train.parquet` và `test.parquet` qua biến `COMP`, nên ghi bộ đôi tệp đã
sửa vào một thư mục ghi được rồi trỏ `COMP` sang đó là đủ — không phải sửa mã
engine, không phải sửa tầng fusion.

Ô mới làm bốn việc:
  1. đọc đặc tả holdout từ dataset `casmi26-holdout-h1`;
  2. ghi `train.parquet` đã lọc (bỏ phân tử nhóm FULL và phổ truy vấn nhóm PART);
  3. ghi `test.parquet` tổng hợp từ chính các dòng bị bỏ, đúng lược đồ test thật;
  4. ghi `sample_submission.csv` khớp — cell_08 và cell_28 đều assert tập
     molecule_id của nó bằng tập của test, thiếu là notebook chết.

Vì chọn theo khóa ghép chuỗi chứ không theo chỉ số dòng, notebook không phụ thuộc
thứ tự đọc file.
"""

from __future__ import annotations

import json
from pathlib import Path

SRC_NB = Path("kaggle/casmi26-v7c-e006-fraggap.ipynb")
OUT_NB = Path("kaggle/holdout/casmi26-holdout-h1.ipynb")
OUT_META = Path("kaggle/holdout/kernel-metadata.json")
CELL_INDEX = 10   # chỉ là giá trị mặc định; hàm main() tìm ô SMOKE theo NỘI DUNG
SLUG = "casmi26-holdout-h1"
import os
# Bật bằng biến môi trường để dựng cả bản gốc lẫn bản có cổng GLACIER.
GATE_GL = os.environ.get('GATE_GL') == '1'

HOLDOUT_CELL = r'''"""HOLDOUT switch (thay cho SMOKE).

Chạy đánh giá đầu-cuối trên một holdout dựng từ train: 400 phân tử, phổ của chúng
bị bỏ khỏi thư viện, rồi đưa vào như thể là tập test. Vì ta biết đáp án, lần chạy
này đo được MRR@25 thật của TOÀN pipeline theo từng lớp — thứ mà harness cục bộ
(cần GPU + dataset đóng gói) không đo được.

  FULL (200 phân tử): bỏ mọi dòng khỏi train -> cấu trúc vẫn có trong
    COCONUT/ChEBI/PubChem nhưng không còn phổ tham chiếu. Đây là Class 2.
  PART (200 phân tử): chỉ bỏ các phổ làm truy vấn, giữ phần còn lại làm tham
    chiếu. Đây là Class 1.

Xem docs/nhat-ky.md và scripts/build_holdout.py.
"""
import glob as _glob, json as _json, os as _os
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq

_hits = sorted(_glob.glob('/kaggle/input/**/query_keys.csv', recursive=True), key=len)
assert _hits, 'không thấy dataset holdout (query_keys.csv)'
HOLD = _os.path.dirname(_hits[0])
print('holdout spec:', HOLD)


def _hkey(ik, pm, ad, bpi, npk):
    """Khóa ghép khớp chính xác với bản dựng cục bộ: repr(float64) round-trip."""
    return f"{ik}|{pm!r}|{ad}|{bpi!r}|{int(npk)}"


_qk = pd.read_csv(_os.path.join(HOLD, 'query_keys.csv'), dtype={'key': str})
_qk['molecule_id'] = _qk['molecule_id'].astype(str)
_qmap = dict(zip(_qk['key'], zip(_qk['molecule_id'], _qk['group'].astype(str))))
_drop_mol = set(pd.read_csv(_os.path.join(HOLD, 'drop_molecules.csv')).inchikey14.astype(str))
_drop_part = set(pd.read_csv(_os.path.join(HOLD, 'drop_spectra_part.csv'),
                             dtype={'key': str}).key.astype(str))
print(f'holdout: {_qk.molecule_id.nunique()} phân tử | {len(_qk)} phổ truy vấn | '
      f'bỏ {len(_drop_mol)} phân tử + {len(_drop_part)} phổ rời')

# Ghi vào thư mục TẠM, không phải /kaggle/working: train.parquet đã lọc nặng ~3 GB
# và /kaggle/working được lưu thành output của kernel version — nhét 3 GB vào đó
# làm bước lưu chậm khủng khiếp và có thể vượt hạn mức. /kaggle/temp là chỗ tạm.
_tmp = '/kaggle/temp'
if not (_os.path.isdir(_tmp) and _os.access(_tmp, _os.W_OK)):
    _tmp = '/kaggle/working'
SM = _os.path.join(_tmp, 'holdout_comp')
_os.makedirs(SM, exist_ok=True)
print('thư mục tạm cho holdout:', SM)
_pf = pq.ParquetFile(_os.path.join(COMP, 'train.parquet'))
_schema = _pf.schema_arrow
_writer = None
_qparts = []
_ndrop = 0
for _i in range(_pf.metadata.num_row_groups):
    _t = _pf.read_row_group(_i).to_pandas()
    _t['_hkey'] = [_hkey(a, b, c, d, e) for a, b, c, d, e in zip(
        _t.inchikey14.astype(str), _t.precursor_mz, _t.adduct.astype(str),
        _t.base_peak_intensity, _t.num_peaks)]
    _sel = _t['_hkey'].isin(_qmap)
    if _sel.any():
        _qparts.append(_t.loc[_sel].copy())
    _keep = (~_t.inchikey14.astype(str).isin(_drop_mol)) & (~_t['_hkey'].isin(_drop_part))
    _ndrop += int((~_keep).sum())
    _out = _t.loc[_keep].drop(columns=['_hkey'])
    _tbl = pa.Table.from_pandas(_out, preserve_index=False).cast(_schema)
    if _writer is None:
        _writer = pq.ParquetWriter(_os.path.join(SM, 'train.parquet'), _schema)
    _writer.write_table(_tbl)
    del _t, _out, _tbl
    if (_i + 1) % 5 == 0:
        print(f'  row group {_i + 1}/{_pf.metadata.num_row_groups}', flush=True)
_writer.close()
print(f'train đã lọc: bỏ {_ndrop:,} dòng')

_q = pd.concat(_qparts, ignore_index=True)
_q['molecule_id'] = _q['_hkey'].map(lambda k: _qmap[k][0])
_q['spectrum_id'] = ['h%06d' % _i for _i in range(len(_q))]
TEST_COLS = ['molecule_id', 'spectrum_id', 'ms2_mzs', 'ms2_normalized_intensities',
             'base_peak_intensity', 'adduct', 'ionization_mode', 'instrument_type',
             'precursor_mz', 'collision_energy_orig', 'collision_energy_ev',
             'collision_energy_orig_units']
_te = _q[TEST_COLS].reset_index(drop=True)
pq.write_table(pa.Table.from_pandas(_te, preserve_index=False),
               _os.path.join(SM, 'test.parquet'))
print(f'test tổng hợp: {len(_te)} phổ / {_te.molecule_id.nunique()} phân tử')

_ids = sorted(_te.molecule_id.unique().tolist())
pd.DataFrame({'molecule_id': _ids, 'smiles': 'CCO'}).to_csv(
    _os.path.join(SM, 'sample_submission.csv'), index=False)
_json.dump({m: g for m, g in zip(_qk.molecule_id, _qk.group)},
           open('/kaggle/working/holdout_groups.json', 'w'))

COMP = SM
IS_RERUN = True

# Ô 08 (preflight) đã chạy TRƯỚC ô này nên nó ghi lại molecule_id của tệp
# placeholder. Ô 30 hậu kiểm so `set(te.molecule_id)` với `E004_PREFLIGHT
# ['input_ids']`, nên phải tính lại preflight theo COMP mới, nếu không notebook
# chết ở hậu kiểm sau vài giờ chạy. Hàm gốc đã bị `del` ở ô 08.
import platform as _platform, subprocess as _sp, rdkit as _rdkit
assert _platform.python_version_tuple()[:2] == ('3', '12')
assert _rdkit.__version__ == '2026.03.3'
_gpu = _sp.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                        text=True).strip()
print('GPU:', _gpu)
E004_PREFLIGHT = dict(runtime_input_path=COMP, input_ids=_ids,
                      python=_platform.python_version(),
                      rdkit=_rdkit.__version__, gpu=_gpu)
print('HOLDOUT', IS_RERUN, '| COMP', COMP, '| ICE_BUDGET', ICE_BUDGET,
      '| phân tử', len(_ids))
'''


# CLI Kaggle trả 409 Conflict nếu metadata có `machine_shape`, nên không đặt được
# GPU T4 qua đường này. Ô 08 của notebook gốc lại assert đúng chữ "T4". Nới assert
# đó thành chỉ GHI LẠI tên GPU: nó là rào kiểm nguồn gốc, không phải logic, còn
# pipeline chỉ cần một GPU CUDA đủ VRAM (T4 và P100 đều 16 GB).
# Phòng thủ, KHÔNG bắt buộc: thăm dò cho thấy GPU mặc định vẫn là T4 nên assert
# gốc sẽ đạt. Nới nó chỉ để một lần Kaggle cấp GPU khác không giết cả lượt chạy
# dài — và nó là rào kiểm nguồn gốc, không phải logic.
PATCH_T4_OLD = "    assert 'T4' in gpu, gpu"
PATCH_T4_NEW = ("    print('GPU:', gpu, '(ô gốc assert T4; đã nới thành ghi lại)')")


# Cổng cho nhánh GLACIER ở ô 33. Đo MIỄN PHÍ trên artifact của lượt chạy trước cho
# thấy GLACIER (mô hình phổ dự đoán) giúp Class 2 và HẠI Class 1, tổng bằng 0:
#   W=0,25: tổng +0,0012 | Class 1 −0,0019 | Class 2 +0,0041
#   W=0,50: tổng −0,0071 | Class 1 −0,0279 | Class 2 +0,0128
# Notebook áp GLACIER cho MỌI phân tử có phủ GLACIER, không cổng. Vá này chỉ áp nó khi
# bằng chứng thư viện yếu — đúng mẫu `lib_max < LIB_TAU` mà notebook đã dùng cho kênh
# PubChem. `BASE[mid] = (smis, keys, lib_max, scs, forms)` nên [2] là lib_max.
# Giá trị mặc định 0,0 giữ nguyên hành vi cũ nếu thiếu khóa.
PATCH_GL_OLD = "        if ice and gl:"
PATCH_GL_NEW = (
    "        if ice and gl and scope.get('BASE', {}).get(mid, (0, 0, 0.0))[2] "
    "< scope.get('LIB_TAU', 0.9):")


def main() -> None:
    import argparse
    global SRC_NB, OUT_NB, OUT_META, SLUG
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC_NB), help="notebook nguồn (biến thể cần đo)")
    ap.add_argument("--name", default="casmi26-holdout-h1", help="tên kernel đầu ra")
    args = ap.parse_args()
    SRC_NB = Path(args.src)
    SLUG = args.name
    # Mỗi biến thể một thư mục riêng: kaggle kernels push cần thư mục chứa
    # notebook + kernel-metadata.json khớp tên.
    OUT_NB = Path("kaggle/holdout") / args.name / "notebook.ipynb"
    OUT_META = Path("kaggle/holdout") / args.name / "kernel-metadata.json"
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)

    nb = json.loads(SRC_NB.read_text())
    cells = nb["cells"]
    if GATE_GL:
        src33 = "".join(cells[33]["source"])
        assert src33.count(PATCH_GL_OLD) == 1, "ô 33 đổi cấu trúc, kiểm lại bản vá GLACIER"
        cells[33]["source"] = src33.replace(PATCH_GL_OLD, PATCH_GL_NEW, 1).splitlines(keepends=True)
        print("đã cổng nhánh GLACIER theo bằng chứng thư viện")
    # Tìm ô chứa assert T4 theo NỘI DUNG (biến thể có ô markdown ở đầu nên lệch chỉ số)
    i08 = None
    for i, c in enumerate(cells):
        if c["cell_type"] == "code" and PATCH_T4_OLD in "".join(c["source"]):
            assert i08 is None, f"có hai ô chứa assert T4 ({i08} và {i})"
            i08 = i
    assert i08 is not None, "không tìm thấy ô chứa assert T4"
    src08 = "".join(cells[i08]["source"])
    assert src08.count(PATCH_T4_OLD) == 1, "ô chứa assert T4 đổi cấu trúc, kiểm lại bản vá"
    cells[i08]["source"] = src08.replace(PATCH_T4_OLD, PATCH_T4_NEW, 1).splitlines(keepends=True)
    # Tìm ô công tắc SMOKE theo NỘI DUNG, không theo chỉ số: các notebook biến thể có
    # thêm ô markdown ở đầu nên mọi chỉ số đều lệch.
    idx = None
    for i, c in enumerate(cells):
        if c["cell_type"] == "code" and "SMOKE switch" in "".join(c["source"]):
            assert idx is None, f"có hai ô SMOKE ({idx} và {i})"
            idx = i
    assert idx is not None, "không tìm thấy ô công tắc SMOKE"
    global CELL_INDEX
    CELL_INDEX = idx
    old = cells[CELL_INDEX]
    assert old["cell_type"] == "code", old["cell_type"]

    cells[CELL_INDEX] = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": HOLDOUT_CELL.splitlines(keepends=True),
    }
    print(f"-> {OUT_NB} ({len(cells)} ô, đã thay ô {CELL_INDEX}, thêm ô dọn dẹp)")

    meta = json.loads(Path("kaggle/kernel-metadata.json").read_text())
    # Kaggle TỰ đổi "_" thày "-" trong slug khi tạo kernel — ghi luôn bản đã
    # chuẩn hóa để mọi script gọi API dùng đúng slug thật.
    meta["id"] = f"cngnguynhuuz/{SLUG.replace('_', '-')}"
    meta["id_no"] = None
    meta.pop("id_no", None)
    meta["title"] = SLUG
    meta["code_file"] = "notebook.ipynb"
    meta["enable_gpu"] = True
    # Kế thừa dataset của biến thể nguồn: nếu không, bản holdout sẽ thiếu dataset
    # mà biến thể nguồn gắn (ví dụ PubChemLite CC0) và đo KHÁC công thức đang nộp.
    src_meta = SRC_NB.parent / "kernel-metadata.json"
    if src_meta.exists():
        _sd = json.loads(src_meta.read_text()).get("dataset_sources", [])
        merged = list(meta["dataset_sources"])
        for d in _sd:
            if d not in merged:
                merged.append(d)
        meta["dataset_sources"] = merged
    if "cngnguynhuuz/casmi26-holdout-h1" not in meta["dataset_sources"]:
        meta["dataset_sources"] = meta["dataset_sources"] + ["cngnguynhuuz/casmi26-holdout-h1"]
    # PHẢI bỏ `machine_shape`: giữ nó thì SaveKernel trả 409 Conflict mà không
    # nói lý do (đã thử từng khả năng: bỏ docker_image vẫn 409; bỏ machine_shape
    # thì đẩy được). `docker_image` thì GIỮ — đó là ảnh Python 3.12 ghim sẵn của
    # bản gốc, và môi trường mặc định hiện là Python 3.13, khác hẳn.
    # GPU mặc định vẫn là Tesla T4 như thăm dò đã xác nhận.
    meta.pop("machine_shape", None)
    OUT_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    # Ô dọn dẹp cuối cùng: xoá thư mục holdout tạm để output của kernel version
    # không phình lên. submission.csv nằm ở /kaggle/working, không nằm trong đó.
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            '"""Dọn thư mục holdout tạm (xem ô 10). Chạy cuối cùng, không ảnh hưởng kết quả."""\n',
            "import shutil as _sh, os as _o\n",
            "# Thư mục NẶNG: mỗi lượt chạy để lại một bản cài RDKit ~1 GB trong\n",
            "# `ice_site`, cộng các thư mục làm việc của engine. `kaggle kernels output`\n",
            "# không lọc được tệp, nên nếu không xoá ở đây thì mỗi lần tải kết quả mất\n",
            "# thêm ~40 phút và đầy tmpfs (ở máy này /tmp là RAM).\n",
            "_heavy = ('ice_site', 'ice_work', 'gl_work', 'eng', 'work',\n",
            "          'numba_cache', '__pycache__', 'holdout_comp')\n",
            "for _d in ['/kaggle/working/' + h for h in _heavy] + [\n",
            "        '/kaggle/temp/holdout_comp']:\n",
            "    if _o.path.isdir(_d):\n",
            "        _sz = sum(_o.path.getsize(_o.path.join(r, f))\n",
            "                  for r, _, fs in _o.walk(_d) for f in fs)\n",
            "        _sh.rmtree(_d, ignore_errors=True)\n",
            "        print(f'đã dọn {_d} ({_sz/1e6:.0f} MB)')\n",
            "print('còn lại:', [p for p in _o.listdir('/kaggle/working') if not p.startswith('.')])\n",
        ],
    })
    OUT_NB.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    print(f"-> {OUT_META}")
    print("dataset_sources:", len(meta["dataset_sources"]))


if __name__ == "__main__":
    main()
