"""Dựng notebook TẬP DƯỢT: chạy cả pipeline trên panel Enveda-180 không-nằm-trong-train.

Vì sao cần: bộ xếp lại học được của notebook 0,492 chỉ có bằng chứng trên một panel
tập dượt, không có điểm LB. Muốn huấn luyện một bộ xếp lại TỐT HƠN thì phải có bảng
đặc trưng ứng viên của chính pipeline trên các phân tử mà ta biết đáp án, VÀ các phân
tử đó phải có `library_max` thấp — nếu không cổng `library_max < 0.9` sẽ loại hết và
bộ xếp lại không bao giờ chạy.

Panel Enveda-180 không-nằm-trong-train thoả cả hai: 3.719 cấu trúc vắng mặt trong thư
viện train, phổ timsTOF giống tập test, và ta biết cấu trúc của từng phân tử.

Cách làm giống `scripts/build_holdout_notebook.py`: chèn ĐÚNG MỘT ô ngay sau ô cấu
hình phiên, ghi `test.parquet` tổng hợp + `sample_submission.csv` vào thư mục tạm,
symlink `train.parquet` của cuộc thi vào đó, rồi trỏ `COMP` sang. `TEST_SIGNATURE` sẽ
khác đi nên `IS_RERUN` tự bật và pipeline chạy đầy đủ.
"""

from __future__ import annotations

import json
from pathlib import Path

SRC_NB = Path("kaggle/fork-mathlete-492/notebook.ipynb")
OUT_DIR = Path("kaggle/rehearse-e180")
ANCHOR = "Session: paths, run mode, design tokens"

SEED = 20261115
N_MOL = 400
MAX_SPEC = 2

CELL = r'''# ── REHEARSAL: chay toan bo notebook tren panel Enveda-180 khong-nam-trong-train ──────
# Muc dich: sinh bang dac trung ung vien CO NHAN de huan luyen mot bo xep lai tot hon.
# Panel: cau truc vang mat trong thu vien train => library_max thap => cong 0.9 khong loai.
import glob as _g0, os as _os0, hashlib as _hl, json as _js0
import numpy as _np0, pandas as _pd0
import pyarrow as _pa0, pyarrow.parquet as _pq0
from pathlib import Path as _P0

_SPEC = dict(seed=__SEED__, n_mol=__N_MOL__, max_spec=__MAX_SPEC__)
_hits = sorted(_g0.glob('/kaggle/input/**/e180_not_in_train.parquet', recursive=True), key=len)
assert _hits, 'thieu dataset e180_not_in_train.parquet'
_e = _pd0.read_parquet(_hits[0])
_e['ik14'] = _e.ik14.astype(str)
print('panel goc:', len(_e), 'pho /', _e.ik14.nunique(), 'cau truc', flush=True)

# Adduct cua Enveda lech xa cuoc thi: 48% pho la [M-H2O+H]+, adduct ma bang `_ADD`
# cua pipeline (cell 18) KHONG co, nen khoi luong trung hoa khong tinh duoc va dac
# trung mass prior bi thieu dung o nhung phan tu ta can nhat. Giu lai dung 7 adduct
# trong `_ADD`: 784 cau truc, du cho panel 400, va moi phan tu deu co khoi luong.
_ADD7 = ['[M+H]+', '[M-H]-', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M+CH2O2-H]-', '[M+Cl]-']
_pf = _pq0.ParquetFile(_os0.path.join(str(COMP), 'train.parquet'))
_freq = {}
for _i in range(_pf.metadata.num_row_groups):
    for _a in _pf.read_row_group(_i, columns=['adduct']).column('adduct').to_pylist():
        _freq[str(_a)] = _freq.get(str(_a), 0) + 1
_e = _e[_e.adduct.astype(str).isin(_ADD7)].copy()
_e['_af'] = _e.adduct.astype(str).map(_freq).fillna(0)
_e['_npk'] = _e.mzs.map(len)
print('sau loc 7 adduct: %d pho / %d cau truc' % (len(_e), _e.ik14.nunique()), flush=True)

_rng = _np0.random.default_rng(_SPEC['seed'])
_iks = _np0.array(sorted(_e.ik14.unique()))
assert len(_iks) >= _SPEC['n_mol'], 'panel qua nho sau khi loc adduct'
_pick = set(_rng.choice(_iks, size=_SPEC['n_mol'], replace=False).tolist())
_sel = (_e[_e.ik14.isin(_pick)]
        .sort_values(['ik14', '_af', '_npk'], ascending=[True, False, False])
        .groupby('ik14', sort=False).head(_SPEC['max_spec']))
print('panel dung:', len(_sel), 'pho /', _sel.ik14.nunique(), 'phan tu', flush=True)

SM = '/kaggle/temp/rehearse_comp'
_os0.makedirs(SM, exist_ok=True)
_tr = _os0.path.join(str(COMP), 'train.parquet')
_ln = _os0.path.join(SM, 'train.parquet')
if not _os0.path.exists(_ln):
    _os0.symlink(_tr, _ln)          # khong chep 3 GB
print('train.parquet ->', _ln, '->', _tr, flush=True)

_mz = _sel.mzs.map(lambda v: _np0.asarray(v, dtype='float64'))
_it = _sel.intensities.map(lambda v: _np0.asarray(v, dtype='float64'))
_te = _pd0.DataFrame({
    'molecule_id': ('e180_' + _sel.ik14).values,
    'spectrum_id': ['e180%06d' % i for i in range(len(_sel))],
    'ms2_mzs': _mz.values,
    'ms2_normalized_intensities': _it.values,
    'base_peak_intensity': _it.map(lambda v: float(v.max()) if len(v) else 0.0).values,
    'adduct': _sel.adduct.astype(str).values,
    'ionization_mode': _sel['mode'].astype(str).values,
    'instrument_type': 'timsTOF',
    'precursor_mz': _sel.precursor_mz.astype('float64').values,
    'collision_energy_orig': _np0.nan,
    'collision_energy_ev': _np0.nan,
    'collision_energy_orig_units': 'unknown',
})
TEST_COLS = ['molecule_id', 'spectrum_id', 'ms2_mzs', 'ms2_normalized_intensities',
             'base_peak_intensity', 'adduct', 'ionization_mode', 'instrument_type',
             'precursor_mz', 'collision_energy_orig', 'collision_energy_ev',
             'collision_energy_orig_units']
_te = _te[TEST_COLS]
_pq0.write_table(_pa0.Table.from_pandas(_te, preserve_index=False),
                 _os0.path.join(SM, 'test.parquet'))
print('test.parquet:', len(_te), 'pho /', _te.molecule_id.nunique(), 'phan tu', flush=True)

_lab = (_sel[['ik14', 'smiles']].drop_duplicates('ik14')
        .assign(molecule_id=lambda d: 'e180_' + d.ik14)[['molecule_id', 'ik14', 'smiles']])
_lab.to_csv(_os0.path.join(SM, 'truth.csv'), index=False)

_mids = sorted(_te.molecule_id.unique().tolist())
_pd0.DataFrame({'molecule_id': _mids, 'smiles': 'CCO'}).to_csv(
    _os0.path.join(SM, 'sample_submission.csv'), index=False)

COMP = _P0(SM)
_ids = _pd0.read_parquet(COMP / 'test.parquet', columns=['spectrum_id']).spectrum_id.astype(str)
TEST_SIGNATURE = _hl.md5(','.join(sorted(_ids)).encode()).hexdigest()
del _ids
IS_RERUN = True                 # luon chay day du: day la lan do, khong phai luot nop
RUN_PIPELINE = True
SHOW = False                    # bo hinh cho nhanh
SAMPLE_IDS = _pd0.read_csv(COMP / 'sample_submission.csv', dtype=str).molecule_id.tolist()
_js0.dump(_SPEC, open('/kaggle/working/rehearsal_spec.json', 'w'))
print('REHEARSAL | COMP', COMP, '| phan tu', len(SAMPLE_IDS), '| sig', TEST_SIGNATURE[:8], flush=True)
'''


def main() -> None:
    nb = json.loads(SRC_NB.read_text())
    cells = nb["cells"]
    hits = [i for i, c in enumerate(cells)
            if ANCHOR in "".join(c.get("source", []))]
    assert len(hits) == 1, f"anchors khop {len(hits)} lan, can dung 1: {hits}"
    at = hits[0]
    src = (CELL.replace("__SEED__", str(SEED))
               .replace("__N_MOL__", str(N_MOL))
               .replace("__MAX_SPEC__", str(MAX_SPEC)))
    cells.insert(at + 1, {"cell_type": "code", "execution_count": None,
                          "metadata": {}, "outputs": [], "source": src.splitlines(True)})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "notebook.ipynb").write_text(json.dumps(nb, indent=1))

    meta = json.loads((SRC_NB.parent / "kernel-metadata.json").read_text())
    meta.pop("id_no", None)
    meta["id"] = "nguynhucng/casmi26-rehearse-e180"
    meta["title"] = "casmi26 rehearse e180"
    meta["code_file"] = "notebook.ipynb"
    meta["is_private"] = True
    if "aryanawasthiteykik/casmi26-e180-not-in-train" not in meta["dataset_sources"]:
        meta["dataset_sources"].append("aryanawasthiteykik/casmi26-e180-not-in-train")
    (OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"chen o vao vi tri {at + 1}/{len(cells)} | ghi {OUT_DIR}")


if __name__ == "__main__":
    main()
