"""Kênh bổ sung: ứng viên từ bể CẤU TRÚC 18M, chấm bằng fragment, chỉ chèn vào ĐUÔI.

Vì sao: bể 710k của pipeline phủ 88/248 ca Class-2; bể 18M
(`rishavae/casmi-2026-candidate-database`) phủ 152/248 và chứa đáp án của **17 ca đang trượt
khỏi top-25**. Chấm fragment thô cho ứng viên 18M đã đưa đáp án vào top-25 ở **7/17** ca
(3 ca hạng 1). Toàn bộ 17 ca đó hiện không có đáp án trong 25, nên thêm vào không thể làm mất.

An toàn: chỉ THAY ứng viên hạng cuối khi ứng viên 18M có điểm fragment CAO HƠN. Không đụng
hạng 1 (vùng đã bị chứng minh bất khả xâm phạm).

Bẫy đã mắc và tránh ở đây: lọc theo neutral_mass ±2 ppm thì mất đáp án, vì chính neutral_mass
mang sai số đo (p99 3,1 ppm). Dùng ±10 ppm.
"""

# Kenh 18M: NOI ung vien vao o trong, khong dung vi tri dang co.
#
# Sinh tu build_pool18m_variant.py. Khac biet duy nhat la luat chen: ban cu THAY
# ung vien hang cuoi khi diem fragment cao hon (da do NULL tren LB, ref 58294980);
# ban nay chi NOI vao o trong. Tren visible, 203/400 phan tu co duoi 25 ung vien
# (trung binh 18,85), tuc ~2.460 o trong. Theo dinh nghia MRR@25, lap cho trong
# khong the lam giam diem cua phan tu nao.
from __future__ import annotations

import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.environ.get("P18_SRC") or os.path.join(ROOT, "kaggle", "submit-lam35ctl")
OUT = os.environ.get("P18_OUT") or os.path.join(
    ROOT, "kaggle", "submit-p18append-492"
)
KID = os.environ.get("P18_ID", "nguynhucng/casmi26-submit-p18append-492")
PPM = float(os.environ.get("P18_PPM", "10"))
NCAND = int(os.environ.get("P18_NCAND", "600"))
SLOTS = int(os.environ.get("P18_SLOTS", "25"))
BUDGET = int(os.environ.get("P18_BUDGET", "1500"))
ANCHOR = "# [p18c]"

FR = open(
    os.path.join(ROOT, "artifacts", "glrr_out", "frag_rescore.py"), encoding="utf-8"
).read()

CELL = (
    r"""# [p18c] kenh bo sung: ung vien be 18M, NOI VAO O TRONG (khong dung vi tri dang co)
import glob as _p18g
import json as _jm
import os as _o
import sys as _s
import time as _t

import numpy as _np
import pandas as _pd

_FR = r"""
    + "'''"
    + FR.replace("'''", "\\'\\'\\'")
    + "'''"
    + r"""
_o.makedirs('/kaggle/working/p18c', exist_ok=True)
open('/kaggle/working/p18c/frag_rescore.py', 'w').write(_FR)
_s.path.insert(0, '/kaggle/working/p18c')
import frag_rescore as FR

_AD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+K]+': 38.963158,
       '[M+NH4]+': 18.033823, '[M+Cl]-': 34.969402, '[M+HCOO]-': 44.998201,
       '[M+CH3COO]-': 59.013851, '[M]+': 0.0, '[M]-': 0.0}


def _p18():
    _t0 = _t.monotonic()
    _aud = dict(status='started', rows=0, with_mass=0, shards=0, cand_pool=0,
                scored_existing=0, scored_new=0, appended=0, budget_hit=0, seconds=0.0)
    _sub = _pd.read_csv('submission.csv', dtype=str, keep_default_na=False)
    _aud['rows'] = len(_sub)
    _toks = {str(r.molecule_id): [x for x in str(r.smiles).split(';') if x][:25]
             for r in _sub.itertuples(index=False)}

    _te_p = None
    for _c in ('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet',
               '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet'):
        if _o.path.exists(_c):
            _te_p = _c; break
    assert _te_p, 'khong thay test.parquet'
    _te = _pd.read_parquet(_te_p)
    _nm = {}
    for _mid, _grp in _te.groupby('molecule_id', sort=False):
        _v = []
        for _r in _grp.itertuples(index=False):
            _d = _AD.get(str(_r.adduct))
            if _d is None:
                continue
            try:
                _v.append(float(_r.precursor_mz) - _d)
            except (TypeError, ValueError):
                continue
        if _v:
            _nm[str(_mid)] = float(_np.median(_v))
    _aud['with_mass'] = len(_nm)
    print(f'[p18c] {len(_nm)} phan tu co neutral mass', flush=True)

    # --- doc be 18M, giu ung vien quanh khoi luong cua tung phan tu ---
    # Dataset dat ten pubchem/pubchem_pure_shard_NN.parquet, nen mau 'pubchem/pure*.parquet'
    # khong bao gio khop; roi xuong nhanh du phong **/*.parquet thi doc nham dataset khac
    # (chi can co cot smiles va exact_mass la lot). Do la ly do kenh nay do NULL tren LB.
    _sh = sorted(_p18g.glob('/kaggle/input/**/pubchem/*pure*.parquet', recursive=True))
    if not _sh:
        _sh = sorted(_p18g.glob('/kaggle/input/**/*pure*shard*.parquet', recursive=True))
    if not _sh:
        _sh = sorted(_p18g.glob('/kaggle/input/**/*.parquet', recursive=True))
    _aud['shards'] = len(_sh)
    _cand = {}
    _lo = {m: v * (1 - __PPM__ * 1e-6) for m, v in _nm.items()}
    _hi = {m: v * (1 + __PPM__ * 1e-6) for m, v in _nm.items()}
    for _p in _sh:
        if _t.monotonic() - _t0 > __BUDGET__:
            _aud['budget_hit'] = 1
            print('[p18c] HET NGAN SACH thoi gian khi doc be', flush=True)
            break
        try:
            _d = _pd.read_parquet(_p, columns=['smiles', 'exact_mass'])
        except Exception as _e:
            print('[p18c] bo qua', _p.split('/')[-1], repr(_e), flush=True); continue
        for _m in _nm:
            _s2 = _d[(_d.exact_mass >= _lo[_m]) & (_d.exact_mass <= _hi[_m])]
            if len(_s2):
                _cand.setdefault(_m, []).append(_s2.smiles.astype(str).tolist())
        print(f'[p18c] {_p.split("/")[-1]} | phan tu co ung vien {len(_cand)}/{len(_nm)}', flush=True)
    _cand = {m: list(dict.fromkeys(x for v in vs for x in v)) for m, vs in _cand.items()}
    _aud['cand_pool'] = sum(len(v) for v in _cand.values())

    _k14 = {}
    def _k(s):
        if s in _k14:
            return _k14[s]
        from rdkit import Chem as _C, RDLogger as _RL
        _RL.DisableLog('rdApp.*')
        _mm = _C.MolFromSmiles(s); _v = None
        if _mm is not None:
            try:
                _C.RemoveStereochemistry(_mm); _ik = _C.MolToInchiKey(_mm)
                _v = _ik[:14] if _ik else None
            except Exception:
                _v = None
        _k14[s] = _v
        return _v

    _rows = {}
    for _r in _te.itertuples(index=False):
        _rows.setdefault(str(_r.molecule_id), []).append(_r)

    _nev = _nnw = _rep = 0
    for _i, _r in enumerate(_sub.itertuples(index=False)):
        if _t.monotonic() - _t0 > __BUDGET__:
            _aud['budget_hit'] = 1
            print('[p18c] HET NGAN SACH thoi gian khi cham', flush=True)
            break
        _m = str(_r.molecule_id)
        _old = _toks.get(_m) or []
        _pool = _cand.get(_m) or []
        if not _old or not _pool or _m not in _rows:
            continue
        # Danh sach da du 25 thi khong con o trong: bo qua TRUOC khi cham diem.
        _free = max(0, 25 - len(_old))
        if _free <= 0:
            continue
        _specs = []
        for _x in _rows[_m]:
            _d = _AD.get(str(_x.adduct))
            if _d is None:
                continue
            _specs.append(dict(mz=_np.asarray(_x.ms2_mzs, float),
                               it=_np.asarray(_x.ms2_normalized_intensities, float),
                               mode=1 if str(_x.ionization_mode).lower().startswith('pos') else -1,
                               adduct=str(_x.adduct), prec=float(_x.precursor_mz), ce=0.0))
        if not _specs:
            continue
        _new = FR.score_molecule(_specs, _pool[:__NCAND__], cache={}); _nnw += 1
        _best = [(v, s) for s, v in zip(_pool[:__NCAND__], _new)
                 if v is not None and _np.isfinite(v)]
        _best.sort(key=lambda q: -q[0])
        _have = {_k(x) for x in _old}
        _add, _budget = [], __SLOTS__
        for _v, _pick in _best:
            if _budget <= 0:
                break
            _kk = _k(_pick)
            if _kk is None or _kk in _have:
                continue
            _have.add(_kk); _add.append((_v, _pick)); _budget -= 1
        if not _add:
            continue
        # AN TOAN: CHI NOI VAO O TRONG, khong vi tri nao dang co bi dung toi. Theo dung
        # dinh nghia MRR@25, chen sau phan tu cuoi khong the lam giam diem cua bat ky phan
        # tu nao; no chi co the doi 0 thanh 1/hang.
        _res = list(_old) + [_pick for _v, _pick in _add[:_free]]
        if _res != _old[:25]:
            _sub.at[_i, 'smiles'] = ';'.join(_res[:25]); _rep += 1
    _aud.update(scored_existing=_nev, scored_new=_nnw, appended=_rep,
                seconds=round(_t.monotonic() - _t0, 1))
    _sub.to_csv('submission.csv', index=False)
    _jm.dump(_aud, open('p18c_overlay.json', 'w'), indent=1)
    print('[p18c] overlay', _aud, flush=True)
    assert _aud['with_mass'] > 0, 'khong phan tu nao co neutral mass'


try:
    _p18()
except Exception as _e:
    import traceback as _tb
    _tb.print_exc()
    print('[p18c] FAILED', repr(_e), flush=True)
"""
)

CELL = (
    CELL.replace("__PPM__", str(PPM))
    .replace("__NCAND__", str(NCAND))
    .replace("__SLOTS__", str(SLOTS))
    .replace("__BUDGET__", str(BUDGET))
)


def main() -> None:
    src = os.path.realpath(SRC)
    out = os.path.realpath(OUT)
    if out == src or out.startswith(src + os.sep) or src.startswith(out + os.sep):
        raise SystemExit(f"output {out} must not overlap source {src}")
    if os.path.isdir(out):
        # Never recursively delete a directory that is not a previous variant build.
        if not os.path.isfile(os.path.join(out, "kernel-metadata.json")):
            raise SystemExit(
                f"refusing to delete {out}: no kernel-metadata.json sentinel"
            )
        shutil.rmtree(out)
    shutil.copytree(src, out)
    p = os.path.join(OUT, "notebook.ipynb")
    if not os.path.exists(p):
        candidates = sorted(x for x in os.listdir(OUT) if x.endswith(".ipynb"))
        assert len(candidates) == 1, (
            f"expected one notebook in {OUT}, found {candidates}"
        )
        os.replace(os.path.join(OUT, candidates[0]), p)
    nb = json.load(open(p, encoding="utf-8"))
    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert joined.count(ANCHOR) == 0
    compile(CELL, "<p18c>", "exec")
    nb["cells"].append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": CELL.splitlines(keepends=True),
        }
    )
    for c in nb["cells"]:
        if isinstance(c["source"], str):
            c["source"] = c["source"].splitlines(keepends=True)
    json.dump(nb, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    mp = os.path.join(OUT, "kernel-metadata.json")
    meta = json.load(open(mp, encoding="utf-8"))
    meta["id"] = KID
    # Title must slugify to the id's last segment, otherwise Kaggle pushes to the
    # title's slug and the id we ask for does not exist.
    meta["title"] = KID.split("/")[-1].replace("-", " ")
    meta["code_file"] = "notebook.ipynb"
    ds = list(meta.get("dataset_sources") or [])
    # Kaggle tu choi bai nop code competition dung dataset KHONG ghim phien ban
    # ("Submission not allowed: Your Notebook uses non-versioned datasets"). Dataset cua nguoi
    # khac co 4 phien ban nen bi chan; ghim bang CLI khong duoc (server nuot hau to). Nen dung
    # ban sao cua ta, mot phien ban, cung bo cuc pubchem/pubchem_pure_shard_XX.parquet.
    ours = os.environ.get("P18_DS", "nguynhucng/casmi26-c3-pool18m-flat")
    ds = [d for d in ds if not d.startswith("rishavae/casmi-2026-candidate-database")]
    if ours not in ds:
        ds.append(ours)
    meta["dataset_sources"] = ds
    json.dump(meta, open(mp, "w", encoding="utf-8"), indent=2)
    print(
        f"-> {OUT} | {len(nb['cells'])} cells | {os.path.getsize(p) / 1e6:.2f} MB | {KID} | "
        f"ppm {PPM} ncand {NCAND} slots {SLOTS}"
    )


if __name__ == "__main__":
    main()
