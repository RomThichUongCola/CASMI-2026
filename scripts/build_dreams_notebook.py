"""Kernel: DreaMS embedding retrieval có hơn cosine thô trên kênh thư viện không?

Câu hỏi hẹp và công bằng: CÙNG tập truy vấn (PART của holdout = Class 1), CÙNG tập ứng viên
(các dòng Enveda-180 gần khối lượng), chỉ đổi cách đo tương đồng:
  - cosine thô trên đỉnh phổ (căn bậc hai cường độ, 10 ppm) — bản pipeline đang dùng
  - cosine trên embedding DreaMS 1024 chiều (mô hình học; host cho phép dùng — thảo luận 748270)

Vì sao chỉ Class 1: embedding Enveda-180 chỉ có cho phổ ĐÃ có trong train, nên kênh này chỉ
cứu được phân tử có phổ tham chiếu. Class 2/3 không có gì để truy hồi.

Dùng:
    uv run python -I scripts/build_dreams_notebook.py
    kaggle kernels push -p kaggle/dreams-ret
"""

from __future__ import annotations

import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "kaggle", "dreams-ret")
KID = os.environ.get("DR_ID", "cngnguynhuuz/casmi26-dreams-ret")
PPM = float(os.environ.get("DR_PPM", "10"))
WIN = float(os.environ.get("DR_WIN", "30"))
BUDGET = int(os.environ.get("DR_BUDGET_S", "2600"))

ho = os.path.join(ROOT, "holdout")
qk = pd.read_csv(os.path.join(ho, "query_keys.csv"))
truth = pd.read_csv(os.path.join(ho, "truth.csv"))
drop_mol = sorted(
    pd.read_csv(os.path.join(ho, "drop_molecules.csv")).inchikey14.astype(str)
)
drop_sp = sorted(pd.read_csv(os.path.join(ho, "drop_spectra_part.csv")).key.astype(str))
part = truth[truth.group == "PART"]
payload = dict(
    q=[dict(k=str(r.key), m=str(r.molecule_id)) for r in qk.itertuples()],
    t=dict(zip(part.molecule_id.astype(str), part.inchikey14.astype(str).str[:14])),
    drop_mol=drop_mol,
    drop_sp=drop_sp,
)
print(f"{len(payload['q'])} phổ truy vấn | {len(payload['t'])} phân tử PART")

SETUP = r"""
import os, sys, glob, json, time
import numpy as np, pandas as pd

def find(name):
    hits = glob.glob(os.path.join('/kaggle/input', '**', name), recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return sorted(hits, key=len)[0]

IDX = find('Enveda180_DreaMS_index.parquet')
EMB = find('Enveda180_DreaMS_embeddings.npy')
COMP = None
for p in (os.path.join('/kaggle/input', 'competitions', 'enveda-CASMI26-molecule-id-mass-spectra'),
          os.path.join('/kaggle/input', 'enveda-CASMI26-molecule-id-mass-spectra')):
    if os.path.exists(os.path.join(p, 'train.parquet')):
        COMP = p
        break
assert COMP, 'không thấy dữ liệu cuộc thi'
print('idx', IDX, '| emb', EMB, '| comp', COMP, flush=True)
"""

RUN = r"""
P = json.loads(__PAYLOAD__)
import pyarrow.parquet as pq

idx = pd.read_parquet(IDX)
emb = np.load(EMB, mmap_mode='r')
n_index = min(len(idx), emb.shape[0])
print('index', idx.shape, '| embeddings', emb.shape, emb.dtype, flush=True)

AD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218,
      '[M+NH4]+': 18.033823, '[M+K]+': 38.963158, '[M]+': 0.0, '[M]-': 0.0}

def split_key(k):
    ik, pm, ad, bpi, npk = k.split('|')
    return ik, float(pm), ad

# Bản đồ train_idx -> vị trí trong emb. PHẢI dùng train_idx: khoá (key14, precursor_mz,
# adduct) KHÔNG duy nhất — mọi phổ của cùng phân tử ở cùng adduct đều trùng precursor_mz,
# nên khoá đó gộp nhầm nhiều phổ về một embedding. Bản 2 mắc đúng lỗi này và cho 0,907 giả tạo.
pos = {}
for i, ti in enumerate(idx.train_idx.to_numpy()):
    if i >= n_index:
        break
    pos.setdefault(int(ti), i)
idx_k14 = idx.inchikey14.astype(str).str[:14].to_numpy()
print('bản đồ embedding theo train_idx:', len(pos), flush=True)

want = {x['k'] for x in P['q']}
q_ex = {}
for k in want:
    ik, pm, ad = split_key(k)
    ex = q_ex.setdefault((round(pm, 4), ad), [])
    ex.append(ik)
drop_sp, drop_mol = set(P['drop_sp']), set(P['drop_mol'])

COLS = ['inchikey14', 'precursor_mz', 'adduct', 'base_peak_intensity', 'num_peaks',
        'ms2_mzs', 'ms2_normalized_intensities']
qkeys = sorted(want)
qmass = np.sort(np.asarray([split_key(k)[1] - AD.get(split_key(k)[2], np.nan)
                            for k in qkeys], float))
qmass = qmass[np.isfinite(qmass)]

def near(nm):
    i = int(np.searchsorted(qmass, nm))
    for j in (i - 1, i):
        if 0 <= j < len(qmass):
            c = qmass[j]
            if c * (1 - __WIN__ * 1e-6) <= nm <= c * (1 + __WIN__ * 1e-6):
                return True
    return False

def sqrt_norm(it):
    w = np.sqrt(np.clip(it, 0.0, None))
    s = w.sum()
    return w / s if s > 0 else w

def cos(qmz, qw, rmz, rw, ppm):
    if not len(qmz) or not len(rmz):
        return 0.0
    tol = qmz * ppm * 1e-6
    lo = np.searchsorted(rmz, qmz - tol, 'left')
    hi = np.searchsorted(rmz, qmz + tol, 'right')
    s = 0.0
    for i in np.flatnonzero(hi > lo):
        a, b = int(lo[i]), int(hi[i])
        j = a + int(np.argmin(np.abs(rmz[a:b] - qmz[i])))
        s += qw[i] * rw[j]
    return float(s)

pf = pq.ParquetFile(os.path.join(COMP, 'train.parquet'))
queries, refs = {}, {}
n_scan = 0
gi0 = 0
for rg in range(pf.metadata.num_row_groups):
    t = pf.read_row_group(rg, columns=COLS + ['instrument_type']).to_pandas()
    # gi = chỉ số dòng THẬT trong train.parquet (cộng dồn trước khi lọc) — khoá nối với train_idx.
    t = t.assign(gi=np.arange(len(t), dtype=np.int64) + gi0)
    gi0 += len(t)
    t = t[t.instrument_type.astype(str).str.contains('tims', case=False, na=False)]
    nm = t.precursor_mz.to_numpy(float) - np.asarray([AD.get(a, np.nan) for a in t.adduct.astype(str)])
    t = t.assign(nmv=nm)
    t = t[np.isfinite(t.nmv) & t.nmv.between(150.0, 1250.0)]
    n_scan += len(t)
    for r in t.itertuples(index=False):
        k = f"{r.inchikey14}|{r.precursor_mz!r}|{r.adduct}|{r.base_peak_intensity!r}|{int(r.num_peaks)}"
        ik = str(r.inchikey14)[:14]
        is_q = k in want
        if not is_q:
            if ik in drop_mol or k in drop_sp or not near(float(r.nmv)):
                continue
        mz = np.asarray(r.ms2_mzs, float)
        it = np.asarray(r.ms2_normalized_intensities, float)
        if len(mz) < 3:
            continue
        o = np.argsort(mz)
        rec = (mz[o], sqrt_norm(it[o]), float(r.nmv), ik, int(r.gi))
        if is_q:
            queries[k] = rec
        else:
            refs.setdefault(ik, []).append(rec)
    print(f'  rg {rg}: {n_scan:,} phổ trong miền | truy vấn {len(queries)} | '
          f'phân tử tham chiếu {len(refs):,}', flush=True)

# TỰ KIỂM: gi phải là chỉ số dòng thật của train.parquet và khớp cột train_idx của index.
# Nếu sai, qv/emb tra nhầm phổ — đó chính là kiểu rò rỉ đã cho 0,907 ở bản 2.
chk = [(rec[4], rec[3]) for rec in queries.values()]
for _ik, _lst in list(refs.items())[:400]:
    chk.append((_lst[0][4], _lst[0][3]))
n_ok = n_bad = 0
for gi, ik in chk:
    j = pos.get(gi)
    if j is None:
        continue
    if idx_k14[j] == ik:
        n_ok += 1
    else:
        n_bad += 1
print(f'KIỂM CHỈ SỐ: khớp {n_ok} | lệch {n_bad} | đã tra {len(chk)}', flush=True)
assert n_bad == 0, 'gi không khớp train_idx — dừng, kết quả sẽ là rò rỉ'
if n_ok:
    print(f'  tỉ lệ tra được embedding: {n_ok}/{len(chk)}', flush=True)

print(f'\n{len(queries)} phổ truy vấn, {len(refs):,} phân tử tham chiếu', flush=True)

by_mol = {}
for x in P['q']:
    by_mol.setdefault(x['m'], []).append(x['k'])

t0 = time.time()
rows = []
for i, (mid, keys) in enumerate(by_mol.items(), start=1):
    if time.time() - t0 > __BUDGET__:
        break
    want_k = P['t'].get(mid)
    ks = [k for k in keys if k in queries]
    if not want_k or not ks:
        continue
    tgt = float(np.median([queries[k][2] for k in ks]))
    cand = [ik for ik, lst in refs.items()
            if any(abs(rec[2] - tgt) <= tgt * __WIN__ * 1e-6 for rec in lst)]
    if len(cand) < 2:
        continue
    # trục DreaMS: trung bình embedding của các phổ truy vấn
    qv = []
    for k in ks:
        j = pos.get(queries[k][4])
        if j is not None:
            qv.append(np.asarray(emb[j], dtype=np.float32))
    best_cs, best_dr = {}, {}
    for ik in cand:
        best_cs[ik] = max(cos(queries[k][0], queries[k][1], rec[0], rec[1], __PPM__)
                          for k in ks for rec in refs[ik])
    if qv:
        qv = np.mean(np.stack(qv), axis=0)
        qv = qv / (np.linalg.norm(qv) + 1e-9)
        vs, ks_ = [], []
        for ik in cand:
            for rec in refs[ik]:
                j = pos.get(rec[4])
                if j is not None:
                    e = np.asarray(emb[j], dtype=np.float32)
                    vs.append(float(e @ qv / (np.linalg.norm(e) + 1e-9)))
                    ks_.append(ik)
        for ik, s in zip(ks_, vs):
            if s > best_dr.get(ik, -9):
                best_dr[ik] = s
    def rank_of(d):
        if want_k not in d:
            return None
        srt = sorted(d.items(), key=lambda t: -t[1])
        for j, (kk, _s) in enumerate(srt, start=1):
            if kk == want_k:
                return j
        return None
    rows.append(dict(m=mid, ncand=len(cand), n_dr=len(best_dr),
                     rank_cos=rank_of(best_cs), rank_dr=rank_of(best_dr) if best_dr else None))
    if i % 20 == 0:
        rc = np.array([r['rank_cos'] for r in rows if r['rank_cos']])
        rd = np.array([r['rank_dr'] for r in rows if r['rank_dr']])
        print(f'  {i} phân tử | cos top1={(rc==1).mean() if len(rc) else 0:.3f} '
              f'(n={len(rc)}) | dreams top1={(rd==1).mean() if len(rd) else 0:.3f} '
              f'(n={len(rd)}) | {time.time()-t0:.0f}s', flush=True)

df = pd.DataFrame(rows)
df.to_csv('/kaggle/working/dreams_rows.csv', index=False)
def summ(col):
    v = df[col].dropna().values
    if not len(v):
        return dict(n=0)
    return dict(n=int(len(v)), top1=float((v == 1).mean()), mrr=float((1.0 / v).mean()),
                median_rank=float(np.median(v)))
rep = dict(cos=summ('rank_cos'), dreams=summ('rank_dr'),
           n_rows=int(len(df)), median_ncand=float(np.median(df.ncand)) if len(df) else None,
           seconds=round(time.time() - t0, 1), window_ppm=__WIN__, ppm=__PPM__)
json.dump(rep, open('/kaggle/working/dreams_ret.json', 'w'), indent=1)
print('\n=== KẾT QUẢ: cosine thô vs DreaMS (cùng truy vấn, cùng ứng viên) ===')
print(json.dumps(rep, indent=1), flush=True)
"""

RUN = (
    RUN.replace("__PAYLOAD__", repr(json.dumps(payload)))
    .replace("__PPM__", str(PPM))
    .replace("__WIN__", str(WIN))
    .replace("__BUDGET__", str(BUDGET))
)


def code(src):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


def md(src):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": src.splitlines(keepends=True),
    }


nb = {
    "cells": [
        md(
            "# CASMI26 — DreaMS embedding retrieval vs cosine thô trên kênh thư viện\n\n"
            "Cùng truy vấn PART của holdout, cùng tập ứng viên gần khối lượng, đổi cách đo "
            "tương đồng. DreaMS được phép dùng theo bảng chính thức (thảo luận 748270).\n"
        ),
        code(SETUP),
        code(RUN),
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "notebook.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

meta = {
    "id": KID,
    "title": KID.split("/")[-1].replace("-", " "),
    "code_file": "notebook.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "keywords": [],
    "dataset_sources": ["hengck23/hengck23-dreams-enveda-casmi26"],
    "kernel_sources": [],
    "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
    "model_sources": [],
}
with open(os.path.join(OUT, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)
print("wrote", OUT, "| queries", len(payload["q"]), "| molecules", len(payload["t"]))
