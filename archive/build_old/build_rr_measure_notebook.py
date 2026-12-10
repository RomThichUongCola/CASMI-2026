"""Kernel: reranker cùng-công-thức (`fork-rr477`) có nâng MRR trên holdout không?

Vì sao cần: overlay `kaggle/fork-rr477` khi chạy ở chế độ commit chỉ thấy 12 phân tử
xếp hạng thật (phần còn lại là placeholder smoke), nên audit commit **không kiểm chứng
được** nó. Kernel này chạy đúng thuật toán của overlay trên danh sách 25 ứng viên thật
của holdout, đo MRR trước/sau — không tốn lượt nộp nào.

Cửa của overlay là `library_max < 0.9` (bằng chứng thư viện yếu). Trên holdout ta không
có `frozen_candidate_evidence.parquet`, nên dùng nhóm FULL (Class 2, không có phổ tham
chiếu) làm đại diện cho "yếu", và chạy thêm PART để xem nếu cửa bị rò thì thiệt bao nhiêu.

Dùng:
    uv run python -I scripts/build_rr_measure_notebook.py
    kaggle kernels push -p kaggle/rr-measure
"""

from __future__ import annotations

import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "kaggle", "rr-measure")
KID = os.environ.get("RM_ID", "cngnguynhuuz/casmi26-rr-measure")
BUDGET = int(os.environ.get("RM_BUDGET_S", "3000"))
RUN_DIR = os.environ.get(
    "RM_RUN", os.path.join(ROOT, "artifacts", "holdout_runs", "apexfull-ds-pub-tb5")
)

ho = os.path.join(ROOT, "holdout")
qk = pd.read_csv(os.path.join(ho, "query_keys.csv"))
truth = pd.read_csv(os.path.join(ho, "truth.csv"))
sub = pd.read_csv(
    os.path.join(RUN_DIR, "submission.csv"), dtype=str, keep_default_na=False
)

payload = dict(
    q=[dict(k=str(r.key), m=str(r.molecule_id)) for r in qk.itertuples()],
    t=dict(zip(truth.molecule_id.astype(str), truth.inchikey14.astype(str).str[:14])),
    g=dict(zip(truth.molecule_id.astype(str), truth.group.astype(str))),
    s={
        str(r.molecule_id): [x for x in str(r.smiles).split(";") if x]
        for r in sub.itertuples()
    },
)
print(
    f"{len(payload['q'])} phổ truy vấn | {len(payload['s'])} phân tử | nguồn {RUN_DIR}"
)

SETUP = r"""
import os, sys, glob, json, time, subprocess
import numpy as np, pandas as pd

WHEEL = [w for w in glob.glob('/kaggle/input/**/rdkit*.whl', recursive=True)
         if 'cp312' in os.path.basename(w)]
if WHEEL:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', WHEEL[0]],
                   check=False)
import rdkit
print('rdkit', rdkit.__version__, '| python', sys.version.split()[0], flush=True)

def find(name):
    hits = glob.glob(os.path.join('/kaggle/input', '**', name), recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return sorted(hits, key=len)[0]

POOL = find('pool_meta.parquet')
PACK = os.path.dirname(find('rr_features_runtime.py'))
COMP = None
for p in (os.path.join('/kaggle/input', 'competitions', 'enveda-CASMI26-molecule-id-mass-spectra'),
          os.path.join('/kaggle/input', 'enveda-CASMI26-molecule-id-mass-spectra')):
    if os.path.exists(os.path.join(p, 'train.parquet')):
        COMP = p
        break
assert COMP, 'không thấy dữ liệu cuộc thi'
sys.path.insert(0, PACK)
print('pool', POOL, '| pack', PACK, '| comp', COMP, flush=True)
"""

RUN = r"""
P = json.loads(__PAYLOAD__)
import pyarrow.parquet as pq
import lightgbm as lgb
import rr_features_runtime as F
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

cfg = json.load(open(os.path.join(PACK, 'config.json')))
feats = list(cfg['features'])
ppm = float(cfg.get('ppm', 10.0))
model = lgb.Booster(model_file=os.path.join(PACK, 'model.txt'))
print('model', model.num_trees(), 'cây |', len(feats), 'đặc trưng | ppm', ppm, flush=True)

pool = pd.read_parquet(POOL, columns=['key', 'smiles', 'formula']).dropna(subset=['smiles'])
k2f = dict(zip(pool.key.astype(str), pool.formula.astype(str)))
print('bể', len(pool), flush=True)

AD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218,
      '[M+NH4]+': 18.033823, '[M+K]+': 38.963158, '[M]+': 0.0, '[M]-': 0.0}

def sqrt_norm(it):
    w = np.sqrt(np.clip(it, 0.0, None)); s = w.sum()
    return w / s if s > 0 else w

# ---- phổ truy vấn của holdout, lấy từ train.parquet theo đúng khoá holdout ----
want = {x['k'] for x in P['q']}
by_key = {}
COLS = ['inchikey14', 'precursor_mz', 'adduct', 'base_peak_intensity', 'num_peaks',
        'ms2_mzs', 'ms2_normalized_intensities', 'instrument_type']
pf = pq.ParquetFile(os.path.join(COMP, 'train.parquet'))
for rg in range(pf.metadata.num_row_groups):
    if len(by_key) >= len(want):
        break
    t = pf.read_row_group(rg, columns=COLS).to_pandas()
    t = t[t.instrument_type.astype(str).str.contains('tims', case=False, na=False)]
    for r in t.itertuples(index=False):
        k = f"{r.inchikey14}|{r.precursor_mz!r}|{r.adduct}|{r.base_peak_intensity!r}|{int(r.num_peaks)}"
        if k not in want or k in by_key:
            continue
        mz = np.asarray(r.ms2_mzs, float); it = np.asarray(r.ms2_normalized_intensities, float)
        if len(mz) < 3:
            continue
        o = np.argsort(mz)
        by_key[k] = dict(mz=mz[o], it=sqrt_norm(it[o]), prec=float(r.precursor_mz),
                         adduct=str(r.adduct),
                         mode=1 if str(r.adduct).endswith('+') else -1)
print(f'phổ truy vấn tìm được: {len(by_key)}/{len(want)}', flush=True)

spec_of = {}
for x in P['q']:
    if x['k'] in by_key:
        spec_of.setdefault(x['m'], []).append(by_key[x['k']])

def k14(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    try:
        k = Chem.MolToInchiKey(m)
    except Exception:
        return None
    return k[:14] if k else None

def canon(s):
    m = Chem.MolFromSmiles(str(s))
    return Chem.MolToSmiles(m) if m is not None else None

DIAG = dict(groups2=0, frag_none=0, scored=0)
# Theo dõi từng nhóm: cỡ nhóm, reranker có đặt đáp án lên đầu nhóm không, pipeline thì sao.
GRP = []

def apply_rr(toks, spectra, gk):
    # F.CalcMolFormula (rr_features_runtime) — KHÔNG phải Chem.CalcMolFormula, thuộc tính đó
    # không tồn tại trong RDKit và nằm trong try/except nên sẽ trả None cho mọi ứng viên.
    keys = [canon(x) for x in toks]
    forms = []
    for x in toks:
        try:
            m = Chem.MolFromSmiles(str(x))
            forms.append(F.CalcMolFormula(m) if m is not None else None)
        except Exception:
            forms.append(None)
    groups = {}
    for j, (kk, ff) in enumerate(zip(keys, forms)):
        if kk is None or ff is None:
            continue
        groups.setdefault(ff, []).append(j)
    order = {j: j for j in range(len(toks))}
    moved = 0
    for ff, idx in groups.items():
        if len(idx) < 2:
            continue
        DIAG['groups2'] += 1
        X = []
        for j in idx:
            inf = F.frag_info(toks[j])
            if inf is None:
                DIAG['frag_none'] += 1
                X.append(None); continue
            masses, _m, _nf, _nr, pairs = inf
            fe = F.features_for(masses, pairs, spectra, ppm=ppm)
            fe['f_nring'] = float(_nr); fe['f_log_nsp'] = 0.0
            X.append(fe)
        ok = [(j, x) for j, x in zip(idx, X) if x is not None]
        if len(ok) < 2:
            continue
        DIAG['scored'] += 1
        mat = pd.DataFrame([x for _, x in ok])[feats]
        sc = model.predict(mat)
        slots = sorted(j for j, _ in ok)
        ranked = [j for j, _ in sorted(zip(slots, sc.tolist()), key=lambda t: -t[1])]
        # so sánh TRONG NHÓM: reranker đặt đáp án lên đầu nhóm không? pipeline thì sao?
        GRP.append(dict(size=len(idx),
                        rr_top=int(k14(toks[ranked[0]]) == gk),
                        pipe_top=int(k14(toks[idx[0]]) == gk)))
        for slot, src in zip(slots, ranked):
            if slot != src:
                moved += 1
            order[slot] = src
    if moved == 0:
        return toks, False
    new = [toks[order[j]] for j in range(len(toks))]
    seen, out = [], []
    for x in new:
        kk = canon(x)
        if kk and kk in seen:
            continue
        if kk:
            seen.append(kk)
        out.append(x)
    if len(out) < len(toks):
        for x in toks:
            if x not in out:
                out.append(x)
    return out, (out[:1] != toks[:1])

t0 = time.time()
rows, budget_hit = [], 0
sub_ids = list(P['s'])
for i, mid in enumerate(sub_ids, start=1):
    if time.time() - t0 > __BUDGET__:
        budget_hit = 1
        break
    gk = P['t'].get(mid)
    if not gk:
        continue
    toks = P['s'][mid]
    if len(toks) < 2:
        continue
    rk_b = next((j + 1 for j, x in enumerate(toks) if k14(x) == gk), None)
    sp = spec_of.get(mid)
    if not sp:
        rows.append(dict(m=mid, grp=P['g'].get(mid), ncand=len(toks), rank_before=rk_b,
                         rank_after=rk_b, changed=0, top1_changed=0, no_spec=1))
        continue
    new, top1_ch = apply_rr(toks, sp, gk)
    rk_a = next((j + 1 for j, x in enumerate(new) if k14(x) == gk), None)
    rows.append(dict(m=mid, grp=P['g'].get(mid), ncand=len(toks), rank_before=rk_b,
                     rank_after=rk_a, changed=int(new != toks), top1_changed=int(top1_ch),
                     no_spec=0))
    if i % 25 == 0:
        d = pd.DataFrame(rows)
        print(f'  {i}/{len(sub_ids)} | đổi {int(d.changed.sum())} | {time.time()-t0:.0f}s', flush=True)

df = pd.DataFrame(rows)
df.to_csv('/kaggle/working/rr_measure_rows.csv', index=False)

def summ(d):
    v = d.rank_before.fillna(99).values
    w = d.rank_after.fillna(99).values
    return dict(n=int(len(d)),
                mrr_before=round(float((1.0 / v).mean()), 4),
                mrr_after=round(float((1.0 / w).mean()), 4),
                top1_before=round(float((v == 1).mean()), 3),
                top1_after=round(float((w == 1).mean()), 3),
                changed=int(d.changed.sum()), top1_changed=int(d.top1_changed.sum()))

rep = dict(all=summ(df), budget_hit=budget_hit,
           seconds=round(time.time() - t0, 1),
           no_spec=int(df.no_spec.sum()) if len(df) else 0,
           diag=DIAG)
for g in ('FULL', 'PART'):
    d = df[df.grp == g]
    if len(d):
        rep[g] = summ(d)
if GRP:
    gf = pd.DataFrame(GRP)
    gf['b'] = pd.cut(gf['size'], [1, 2, 3, 5, 100], labels=['2', '3', '4-5', '6+'])
    rep['groups'] = {
        str(b): dict(n=int(len(d)),
                     rr_top1=round(float(d.rr_top.mean()), 3),
                     pipe_top1=round(float(d.pipe_top.mean()), 3))
        for b, d in gf.groupby('b', observed=True)
    }
    gf.to_csv('/kaggle/working/rr_groups.csv', index=False)

json.dump(rep, open('/kaggle/working/rr_measure.json', 'w'), indent=1)
print('\n=== RERANKER CÙNG CÔNG THỨC TRÊN HOLDOUT ===')
print(json.dumps(rep, indent=1), flush=True)
assert DIAG['scored'] > 0, 'không nhóm nào được chấm — reranker không chạy, số liệu vô nghĩa'
assert not GRP or sum(g['pipe_top'] for g in GRP) > 0, 'pipe_top toàn 0 — phép so nhãn hỏng (SMILES vs InChIKey)'
"""

RUN = RUN.replace("__PAYLOAD__", repr(json.dumps(payload))).replace(
    "__BUDGET__", str(BUDGET)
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
            "# CASMI26 — reranker cùng công thức trên holdout\n\n"
            "Chạy đúng thuật toán của overlay `fork-rr477` trên danh sách 25 ứng viên thật, "
            "đo MRR trước/sau. Không tốn lượt nộp.\n"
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
    "dataset_sources": [
        "ahmedberatozer/casmi26-v2-pool",
        "cngnguynhuuz/casmi26-reranker-pack",
        "metric/rdkit-2026-3-3-wheel",
    ],
    "kernel_sources": [],
    "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
    "model_sources": [],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
}
with open(os.path.join(OUT, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)
print("wrote", OUT)
