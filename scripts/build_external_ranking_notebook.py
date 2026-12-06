"""Kernel đo XẾP HẠNG trên phổ thật NGOÀI cuộc thi (MassBank), không phải holdout.

Bối cảnh: vừa đo được bể PubChem của pipeline phủ 84,6% cấu trúc Class 2 ngoài cuộc thi,
nên nút thắt không phải độ phủ mà là **chọn đúng trong nhóm đồng phân**. Kernel này đo đúng
việc đó trên phổ thật, thay vì trên phân tử lấy từ train.

Thiết kế:
  - Mỗi CA = một phổ MassBank (truy vấn), đáp án = cấu trúc của chính nó.
  - Ứng viên = đáp án + tối đa 48 cấu trúc CÙNG CÔNG THỨC lấy từ bể 710k (decoy thật, không
    phải nhiễu tự tạo).
  - Chấm bằng đặc trưng mảnh phổ `f_comb_max` (bộ đặc trưng của reranker cùng-công-thức).
  - Báo top1 / MRR@25.

Giới hạn phải nhớ khi đọc: đáp án được ĐẶT SẴN vào danh sách, nên phép đo này chỉ nói về
khả năng phân biệt đồng phân, không nói về độ phủ. Và thiết bị là Q-TOF/QFT, không phải
timsTOF như cuộc thi.

Dùng:
    uv run python -I scripts/build_external_ranking_notebook.py
    kaggle kernels push -p kaggle/ext-rank
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "kaggle", "ext-rank")
KID = os.environ.get("XR_ID", "cngnguynhuuz/casmi26-ext-rank")
N_CASES = int(os.environ.get("XR_N", "1000"))
MAX_DECOY = int(os.environ.get("XR_DECOY", "48"))
BUDGET = int(os.environ.get("XR_BUDGET_S", "3000"))
PPM = float(os.environ.get("XR_PPM", "10"))

val = pd.read_parquet(os.path.join(ROOT, "artifacts", "validation_external.parquet"))
val = val[val.smiles.astype(str).str.len() > 0]
rng = np.random.default_rng(7)
if len(val) > N_CASES:
    idx = rng.choice(len(val), size=N_CASES, replace=False)
    val = val.iloc[np.sort(idx)]
cases = []
for r in val.itertuples():
    mz = np.round(np.asarray(r.ms2_mzs, float), 4).tolist()
    it = np.round(np.asarray(r.ms2_it, float), 3).tolist()
    cases.append(
        dict(
            k=str(r.key14),
            s=str(r.smiles),
            f=str(r.formula),
            p=float(r.precursor_mz),
            a=str(r.adduct),
            m=int(r.ion_mode),
            x=mz,
            y=it,
        )
    )
print(f"{len(cases)} ca | {val.key14.nunique()} cấu trúc")

SETUP = r"""
import os, sys, glob, subprocess, json, time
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
print('pool', POOL, flush=True)
"""

RUN = r"""
CASES = json.loads(__CASES__)
import rr_features_runtime as RR

pool = pd.read_parquet(POOL, columns=['key', 'smiles', 'formula'])
pool = pool.dropna(subset=['smiles', 'formula'])
pool['formula'] = pool.formula.astype(str)
by_formula = {}
for k, s, f in zip(pool.key.astype(str), pool.smiles.astype(str), pool.formula):
    by_formula.setdefault(f, []).append((k, s))
print(f"bể: {len(pool):,} cấu trúc | {len(by_formula):,} công thức | "
      f"trung vị mỗi công thức: {np.median([len(v) for v in by_formula.values()]):.0f}", flush=True)

rng = np.random.default_rng(11)
t0 = time.time()
rows, budget_hit = [], 0
for i, c in enumerate(CASES):
    if time.time() - t0 > __BUDGET__:
        budget_hit = 1
        break
    grp = by_formula.get(c['f'], [])
    if len(grp) < 3:
        continue
    decoys = [(k, s) for k, s in grp if k != c['k']]
    if len(decoys) > __DECOY__:
        pick = rng.choice(len(decoys), size=__DECOY__, replace=False)
        decoys = [decoys[j] for j in pick]
    cands = [(c['k'], c['s'])] + decoys
    spectra = [dict(mz=np.asarray(c['x'], float), it=np.asarray(c['y'], float),
                    prec=c['p'], adduct=c['a'], mode=c['m'])]
    scores = []
    for kk, ss in cands:
        inf = RR.frag_info(ss)
        if inf is None:
            scores.append(-1.0)
            continue
        masses, _m, _nf, _nr, pairs = inf
        try:
            fe = RR.features_for(masses, pairs, spectra, ppm=__PPM__)
            scores.append(float(fe.get('f_comb_max', 0.0)))
        except Exception:
            scores.append(-1.0)
    order = np.argsort(-np.asarray(scores), kind='stable')
    rank = int(np.flatnonzero(order == 0)[0]) + 1
    rows.append(dict(key=c['k'], rank=rank, ncand=len(cands)))
    if (i + 1) % 100 == 0:
        r_now = np.array([r['rank'] for r in rows])
        print(f"  {i+1}/{len(CASES)} | n={len(rows)} top1={(r_now==1).mean():.3f} "
              f"MRR={(1.0/r_now).mean():.4f} | {time.time()-t0:.0f}s", flush=True)

df = pd.DataFrame(rows)
df.to_csv('/kaggle/working/ext_rank_rows.csv', index=False)
if len(df):
    r = df['rank'].values
    rep = dict(n=int(len(df)), top1=float((r == 1).mean()),
               top3=float((r <= 3).mean()),
               mrr=float((1.0 / r).mean()),
               median_rank=float(np.median(r)),
               median_ncand=float(np.median(df.ncand)),
               budget_hit=budget_hit, seconds=round(time.time()-t0, 1), ppm=__PPM__)
else:
    rep = dict(n=0, budget_hit=budget_hit, seconds=round(time.time()-t0, 1))
json.dump(rep, open('/kaggle/working/ext_rank.json', 'w'), indent=1)
print('\n=== XẾP HẠNG TRÊN PHỔ NGOÀI CUỘC THI ===')
print(json.dumps(rep, indent=1), flush=True)
"""

RUN = (
    RUN.replace("__CASES__", repr(json.dumps(cases)))
    .replace("__DECOY__", str(MAX_DECOY))
    .replace("__BUDGET__", str(BUDGET))
    .replace("__PPM__", str(PPM))
)

RR = open(
    os.path.join(ROOT, "kaggle", "rrpack", "rr_features_runtime.py"), encoding="utf-8"
).read()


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
            "# CASMI26 — xếp hạng trên phổ NGOÀI cuộc thi (MassBank)\n\n"
            "Mỗi ca là một phổ MassBank thật; ứng viên là đáp án + decoy cùng công thức lấy từ bể 710k. "
            "Đo khả năng phân biệt đồng phân bằng đặc trưng mảnh phổ. Không đo độ phủ.\n"
        ),
        code(SETUP),
        code(
            "RR_SRC = r'''" + RR.replace("'''", "\\'\\'\\'") + "'''\n"
            "open('/kaggle/working/rr_features_runtime.py', 'w', encoding='utf-8').write(RR_SRC)\n"
            "sys.path.insert(0, '/kaggle/working')\n"
            "print('rr_features_runtime', len(RR_SRC), flush=True)\n"
        ),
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
        "metric/rdkit-2026-3-3-wheel",
    ],
    "kernel_sources": [],
    "competition_sources": [],
    "model_sources": [],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
}
with open(os.path.join(OUT, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)
print("wrote", OUT, "| cases", len(cases), "| decoy", MAX_DECOY, "| ppm", PPM)
