"""Kernel: kênh "lọc công thức trước, chấm bằng mảnh phổ" có cứu được 68 ca Class-2 đang mất?

Bối cảnh đo được (kernel `casmi26-ho-c2proxy`, 248 cấu trúc MassBank thật có trong PubChem):
  - đáp án nằm trong danh sách 25 : 180/248 (72,6%)
  - 68 ca vắng: chỉ 11 ca là kênh PubChem CÓ mà không thăng hạng; **55 ca không kênh nào có**
  - kênh PubChem chỉ trả top-25 trong cửa sổ ±10 ppm có trung vị ~10.000 cấu trúc

Giả thuyết: trong 10.000 cấu trúc đồng khối lượng đó, phần lớn KHÁC CÔNG THỨC — chúng chỉ
trùng khối lượng. Đáp án thì trùng công thức với truy vấn (bản ghi MassBank cho sẵn công
thức). Lọc công thức trước sẽ thu bể còn vài chục đồng phân, rồi xếp bằng đặc trưng mảnh
phổ thay vì vân tay dự đoán.

Đo: trên từng phân tử, sau khi lọc công thức, đáp án có vào top 25 / top 3 / hạng 1 không.
Tách riêng nhóm 68 ca đang mất — đó mới là con số quyết định.

Không tốn lượt nộp.

Dùng:
    uv run python -I scripts/build_c2_formula_ret_notebook.py
    kaggle kernels push -p kaggle/c2-formula-ret
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "kaggle", "c2-formula-ret")
KID = os.environ.get("CFR_ID", "cngnguynhuuz/casmi26-c2-formula-ret")
PPM = float(os.environ.get("CFR_PPM", "10"))
MAXC = int(os.environ.get("CFR_MAXC", "40000"))
BUDGET = int(os.environ.get("CFR_BUDGET_S", "4200"))
MAXMATCH = int(os.environ.get("CFR_MAXMATCH", "400"))

# ---- dựng lại đúng tập 248 phân tử của kernel c2proxy ----
_pc = pd.read_csv(
    os.path.join(ROOT, "artifacts", "pubchem_cov", "pubchem_coverage_rows.csv")
)
_pc["found"] = _pc.found.astype(str).str.lower().isin(("true", "1"))
d = pd.read_parquet(os.path.join(ROOT, "artifacts", "validation_external.parquet"))
d = d.drop_duplicates("key14")
d = d[
    d.key14.astype(str).isin(set(_pc.loc[_pc.found, "key14"].astype(str)))
].reset_index(drop=True)
d["mid"] = [f"c2p{i:03d}" for i in range(len(d))]

diag = pd.read_csv(os.path.join(ROOT, "artifacts", "c2proxy_diag.csv"))
miss = dict(zip(diag.mid.astype(str), ~diag.in_sub.astype(bool)))

cases = []
for r in d.itertuples(index=False):
    mz = np.asarray(r.ms2_mzs, float)
    it = np.asarray(r.ms2_it, float)
    mx = float(it.max()) if len(it) else 0.0
    it = it / mx if mx > 0 else it
    o = np.argsort(mz)
    cases.append(
        dict(
            mid=r.mid,
            k=str(r.key14),
            f=str(r.formula),
            nm=round(float(r.neutral_mass), 5),
            p=round(float(r.precursor_mz), 5),
            a=str(r.adduct),
            m="positive" if int(r.ion_mode) > 0 else "negative",
            in_list=int(not miss.get(r.mid, True)),
            x=np.round(mz[o], 4).tolist(),
            y=np.round(it[o], 5).tolist(),
        )
    )
print(
    f"{len(cases)} phân tử | trong đó {sum(1 for c in cases if not c['in_list'])} ca đang mất"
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

MASS = find('pc_mass.npy')
OFF = find('pc_off.npy')
SMI = find('pc_smiles.npy')
print('mass', MASS, '| off', OFF, '| smi', SMI, flush=True)
"""

RUN = r"""
CASES = json.loads(__CASES__)
import rr_features_runtime as RR
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as RDM
RDLogger.DisableLog('rdApp.*')

mass = np.load(MASS, mmap_mode='r')
off = np.load(OFF, mmap_mode='r')
smi = np.load(SMI, mmap_mode='r')
print('pc_mass', mass.shape, '| trung vị', float(np.median(mass[::1000])), flush=True)

order = np.argsort(np.asarray(mass, dtype=np.float64), kind='stable')
msorted = np.asarray(mass, dtype=np.float64)[order]
print('đã sắp xếp khối lượng', flush=True)

def smiles_at(i):
    a, b = int(off[i]), int(off[i + 1])
    if not (0 < b - a <= 400):
        return None
    return bytes(np.asarray(smi[a:b])).decode('utf-8', 'replace')

def k14(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    try:
        v = Chem.MolToInchiKey(m)
    except Exception:
        return None
    return v[:14] if v else None

def sqrt_norm(it):
    w = np.sqrt(np.clip(np.asarray(it, float), 0.0, None))
    s = w.sum()
    return w / s if s > 0 else w

SHIFTS = [0.0, 1.007276]
t0 = time.time()
rows, budget_hit = [], 0
for ci, c in enumerate(CASES):
    if time.time() - t0 > __BUDGET__:
        budget_hit = 1
        break
    spec = [dict(mz=np.asarray(c['x'], float), it=sqrt_norm(c['y']),
                 prec=c['p'], adduct=c['a'],
                 mode=1 if c['m'] == 'positive' else -1)]
    want_f = c['f']
    matches, n_scan, tgt_rank, tgt_smi = [], 0, None, None
    seen = set()
    for sh in SHIFTS:
        centre = c['nm'] + sh
        lo = centre * (1 - __PPM__ * 1e-6)
        hi = centre * (1 + __PPM__ * 1e-6)
        i0 = int(np.searchsorted(msorted, lo, 'left'))
        i1 = int(np.searchsorted(msorted, hi, 'right'))
        if i1 - i0 > __MAXC__:
            i1 = i0 + __MAXC__
        for j in range(i0, i1):
            idx = int(order[j])
            s = smiles_at(idx)
            if s is None or s in seen:
                continue
            seen.add(s)
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            n_scan += 1
            if RDM.CalcMolFormula(m) != want_f:
                continue
            matches.append((s, m))
            if len(matches) >= __MAXMATCH__:
                break
        if len(matches) >= __MAXMATCH__:
            break
    # chấm các đồng phân bằng đặc trưng mảnh phổ
    scored = []
    for s, m in matches:
        if k14(s) == c['k']:
            tgt_smi = s
        inf = RR.frag_info(s)
        if inf is None:
            continue
        masses, _mm, _nf, _nr, pairs = inf
        try:
            fe = RR.features_for(masses, pairs, spec, ppm=__PPM__)
        except Exception:
            continue
        scored.append((float(fe.get('f_comb_max', 0.0)), s))
    scored.sort(key=lambda t: -t[0])
    if tgt_smi is not None:
        for r_i, (_sc, s) in enumerate(scored, start=1):
            if s == tgt_smi:
                tgt_rank = r_i
                break
    rows.append(dict(mid=c['mid'], in_list=c['in_list'], n_scan=n_scan,
                     n_match=len(matches), n_scored=len(scored),
                     truth_found=int(tgt_smi is not None), rank=tgt_rank))
    if (ci + 1) % 20 == 0:
        df = pd.DataFrame(rows)
        v = df['rank'].dropna().values
        print(f'  {ci+1}/{len(CASES)} | có đáp án trong đồng phân: {int(df.truth_found.sum())} '
              f'| hạng1 {(v==1).mean() if len(v) else 0:.3f} | {time.time()-t0:.0f}s', flush=True)

df = pd.DataFrame(rows)
df.to_csv('/kaggle/working/c2_formula_ret_rows.csv', index=False)

def summ(x):
    v = x['rank'].dropna().values
    return dict(n=int(len(x)), truth_found=int(x.truth_found.sum()),
                n_match_median=float(x.n_match.median()) if len(x) else 0,
                top1=round(float((v == 1).mean()), 3) if len(v) else 0,
                top3=round(float((v <= 3).mean()), 3) if len(v) else 0,
                top25=round(float((v <= 25).mean()), 3) if len(v) else 0,
                mrr=round(float((1.0 / v).mean()), 4) if len(v) else 0)

rep = dict(all=summ(df), budget_hit=budget_hit, seconds=round(time.time() - t0, 1),
           ppm=__PPM__, maxc=__MAXC__, maxmatch=__MAXMATCH__)
rep['missing68'] = summ(df[df.in_list == 0])
rep['covered180'] = summ(df[df.in_list == 1])
json.dump(rep, open('/kaggle/working/c2_formula_ret.json', 'w'), indent=1)
print('\n=== KÊNH LỌC CÔNG THỨC + MẢNH PHỔ ===')
print(json.dumps(rep, indent=1), flush=True)
assert rep['all']['truth_found'] > 0, 'không tìm thấy đáp án nào — kênh không chạy, số liệu vô nghĩa'
"""

RUN = (
    RUN.replace("__CASES__", repr(json.dumps(cases)))
    .replace("__PPM__", str(PPM))
    .replace("__MAXC__", str(MAXC))
    .replace("__MAXMATCH__", str(MAXMATCH))
    .replace("__BUDGET__", str(BUDGET))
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
            "# CASMI26 — kênh lọc công thức trước, chấm bằng mảnh phổ\n\n"
            "Đo xem 68 ca Class-2 đang mất có được cứu không. Không tốn lượt nộp.\n"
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
        "ahmedberatozer/casmi26-pubchem-tier",
        "metric/rdkit-2026-3-3-wheel",
    ],
    "kernel_sources": [],
    "competition_sources": [],
    "model_sources": [],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
}
with open(os.path.join(OUT, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)
print("wrote", OUT, "| ppm", PPM, "| maxc", MAXC, "| maxmatch", MAXMATCH)
