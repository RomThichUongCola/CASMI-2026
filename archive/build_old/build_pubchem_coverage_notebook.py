"""Kernel đo ĐỘ PHỦ của bể PubChem trên bộ validation ngoài (297 cấu trúc MassBank).

Vì sao chạy trên Kaggle: dataset `ahmedberatozer/casmi26-pubchem-tier` (7,2 GB) được
mount sẵn ở /kaggle/input — tải local mất hàng giờ, trên Kaggle là 0 giây.

Câu hỏi: bể engine-2 (710k) chỉ phủ 104/297 cấu trúc ngoài train. Kênh PubChem của
pipeline (106 triệu cấu trúc) có phủ phần còn lại không? Đây là phép đo phân biệt giữa
"nút thắt là bộ chấm" và "nút thắt là bể ứng viên".

Cách làm — không cần canonical hoá 106 triệu cấu trúc:
  1. nạp `pc_mass` (khối lượng mỗi cấu trúc) và `pc_off` (offset vào bộ đệm SMILES);
  2. với từng cấu trúc đích, lọc ứng viên theo cửa sổ khối lượng (chạy cả hai giả thuyết:
     khối lượng trung tính và +1,00783 cho [M+H]+) — bước này chỉ để TỈA;
  3. chỉ canonical hoá những ứng viên lọt qua tỉa, rồi so chuỗi với SMILES đích đã
     canonical hoá — đây mới là bước QUYẾT ĐỊNH.

Dùng:
    uv run python -I scripts/build_pubchem_coverage_notebook.py
    kaggle kernels push -p kaggle/pubchem-cov
"""

from __future__ import annotations

import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "kaggle", "pubchem-cov")
KID = os.environ.get("PC_ID", "cngnguynhuuz/casmi26-pubchem-cov")

PPM = float(os.environ.get("PC_PPM", "10"))
MAXC = int(os.environ.get("PC_MAXC", "60000"))
BUDGET = int(os.environ.get("PC_BUDGET_S", "3000"))

val = pd.read_parquet(os.path.join(ROOT, "artifacts", "validation_external.parquet"))
uni = val.drop_duplicates("key14")[["key14", "smiles", "neutral_mass", "formula"]]
# Bể PubChem chỉ chứa khối lượng 150,0–1.249,9995 Da (đo từ lần chạy đầu). Cấu trúc ngoài
# miền này KHÔNG THỂ tìm thấy dù bể có phủ — giữ chúng trong mẫu sẽ làm phép đo bị chặn dưới.
IN_LO, IN_HI = 150.5, 1249.5
_cand = [
    dict(
        key14=str(r.key14),
        smiles=str(r.smiles),
        nm=float(r.neutral_mass),
        formula=str(r.formula),
    )
    for r in uni.itertuples()
    if str(r.smiles).strip()
]
targets = [t for t in _cand if IN_LO <= t["nm"] <= IN_HI]
print(
    f"{len(targets)} cấu trúc đích trong miền khối lượng của bể "
    f"(bỏ {len(_cand) - len(targets)} cấu trúc ngoài {IN_LO:.0f}–{IN_HI:.0f} Da)"
)

SETUP = r"""
import os, sys, json, glob, time, subprocess
import numpy as np

# RDKit không có trong image mặc định (image đó còn là Python 3.13, wheel là cp312).
# Dùng đúng image + wheel mà kernel rig Class-3 đã chạy được.
WHEEL = [w for w in glob.glob('/kaggle/input/**/rdkit*.whl', recursive=True)
         if 'cp312' in os.path.basename(w)]
if WHEEL:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', WHEEL[0]],
                   check=False)
import rdkit
print('rdkit', rdkit.__version__, '| python', sys.version.split()[0], flush=True)

IN = '/kaggle/input'
def find(name):
    hits = glob.glob(os.path.join(IN, '**', name), recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return sorted(hits, key=len)[0]

MASS = find('pc_mass.npy')
OFF  = find('pc_off.npy')
SMI  = find('pc_smiles.npy')
print('mass', MASS, '| off', OFF, '| smiles', SMI, flush=True)
"""

RUN = r'''
TARGETS = json.loads(__TARGETS__)

from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

mass = np.load(MASS, mmap_mode='r')
off  = np.load(OFF, mmap_mode='r')
smi  = np.load(SMI, mmap_mode='r')
print('pc_mass', mass.shape, mass.dtype, '| min/max', float(mass.min()), float(mass.max()),
      '| trung vị', float(np.median(mass[::1000])), flush=True)
print('pc_off ', off.shape, off.dtype, '| byte cuối', int(off[-1]), '| dtype smiles', smi.dtype,
      smi.shape, flush=True)

# sắp xếp theo khối lượng để bisect
order = np.argsort(np.asarray(mass, dtype=np.float64), kind='stable')
msorted = np.asarray(mass, dtype=np.float64)[order]
print('đã sắp xếp khối lượng', flush=True)

def canon(s):
    m = Chem.MolFromSmiles(s)
    # isomericSmiles=False: metric của cuộc thi so bằng InChIKey14, tức BỎ stereo và tautomer.
    # Giữ stereo sẽ làm hai cấu trúc cùng khung nhưng khác cấu hình lập thể bị coi là khác nhau
    # — sai với định nghĩa đáp án đúng.
    return Chem.MolToSmiles(m, isomericSmiles=False) if m is not None else None

def smiles_at(i):
    a, b = int(off[i]), int(off[i + 1])
    return bytes(np.asarray(smi[a:b])).decode('utf-8', 'replace')

def decode_ok(i):
    """Chỉ nhận offset hợp lệ và độ dài hợp lý."""
    a, b = int(off[i]), int(off[i + 1])
    return 0 < (b - a) <= 400

SHIFTS = [0.0, 1.007276]     # khối lượng trung tính, hoặc [M+H]+
t0 = time.time()
hits, stats, budget_hit = [], [], 0
for n, t in enumerate(TARGETS):
    if time.time() - t0 > __BUDGET__:
        budget_hit = 1
        break
    target_can = canon(t['smiles'])
    if target_can is None:
        continue
    found = None
    ncand = 0
    for sh in SHIFTS:
        centre = t['nm'] + sh
        lo = centre * (1 - __PPM__ * 1e-6)
        hi = centre * (1 + __PPM__ * 1e-6)
        i0 = int(np.searchsorted(msorted, lo, 'left'))
        i1 = int(np.searchsorted(msorted, hi, 'right'))
        if i1 - i0 > __MAXC__:
            i1 = i0 + __MAXC__
        ncand += i1 - i0
        for j in range(i0, i1):
            idx = int(order[j])
            if not decode_ok(idx):
                continue
            try:
                c = canon(smiles_at(idx))
            except Exception:
                continue
            if c == target_can:
                found = idx
                break
        if found is not None:
            break
    hits.append(found is not None)
    stats.append(dict(key14=t['key14'], nm=t['nm'], ncand=ncand, found=bool(found is not None)))
    if (n + 1) % 25 == 0:
        print(f"  {n+1}/{len(TARGETS)} | tìm thấy {sum(hits)} | {time.time()-t0:.0f}s", flush=True)

import pandas as pd
df = pd.DataFrame(stats)
df.to_csv('/kaggle/working/pubchem_coverage_rows.csv', index=False)
nc = df.ncand.values if len(df) else np.array([0])
rep = dict(n_target=int(len(df)), found=int(df.found.sum()) if len(df) else 0,
           frac=float(df.found.mean()) if len(df) else 0.0,
           cand_median=float(np.median(nc)), cand_p90=float(np.quantile(nc, .9)),
           budget_hit=budget_hit, seconds=round(time.time() - t0, 1), ppm=__PPM__)
json.dump(rep, open('/kaggle/working/pubchem_coverage.json', 'w'), indent=1)
print('\n=== KẾT QUẢ ===')
print(json.dumps(rep, indent=1), flush=True)
'''

RUN = (
    RUN.replace("__TARGETS__", repr(json.dumps(targets)))
    .replace("__PPM__", str(PPM))
    .replace("__MAXC__", str(MAXC))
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
            "# CASMI26 — độ phủ của bể PubChem trên cấu trúc ngoài cuộc thi\n\n"
            "297 cấu trúc thật từ MassBank, không có trong `train.parquet`, 100% có trong PubChem. "
            "Bể engine-2 phủ 104/297 (35%). Kernel này đo kênh PubChem của pipeline phủ được bao nhiêu.\n"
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
        "ahmedberatozer/casmi26-pubchem-tier",
        "metric/rdkit-2026-3-3-wheel",
    ],
    "kernel_sources": [],
    "competition_sources": [],
    "model_sources": [],
    # image Python 3.12 — image mặc định là 3.13 và wheel RDKit là cp312
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
}
with open(os.path.join(OUT, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)
print("wrote", OUT, "| targets", len(targets), "| ppm", PPM, "| maxc", MAXC)
