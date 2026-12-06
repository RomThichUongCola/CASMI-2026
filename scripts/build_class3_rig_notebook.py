"""Dựng notebook Kaggle cho rig Class-3 từ scripts/class3_rig.py.

Biến môi trường: RIG_K_LIST (vd "6,20,40"), RIG_CAP_LIST ("150,150,300"),
RIG_N (số phân tử), RIG_OUT/RIG_ID (đường dẫn và tên kernel).
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RIG = open(os.path.join(ROOT, "scripts", "class3_rig.py"), encoding="utf-8").read()
RRPACK = open(os.path.join(ROOT, "kaggle", "rrpack", "rr_features_runtime.py"), encoding="utf-8").read()
OUT = os.environ.get("RIG_OUT") or os.path.join(ROOT, "kaggle", "class3-rig")
KERNEL_ID = os.environ.get("RIG_ID", "cngnguynhuuz/casmi26-class3-rig")
K_LIST = [int(x) for x in os.environ.get("RIG_K_LIST", "6").split(",")]
CAP_LIST = [int(x) for x in os.environ.get("RIG_CAP_LIST", "150").split(",")]
RIG_N = int(os.environ.get("RIG_N", "100"))
assert len(K_LIST) == len(CAP_LIST), "K_LIST va CAP_LIST phai bang so phan tu"

SETUP = r'''
import os, sys, glob, shutil, subprocess, time
print("python", sys.version, flush=True)

# --- RDKit đúng phiên bản đã sinh pool_meta.key ---
WHEEL = [w for w in glob.glob("/kaggle/input/**/rdkit*.whl", recursive=True) if "cp312" in os.path.basename(w)]
if WHEEL:
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", WHEEL[0]], check=False)
try:
    import rdkit; print("rdkit", rdkit.__version__, flush=True)
except Exception as e:
    print("rdkit import failed", e, flush=True)

def find(name):
    hits = glob.glob(os.path.join("/kaggle/input", "**", name), recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return sorted(hits, key=len)[0]

CODE = os.path.dirname(os.path.dirname(find("casmi26-v4b-models/code/casmi/engine.py")))
print("code dir", CODE, flush=True)
sys.path.insert(0, CODE)

WORK = "/kaggle/tmp/rig"       # ephemeral: KHONG dua 1,5 GB cache vao output
OUTDIR = "/kaggle/working/rig_out"
try:
    os.makedirs(WORK, exist_ok=True)
except Exception:
    WORK = "/tmp/rig"; os.makedirs(WORK, exist_ok=True)
os.makedirs(OUTDIR, exist_ok=True)

POOL = os.path.dirname(find("pool_meta.parquet"))
print("pool dir", POOL, flush=True)
for name in ("pool_meta.parquet", "pool_fp.npy", "fp_bits.npy", "train_structs.parquet", "train_fp_sel.npy"):
    dst = os.path.join(WORK, name)
    if not os.path.exists(dst):
        os.symlink(os.path.join(POOL, name), dst)

TRAIN = find("train.parquet")
print("train", TRAIN, os.path.getsize(TRAIN), flush=True)
'''

RUN = r'''
import importlib, sys
sys.path.insert(0, "/kaggle/working")
open("/kaggle/working/class3_rig.py", "w", encoding="utf-8").write(RIG_SRC)
import class3_rig
class3_rig.build_cache(TRAIN, WORK)
USE_BANK = bool(__BANK__)
BANK = find("fpnet_full1.pt") if USE_BANK else None
BITS = find("fp_bits.npy") if USE_BANK else None
print("bank", BANK, "| bits", BITS, flush=True)
importlib.reload(class3_rig)
df = class3_rig.run(None, WORK, OUTDIR,
                    n_mol=__N__,
                    m_list=[0, 5, 20],
                    k_list=__K__,
                    cap_list=__CAP__,
                    ppm_win=10.0, mass_lo=200.0, mass_hi=500.0, min_spectra=3,
                    query_libs=[9],   # enveda-np-examples: gan voi tap an nhat
                    workers=1,        # fork + numba tung treo; tuan tu la duong da biet chay dung
                    max_seconds=__MAXS__, bank_path=BANK, bits_path=BITS)
print(df.head().to_string(index=False))

# Dọn cache để output kernel chi con vai chuc KB (tranh upload 1,5 GB)
import shutil as _sh
_sh.rmtree(WORK, ignore_errors=True)
print("da don cache:", WORK, flush=True)
'''

RUN = (RUN.replace("__N__", str(RIG_N))
          .replace("__K__", repr(K_LIST))
          .replace("__CAP__", repr(CAP_LIST))
          .replace("__MAXS__", os.environ.get("RIG_MAXS", "3000"))
          .replace("__BANK__", "1" if os.environ.get("RIG_BANK", "0") == "1" else "0"))


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


nb = {
    "cells": [
        md("# CASMI26 — Class-3 generation-recall rig\n\n"
           "Đo recall của generator engine-1 theo số parent (K), trần `gen_max_total`, và số analog gần nhất bị ẩn (M).\n"
           "Không cần ranker, không cần FPNet, chạy CPU.\n"),
        code(SETUP),
        code("RIG_SRC = r'''" + RIG.replace("'''", "\\'\\'\\'") + "'''\n"),
        code("RR_SRC = r'''" + RRPACK.replace("'''", "\\'\\'\\'") + "'''\n"
             "open('/kaggle/working/rr_features_runtime.py', 'w', encoding='utf-8').write(RR_SRC)\n"
             "print('rr_features_runtime written', len(RR_SRC), flush=True)\n"),
        code(RUN),
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "version": "3.12"}},
    "nbformat": 4, "nbformat_minor": 5,
}

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "notebook.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

meta = {
    "id": KERNEL_ID,
    "title": KERNEL_ID.split("/")[-1].replace("-", " "),
    "code_file": "notebook.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "keywords": [],
    "dataset_sources": [
        "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
        "ahmedberatozer/casmi26-v2-pool",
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
