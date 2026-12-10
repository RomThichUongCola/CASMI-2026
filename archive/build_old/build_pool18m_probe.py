"""Kiểm trên TPU: bể ứng viên 18M (rishavae/casmi-2026-candidate-database) có chứa
đáp án của những ca mà bể 710k của pipeline KHÔNG có hay không.

Vì sao: trên 248 ca Class-2 thật, 68 ca trượt khỏi top-25 và **0/68** có đáp án trong bể
710k. Nếu bể 18M (COCONUT 2.0 + PubChem, lọc 100-1200 Da, dedup InChIKey14) chứa chúng
thì đó là lỗi ĐỘ PHỦ chứ không phải xếp hạng, và mở rộng bể là hướng có thật.

Chạy trên TPU: không tốn quota GPU (GPU còn ~4 h và chỉ dành cho kernel nộp).
"""
from __future__ import annotations

import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "kaggle", "fork-479fch")     # chi de lay khung notebook
OUT = os.path.join(ROOT, "kaggle", "tpu-pool18m")
KID = "cngnguynhuuz/casmi26-tpu-pool18m"

keys = json.load(open(os.path.join(ROOT, "artifacts", "c2_keys_for_pool_probe.json")))

CELL = '''# [p18] be 18M co chua dap an cua 68 ca TRUOT khong?
import glob as _g
import json as _j
import pandas as _pd

_KEYS = _j.loads(__KEYS__)
_want = set(_KEYS["all"]); _miss = set(_KEYS["miss"])
print("[p18] can kiem", len(_want), "khoa, trong do", len(_miss), "ca truot", flush=True)

_shards = sorted(_g.glob("/kaggle/input/**/*.parquet", recursive=True))
print("[p18] shards", len(_shards), flush=True)
_f_all, _f_miss, _rows, _bad = set(), set(), 0, []
for _p in _shards:
    try:
        _d = _pd.read_parquet(_p)
    except Exception as _e:
        _bad.append(_p.split("/")[-1] + ": " + repr(_e)); continue
    _col = next((c for c in _d.columns if "inchikey" in c.lower()), None)
    if _col is None:
        _col = next((c for c in _d.columns if c.lower() in ("key", "key14")), None)
    if _col is None:
        _bad.append(_p.split("/")[-1] + " thieu cot key: " + str(list(_d.columns)[:10])); continue
    _k = _d[_col].astype(str).str.slice(0, 14)
    _ks = set(_k)
    _rows += len(_d)
    _f_all |= (_ks & _want); _f_miss |= (_ks & _miss)
    print(f"[p18] {_p.split('/')[-1]} rows={len(_d)} | tong co {len(_f_all)}/{len(_want)} |"
          f" ca truot {len(_f_miss)}/{len(_miss)}", flush=True)

print("[p18] RESULT", _j.dumps({"rows": _rows, "found_all": len(_f_all),
                               "found_miss": len(_f_miss), "n_all": len(_want),
                               "n_miss": len(_miss), "bad": _bad}), flush=True)
_j.dump({"rows": _rows, "found_all": sorted(_f_all), "found_miss": sorted(_f_miss),
         "bad": _bad}, open("/kaggle/working/pool18m_probe.json", "w"))
'''


def main() -> None:
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    cell = CELL.replace("__KEYS__", repr(json.dumps(keys)))
    compile(cell, "<p18>", "exec")

    nb = {"cells": [{"cell_type": "markdown", "metadata": {},
                     "source": ["# Be 18M co chua dap an cua 68 ca truot?\n"]},
                    {"cell_type": "code", "execution_count": None, "metadata": {},
                     "outputs": [], "source": cell.splitlines(keepends=True)}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                      "name": "python3"},
                       "language_info": {"name": "python", "version": "3.12"}},
          "nbformat": 4, "nbformat_minor": 5}
    with open(os.path.join(OUT, "notebook.ipynb"), "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

    meta = {"id": KID, "title": "casmi26 tpu pool18m", "code_file": "notebook.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": False, "enable_tpu": True, "enable_internet": False,
            "keywords": [], "dataset_sources": ["rishavae/casmi-2026-candidate-database"],
            "kernel_sources": [], "competition_sources": [], "model_sources": []}
    with open(os.path.join(OUT, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"-> {OUT} | {KID} | TPU, 0 GPU | {os.path.getsize(os.path.join(OUT,'notebook.ipynb'))/1e3:.1f} KB")


if __name__ == "__main__":
    main()
