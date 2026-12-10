"""Parse TOÀN BỘ MassBank (142.978 bản ghi) thành một parquet gọn.

Vì sao: cần tập huấn luyện cho bộ chấm đồng phân cùng công thức. `build_validation_external.py`
chỉ giữ 297 bản ghi "ngoài train"; ở đây giữ tất cả, để có vài chục nghìn cặp (phổ, cấu trúc).

Dùng:
    uv run python -I scripts/parse_massbank_all.py --src artifacts/datasets/massbank/repo \
        --out artifacts/massbank_all.parquet
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "bve", os.path.join(ROOT, "scripts", "build_validation_external.py")
)
_bve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bve)
parse_record = _bve.parse_record

MIN_PEAKS = 5


def one(path):
    try:
        r = parse_record(path)
    except Exception:
        return None
    if not r:
        return None
    peaks = r.get("peaks") or []
    if len(peaks) < MIN_PEAKS:
        return None
    for k in ("smiles", "formula", "precursor_mz", "adduct", "ion_mode", "inchikey"):
        if r.get(k) in (None, "", 0):
            return None
    ik = str(r["inchikey"]).strip().upper()
    if len(ik) < 14:
        return None
    mz = np.asarray([p[0] for p in peaks], np.float32)
    it = np.asarray([p[1] for p in peaks], np.float32)
    o = np.argsort(mz)
    mx = float(it.max())
    if mx <= 0:
        return None
    return dict(
        accession=str(r.get("accession", os.path.basename(path))),
        key14=ik[:14],
        smiles=str(r["smiles"]),
        formula=str(r["formula"]),
        precursor_mz=float(r["precursor_mz"]),
        adduct=str(r["adduct"]),
        ion_mode=int(r["ion_mode"]),
        instrument=str(r.get("instrument", "")),
        n_peaks=int(len(mz)),
        ms2_mzs=mz[o],
        ms2_it=(it[o] / mx).astype(np.float32),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "artifacts/datasets/massbank/repo"))
    ap.add_argument("--out", default=os.path.join(ROOT, "artifacts/massbank_all.parquet"))
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.src, "**", "*.txt"), recursive=True))
    print(f"{len(files):,} tệp", flush=True)
    rows = []
    with Pool(a.workers) as p:
        for i, r in enumerate(p.imap_unordered(one, files, chunksize=500), 1):
            if r is not None:
                rows.append(r)
            if i % 10000 == 0:
                print(f"  {i:,}/{len(files):,} | giữ {len(rows):,}", flush=True)
    df = pd.DataFrame(rows).drop_duplicates("accession")
    df.to_parquet(a.out, index=False)
    print(f"giữ {len(df):,} bản ghi | {df.key14.nunique():,} cấu trúc | "
          f"{df.formula.nunique():,} công thức -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
