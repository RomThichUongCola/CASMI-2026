"""Tiền xử lý Enveda-180 filtered thành index phổ gọn cho overlay Class-3.

Đầu vào : enveda-180-filtered.parquet (1.175.202 phổ, 184.088 cấu trúc, CC-BY-4.0)
Đầu ra  : ev_mass.npy, ev_off.npy, ev_mz.npy, ev_it.npy, ev_meta.parquet
          (mỗi dòng = một phổ; khối lượng cấu trúc lấy từ công thức, không phụ thuộc adduct)
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.environ.get("CASMI_CODE", "/tmp/v4code"))
from casmi import chem  # noqa: E402


def clean(mz, it, max_peaks=128, floor=0.01):
    mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
    if len(mz) == 0:
        return None
    mx = it.max()
    if not np.isfinite(mx) or mx <= 0:
        return None
    keep = it >= floor * mx
    mz, it = mz[keep], it[keep]
    if len(mz) < 3:
        return None
    if len(mz) > max_peaks:
        o = np.argsort(it)[-max_peaks:]
        mz, it = mz[o], it[o]
    o = np.argsort(mz)
    mz, it = mz[o], it[o]
    return mz.astype(np.float32), (it / mx).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    pf = pq.ParquetFile(a.parquet)
    cols = ["inchikey", "smiles", "formula", "adduct", "pepmass", "ionmode", "mzs", "intensities"]
    offs = [0]; mzs = []; its = []; meta = []
    t0 = time.time(); n = 0
    for rg in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(rg, columns=cols)
        ik = t.column("inchikey").to_pylist()
        sm = t.column("smiles").to_pylist()
        fo = t.column("formula").to_pylist()
        ad = t.column("adduct").to_pylist()
        pm = t.column("pepmass").to_pylist()
        im = t.column("ionmode").to_pylist()
        MZ = t.column("mzs").to_pylist()
        IT = t.column("intensities").to_pylist()
        for j in range(len(ik)):
            if a.limit and n >= a.limit:
                break
            fm = chem.parse_formula(fo[j])
            mass = chem.formula_mass(fm) if fm else np.nan
            if not np.isfinite(mass):
                try:
                    mass = float(chem.neutral_mass(float(pm[j]), ad[j]))
                except Exception:
                    mass = np.nan
            if not np.isfinite(mass):
                continue
            try:
                mz = [float(x) for x in MZ[j]]
                it = [float(x) for x in IT[j]]
            except Exception:
                continue
            c = clean(mz, it)
            if c is None:
                continue
            mzs.append(c[0]); its.append(c[1]); offs.append(offs[-1] + len(c[0]))
            meta.append((str(ik[j])[:14], sm[j], float(mass), ad[j],
                         -1 if str(im[j]).lower().startswith("esi negative") or "negative" in str(im[j]).lower() else 1))
            n += 1
        print(f"[ev] rg {rg}: {n} spectra, {time.time()-t0:.0f}s", flush=True)
        if a.limit and n >= a.limit:
            break

    mz = np.concatenate(mzs).astype(np.float32)
    it = np.concatenate(its).astype(np.float32)
    df = pd.DataFrame(meta, columns=["key14", "smiles", "mass", "adduct", "mode"])
    order = np.argsort(df.mass.values, kind="mergesort")
    df = df.iloc[order].reset_index(drop=True)
    off = np.asarray(offs, np.int64)
    # sắp lại offset theo thứ tự mass
    new_off = np.zeros_like(off)
    parts_mz = []; parts_it = []
    for new_i, old_i in enumerate(order):
        parts_mz.append(mz[off[old_i]:off[old_i + 1]])
        parts_it.append(it[off[old_i]:off[old_i + 1]])
        new_off[new_i + 1] = new_off[new_i] + (off[old_i + 1] - off[old_i])
    np.save(os.path.join(a.out, "ev_mass.npy"), df.mass.values.astype(np.float64))
    np.save(os.path.join(a.out, "ev_off.npy"), new_off)
    np.save(os.path.join(a.out, "ev_mz.npy"), np.concatenate(parts_mz) if parts_mz else np.zeros(0, np.float32))
    np.save(os.path.join(a.out, "ev_it.npy"), np.concatenate(parts_it) if parts_it else np.zeros(0, np.float32))
    df.to_parquet(os.path.join(a.out, "ev_meta.parquet"), index=False)
    print("done", len(df), "spectra", df.key14.nunique(), "structures", f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
