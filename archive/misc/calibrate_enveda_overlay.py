"""Hiệu chuẩn ngưỡng overlay Enveda bằng phổ train có khoá thật.

Câu hỏi: hạ ngưỡng từ 0,99 xuống 0,95/0,90 được thêm bao nhiêu độ phủ, và mất
bao nhiêu độ chính xác (khớp sang cấu trúc KHÁC)?

Truy vấn lấy trực tiếp từ data/raw/train.parquet (đọc từng row group, không dựng
cache), nên đường đi giống hệt overlay trong notebook và phân bố phổ sát tập ẩn.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.environ.get("CASMI_CODE", "/tmp/v4code"))
from casmi import chem  # noqa: E402
from casmi import spectra as sp  # noqa: E402


COLS = ["inchikey14", "ionization_mode", "adduct", "precursor_mz", "instrument_type",
        "ms2_mzs", "ms2_normalized_intensities"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--evdir", default="artifacts/datasets/enveda180/index")
    ap.add_argument("--n-mol", type=int, default=150)
    ap.add_argument("--max-window", type=int, default=4000)
    ap.add_argument("--rows-per-group", type=int, default=400)
    ap.add_argument("--out", default="/tmp/ev_calib.json")
    ap.add_argument("--ignore-mode", action="store_true")
    a = ap.parse_args()

    emass = np.load(os.path.join(a.evdir, "ev_mass.npy"))
    eoff = np.load(os.path.join(a.evdir, "ev_off.npy"))
    emz = np.load(os.path.join(a.evdir, "ev_mz.npy"))
    eit = np.load(os.path.join(a.evdir, "ev_it.npy"))
    emeta = pd.read_parquet(os.path.join(a.evdir, "ev_meta.parquet"))
    ekey = emeta.key14.values.astype(object)
    emode = emeta["mode"].values.astype(np.int8)
    ekeyset = set(ekey.tolist())
    print(f"[calib] enveda {len(emass):,} pho / {len(ekeyset):,} cau truc", flush=True)

    # thu thập phổ train có cấu trúc nằm trong Enveda
    pf = pq.ParquetFile(a.train)
    ng = pf.metadata.num_row_groups
    buckets = []
    t0 = time.time()
    for rg in range(ng):
        if len(buckets) >= a.n_mol:
            break
        t = pf.read_row_group(rg, columns=COLS)
        d = t.to_pandas()
        hit = d[d.inchikey14.isin(ekeyset)]
        if not len(hit):
            continue
        hit = hit.iloc[np.linspace(0, len(hit) - 1, min(a.rows_per_group, len(hit))).round().astype(int)]
        buckets.append(hit)
        if rg % 10 == 0:
            print(f"[calib] rg {rg}/{ng}: {sum(len(b) for b in buckets)} pho, {time.time()-t0:.0f}s", flush=True)
    if not buckets:
        raise SystemExit("khong tim thay pho train nao co cau truc trong Enveda")
    d = pd.concat(buckets, ignore_index=True)
    d = d[d.inchikey14.isin(ekeyset)]
    # tối đa 1 phổ / cấu trúc, trải đều
    d = d.groupby("inchikey14", sort=False).head(1).reset_index(drop=True)
    d = d.iloc[np.linspace(0, len(d) - 1, min(a.n_mol, len(d))).round().astype(int)]
    print(f"[calib] {len(d)} pho truy van / {d.inchikey14.nunique()} cau truc", flush=True)

    rows = []
    for j, r in d.iterrows():
        truth = str(r.inchikey14)[:14]
        try:
            tgt = float(chem.neutral_mass(np.array([float(r.precursor_mz)]), np.array([str(r.adduct)]))[0])
        except Exception:
            continue
        if not np.isfinite(tgt):
            continue
        mz = np.asarray(r.ms2_mzs, np.float64)
        it = np.asarray(r.ms2_normalized_intensities, np.float64)
        qm, qp = sp.prep_query(mz, it, 0.002, 256, 1.0, True)
        if not len(qm):
            continue
        mode = 1 if str(r.ionization_mode).lower().startswith("pos") else -1
        win = None
        for ppm in (10.0, 50.0):
            tol = tgt * ppm * 1e-6
            lo = int(np.searchsorted(emass, tgt - tol, "left"))
            hi = int(np.searchsorted(emass, tgt + tol, "right"))
            if hi > lo:
                win = (lo, hi, ppm)
                break
        if win is None:
            rows.append(dict(truth=truth, skipped="no_window"))
            continue
        lo, hi, ppm = win
        if hi - lo > a.max_window:
            rows.append(dict(truth=truth, skipped="wide", n_window=int(hi - lo)))
            continue
        sel = np.arange(lo, hi)
        if not a.ignore_mode:
            sel = sel[emode[sel] == mode]
        if not len(sel):
            rows.append(dict(truth=truth, skipped="no_mode"))
            continue
        sc = sp.search(qm, qp, sel, eoff, emz, eit, 0.01, 20.0, 0.002, 256, 1.0, True, 0)
        k = int(np.argmax(sc))
        mk = str(ekey[sel[k]])[:14]
        rows.append(dict(truth=truth, sim=float(sc[k]), match=mk,
                         correct=bool(mk == truth), n_window=int(hi - lo), ppm=ppm))
        if (j + 1) % 25 == 0:
            print(f"[calib] {j+1}/{len(d)} {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame([r for r in rows if "skipped" not in r])
    skip = pd.Series([r.get("skipped") for r in rows if "skipped" in r]).value_counts().to_dict()
    print(f"\n[calib] do duoc {len(df)} pho; bo qua: {skip}")
    print("\n=== COVERAGE / PRECISION THEO NGUONG ===")
    table = []
    for th in (0.60, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99):
        s = df[df.sim >= th]
        n = len(s)
        prec = float(s.correct.mean()) if n else float("nan")
        table.append(dict(th=th, hits=int(n), coverage=round(n / max(1, len(df)), 4),
                          precision=None if n == 0 else round(prec, 4)))
        print(f"  >= {th:.2f}: {n:4d}/{len(df)} ({n/max(1,len(df)):.1%})  "
              f"precision={prec if n else float('nan'):.3f}")
    with open(a.out, "w") as f:
        json.dump(dict(n=int(len(df)), skipped=skip, table=table,
                       rows=df.to_dict(orient="records")), f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
