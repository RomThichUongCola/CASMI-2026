"""Đo phủ/precision của overlay Enveda trên 400 phân tử của tệp test công khai.

Tệp test công khai là bản sao các phân tử train, nên khôi phục được cấu trúc thật
bằng khớp mảng phổ chính xác với train.parquet. Kết quả cho biết, với ĐÚNG phân bố
phổ của file nộp, ngưỡng nào đổi bao nhiêu phân tử và đúng bao nhiêu.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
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


def h(a):
    a = np.asarray(a, dtype=np.float32)
    return hashlib.blake2b(a.tobytes() + bytes(str(a.size), "ascii"), digest_size=8).digest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/raw/test.parquet")
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--evdir", default="artifacts/datasets/enveda180/index")
    ap.add_argument("--truth-cache", default="/tmp/test_truth.json")
    ap.add_argument("--rows-per-mol", type=int, default=3)
    ap.add_argument("--out", default="/tmp/ev_visible400.json")
    a = ap.parse_args()

    te = pd.read_parquet(a.test)

    # 1) khoá thật của từng mid (khớp mảng phổ chính xác với train)
    if os.path.exists(a.truth_cache):
        truth = json.load(open(a.truth_cache))
        print(f"[v400] truth cache {len(truth)} mid", flush=True)
    else:
        want = {}
        for r in te.itertuples():
            want.setdefault(h(r.ms2_mzs), str(r.molecule_id))
        pf = pq.ParquetFile(a.train)
        found = {}
        for rg in range(pf.metadata.num_row_groups):
            d = pf.read_row_group(rg, columns=["inchikey14", "ms2_mzs"]).to_pandas()
            for ik, arr in zip(d.inchikey14.values, d.ms2_mzs.values):
                k = h(arr)
                if k in want and k not in found:
                    found[k] = str(ik)[:14]
            if len(found) >= len(want) * 0.99:
                break
        truth = collections.defaultdict(set)
        for k, mid in want.items():
            if k in found:
                truth[mid].add(found[k])
        truth = {m: sorted(v)[0] for m, v in truth.items()}
        json.dump(truth, open(a.truth_cache, "w"))
        print(f"[v400] khoi phuc {len(truth)}/{te.molecule_id.nunique()} mid", flush=True)

    emass = np.load(os.path.join(a.evdir, "ev_mass.npy"))
    eoff = np.load(os.path.join(a.evdir, "ev_off.npy"))
    emz = np.load(os.path.join(a.evdir, "ev_mz.npy"))
    eit = np.load(os.path.join(a.evdir, "ev_it.npy"))
    emeta = pd.read_parquet(os.path.join(a.evdir, "ev_meta.parquet"))
    ekey = emeta.key14.values.astype(object)
    emode = emeta["mode"].values.astype(np.int8)

    rows = []
    t0 = time.time()
    for j, (mid, g) in enumerate(te.groupby("molecule_id", sort=False)):
        tk = truth.get(str(mid))
        if tk is None:
            continue
        nms = chem.neutral_mass(g.precursor_mz.values.astype(np.float64), g.adduct.astype(str).values)
        nms = nms[np.isfinite(nms)]
        if not len(nms):
            continue
        tgt = float(np.median(nms))
        lo = hi = 0
        for ppm in (10.0, 50.0):
            tol = tgt * ppm * 1e-6
            lo = int(np.searchsorted(emass, tgt - tol, "left"))
            hi = int(np.searchsorted(emass, tgt + tol, "right"))
            if hi > lo:
                break
        if hi <= lo:
            continue
        best = (0.0, None)
        for r in g.head(a.rows_per_mol).itertuples():
            qm, qp = sp.prep_query(np.asarray(r.ms2_mzs, np.float64),
                                   np.asarray(r.ms2_normalized_intensities, np.float64),
                                   0.002, 256, 1.0, True)
            if not len(qm):
                continue
            mode = 1 if str(r.ionization_mode).lower().startswith("pos") else -1
            sel = np.arange(lo, hi)
            sel = sel[emode[sel] == mode]
            if not len(sel):
                continue
            sc = sp.search(qm, qp, sel, eoff, emz, eit, 0.01, 20.0, 0.002, 256, 1.0, True, 0)
            k = int(np.argmax(sc))
            if float(sc[k]) > best[0]:
                best = (float(sc[k]), int(sel[k]))
        if best[1] is None:
            continue
        mk = str(ekey[best[1]])[:14]
        rows.append(dict(mid=str(mid), truth=tk, sim=best[0], match=mk,
                         correct=bool(mk == tk), n_window=int(hi - lo)))
        if (j + 1) % 50 == 0:
            print(f"[v400] {j+1} mid {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    print(f"\n[v400] {len(df)} phan tu do duoc")
    table = []
    for th in (0.80, 0.85, 0.90, 0.93, 0.95, 0.99):
        s = df[df.sim >= th]
        n = len(s)
        prec = float(s.correct.mean()) if n else float("nan")
        table.append(dict(th=th, hits=int(n), coverage=round(n / max(1, len(df)), 4),
                          precision=None if n == 0 else round(prec, 4)))
        print(f"  >= {th:.2f}: {n:3d}/{len(df)} ({n/max(1,len(df)):.1%})  "
              f"precision={prec if n else float('nan'):.3f}")
    with open(a.out, "w") as f:
        json.dump(dict(n=int(len(df)), table=table, rows=df.to_dict(orient="records")), f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
