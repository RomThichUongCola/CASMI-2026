"""Dựng validation set TỪ NGUỒN ĐƯỢC PHÉP: MassBank (và sau này GNPS / MoNA).

Vì sao cần bộ này: mọi thước đo ta có tới nay đều lạc quan vì phân tử đáp án lấy từ
train (Class 1) hoặc chỉ ẩn phổ. Bộ này lấy phổ **thật** từ thư viện công khai ngoài cuộc
thi, giữ lại những cấu trúc **không có trong train.parquet** — đúng tình huống Class 2:
khối lượng và công thức biết, nhưng không có phổ tham chiếu nào.

Được phép dùng theo bảng chính thức (thảo luận 748270): "Newer releases of public datasets
are fine to use and CC BY-SA records are acceptable". **NIST thì KHÔNG** — xem
[[casmi-external-data-rules]]; script này không đọc bất kỳ nguồn NIST nào. MassBank-data
chỉ chứa bản ghi do các phòng thí nghiệm tự nộp, mỗi tệp ghi rõ LICENSE.

Định dạng vào: bản ghi MassBank (một tệp .txt mỗi phổ), các trường
  ACCESSION, CH$SMILES, CH$FORMULA, CH$LINK: INCHIKEY, AC$INSTRUMENT_TYPE,
  AC$MASS_SPECTROMETRY: ION_MODE / MS_TYPE, MS$FOCUSED_ION: PRECURSOR_M/Z / PRECURSOR_TYPE,
  PK$PEAK: rồi các dòng "mz int rel_int".

Dùng:
    uv run python -I scripts/build_validation_external.py --src artifacts/datasets/massbank/repo
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from casmi.chem import ADDUCTS, adduct_delta  # noqa: E402

_ADDUCT_ALIASES = {
    "M+H": "[M+H]+",
    "[M+H]1+": "[M+H]+",
    "[M+H]+": "[M+H]+",
    "M-H": "[M-H]-",
    "[M-H]1-": "[M-H]-",
    "[M-H]-": "[M-H]-",
    "M+NA": "[M+Na]+",
    "[M+NA]+": "[M+Na]+",
    "[M+NA]1+": "[M+Na]+",
    "M+NH4": "[M+NH4]+",
    "[M+NH4]+": "[M+NH4]+",
    "M+K": "[M+K]+",
    "[M+K]+": "[M+K]+",
    "M+FA-H": "[M+FA-H]-",
    "[M+FA-H]-": "[M+FA-H]-",
    "[M+HCOO]-": "[M+HCOO]-",
    "M+HCOO": "[M+HCOO]-",
    "M+CH3COO": "[M+CH3COO]-",
    "[M+CH3COO]-": "[M+CH3COO]-",
    "M+CL": "[M+Cl]-",
    "[M+CL]-": "[M+Cl]-",
    "M+H-H2O": "[M+H-H2O]+",
    "[M+H-H2O]+": "[M+H-H2O]+",
    "M-H2O+H": "[M+H-H2O]+",
}


def canon_adduct(s: str) -> str:
    t = (s or "").strip().upper().replace(" ", "")
    return _ADDUCT_ALIASES.get(t, s.strip())


def parse_record(path: str) -> dict | None:
    """Đọc một bản ghi MassBank. Trả None nếu thiếu trường bắt buộc."""
    rec = {"peaks": []}
    in_peak = False
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if in_peak:
                if line.startswith("PK$") or (line and not line[0].isspace()):
                    in_peak = False
                else:
                    p = line.split()
                    if len(p) >= 2:
                        try:
                            mz = float(p[0])
                            i_abs = float(p[1])
                            inten = float(p[2]) if len(p) >= 3 else i_abs
                        except ValueError:
                            continue
                        if mz > 0 and inten > 0:
                            rec["peaks"].append((mz, inten))
                    continue
            if line.startswith("PK$PEAK"):
                in_peak = True
                continue
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            k, v = k.strip(), v.strip()
            if k == "ACCESSION":
                rec["accession"] = v
            elif k == "CH$SMILES":
                rec["smiles"] = v
            elif k == "CH$FORMULA":
                rec["formula"] = v
            elif k == "AC$INSTRUMENT_TYPE":
                rec["instrument"] = v
            elif k == "LICENSE":
                rec["license"] = v
            elif k == "CH$LINK" and v.upper().startswith("INCHIKEY"):
                rec["inchikey"] = v.split()[-1]
            elif k == "AC$MASS_SPECTROMETRY":
                u = v.upper()
                if u.startswith("ION_MODE"):
                    rec["ion_mode"] = 1 if "POS" in u else (-1 if "NEG" in u else 0)
                elif u.startswith("MS_TYPE"):
                    rec["ms_type"] = v.split()[-1].upper()
            elif k == "MS$FOCUSED_ION":
                if v.upper().startswith("PRECURSOR_M/Z"):
                    try:
                        rec["precursor_mz"] = float(v.split()[-1])
                    except ValueError:
                        pass
                elif v.upper().startswith("PRECURSOR_TYPE"):
                    rec["adduct"] = canon_adduct(v[len("PRECURSOR_TYPE") :].strip())
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src", required=True, help="thư mục gốc chứa bản ghi MassBank (*.txt)"
    )
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--min-peaks", type=int, default=5)
    ap.add_argument("--mass-lo", type=float, default=100.0)
    ap.add_argument("--mass-hi", type=float, default=1000.0)
    ap.add_argument("--out", default="artifacts/validation_external.parquet")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.src, "**", "*.txt"), recursive=True))
    if not files:
        raise SystemExit(f"không thấy bản ghi .txt nào trong {a.src}")
    print(f"{len(files):,} tệp", flush=True)

    rows, n_rec, n_ms2 = [], 0, 0
    for fi, path in enumerate(files):
        rec = parse_record(path)
        n_rec += 1
        if rec is None:
            continue
        if str(rec.get("ms_type", "")).upper() != "MS2":
            continue
        n_ms2 += 1
        ik = str(rec.get("inchikey") or "")
        if len(ik) < 14:
            continue
        pm = rec.get("precursor_mz")
        if pm is None or not np.isfinite(pm) or pm <= 0:
            continue
        peaks = rec.get("peaks") or []
        if len(peaks) < a.min_peaks:
            continue
        mz = np.asarray([p[0] for p in peaks], float)
        it = np.asarray([p[1] for p in peaks], float)
        o = np.argsort(mz)
        rows.append(
            dict(
                source=os.path.basename(os.path.dirname(path)) or "massbank",
                accession=rec.get("accession", ""),
                license=rec.get("license", ""),
                key14=ik[:14],
                smiles=rec.get("smiles", ""),
                formula=rec.get("formula", ""),
                precursor_mz=pm,
                adduct=rec.get("adduct", ""),
                ion_mode=int(rec.get("ion_mode", 0)),
                instrument=rec.get("instrument", ""),
                n_peaks=len(mz),
                ms2_mzs=mz.astype(np.float32),
                ms2_it=it.astype(np.float32),
            )
        )
        if (fi + 1) % 20000 == 0:
            print(
                f"  {fi + 1:,}/{len(files):,} tệp | MS2 {n_ms2:,} | giữ {len(rows):,}",
                flush=True,
            )

    df = pd.DataFrame(rows)
    print(
        f"\n{n_rec:,} bản ghi | MS2 {n_ms2:,} | giữ {len(df):,} có tiền chất + ≥{a.min_peaks} đỉnh"
    )

    delta = {ad: adduct_delta(ad) for ad in ADDUCTS}
    df["neutral_mass"] = df.precursor_mz.astype(float) - df.adduct.map(delta).astype(
        float
    )
    understood = np.isfinite(df.neutral_mass)
    print(
        f"  adduct hiểu được: {int(understood.sum()):,} ({understood.mean():.1%}) "
        f"| adduct lạ nhiều nhất: {df.loc[~understood, 'adduct'].value_counts().head(4).to_dict()}"
    )
    ok = understood & df.neutral_mass.between(a.mass_lo, a.mass_hi)
    print(f"  khối lượng trong [{a.mass_lo:.0f}, {a.mass_hi:.0f}]: {int(ok.sum()):,}")
    df = df[ok].copy()

    import pyarrow.parquet as pq

    pf = pq.ParquetFile(a.train)
    train_keys = set()
    for rg in range(pf.metadata.num_row_groups):
        train_keys.update(
            pf.read_row_group(rg, columns=["inchikey14"])
            .column("inchikey14")
            .to_pylist()
        )
    train_keys = {str(k)[:14] for k in train_keys}
    df["in_train"] = df.key14.isin(train_keys)
    print(
        f"  TRONG train (Class 1): {int(df.in_train.sum()):,} | "
        f"NGOÀI train (Class 2): {int((~df.in_train).sum()):,}"
    )
    df = df[~df.in_train].drop(columns=["in_train"]).copy()
    df = df.drop_duplicates(subset=["accession"])

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    meta = dict(
        files=len(files),
        records=int(n_rec),
        ms2=int(n_ms2),
        kept=int(len(df)),
        unique_structures=int(df.key14.nunique()),
        with_smiles=int(df.smiles.astype(str).str.len().gt(0).sum()),
        licenses=df.license.value_counts().head(5).to_dict(),
        by_instrument=df.instrument.value_counts().head(10).to_dict(),
        by_adduct=df.adduct.value_counts().head(10).to_dict(),
        by_mode=df.ion_mode.value_counts().to_dict(),
        neutral_mass=[float(df.neutral_mass.min()), float(df.neutral_mass.max())],
        n_peaks_median=float(df.n_peaks.median()),
    )
    Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"\n{df.key14.nunique():,} cấu trúc ngoài train | {len(df):,} phổ")
    print("->", a.out)


if __name__ == "__main__":
    main()
