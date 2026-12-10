"""Xuất tập val của bộ sinh ra định dạng proxy, để đo coverage TRONG MIỀN.

Vì sao cần
----------
"coverage@N = 0 trên Class 3" có hai cách giải thích rất khác nhau:
  (a) mô hình/kiến trúc/dữ liệu không đủ để sinh đúng cấu trúc — hỏng ở gốc;
  (b) mô hình sinh được, nhưng miền Class 3 nằm ngoài phân phối huấn luyện.

Đo coverage trên chính tập val (model chưa từng thấy) tách được hai khả năng này. Nếu
trong miền cũng bằng 0 thì không phải chuyện transfer; nếu trong miền cao mà Class 3 bằng 0
thì vấn đề là miền, và hướng chữa là dữ liệu/điều kiện hoá, không phải kiến trúc.

Tái tạo ĐÚNG tập val của `train_gen_bf16.py`: val là 5% khoá có sha256("{seed}:{key}")
nhỏ nhất trên toàn bộ khoá SAU lọc (smiles dài <= maxlen-2, key khác rỗng).
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

ROOT = Path(__file__).resolve().parents[1]
RDLogger.DisableLog("rdApp.*")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=ROOT / "artifacts/gen_train_150k.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts/gen_val_proxy.parquet")
    ap.add_argument("--rows", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--maxlen", type=int, default=320)
    ap.add_argument("--exclude", type=Path, default=None,
                    help="parquet có cột key14; loại mọi khoá trùng")
    args = ap.parse_args()

    frame = pd.read_parquet(args.train)
    frame = frame[frame["smiles"].astype(str).str.len().le(args.maxlen - 2)]
    frame = frame[frame["key"].astype(str).ne("")]
    frame = frame.reset_index(drop=True)

    keys = frame["key"].astype(str).tolist()
    ordered = sorted(keys, key=lambda k: hashlib.sha256(f"{args.seed}:{k}".encode()).hexdigest())
    n_val = max(2, int(len(ordered) * args.val_fraction))
    n_val = min(n_val, len(ordered) - 1)
    val_keys = set(ordered[:n_val])
    val = frame[frame["key"].astype(str).isin(val_keys)].reset_index(drop=True)
    print(f"val rows tái tạo: {len(val):,} / {len(frame):,}")

    rng = np.random.default_rng(args.seed)
    if args.rows and len(val) > args.rows:
        pick = np.sort(rng.choice(len(val), size=args.rows, replace=False))
        val = val.iloc[pick].reset_index(drop=True)

    if args.exclude:
        excl = pd.read_parquet(args.exclude)
        if "key14" in excl:
            exclude_keys = set(excl["key14"].astype(str))
            keep = []
            for smiles in val["smiles"].astype(str):
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    keep.append(False)
                    continue
                key = Chem.MolToInchiKey(mol)
                keep.append((key[:14] if key else "") not in exclude_keys)
            val = val[np.asarray(keep)].reset_index(drop=True)
            print(f"sau khi loại khoá trùng: {len(val)}")

    rows = []
    for row in val.itertuples(index=False):
        mol = Chem.MolFromSmiles(str(row.smiles))
        if mol is None:
            continue
        formula = rdMolDescriptors.CalcMolFormula(mol)
        key = Chem.MolToInchiKey(mol)
        mz = np.asarray(getattr(row, "mz"), float)
        it = np.asarray(getattr(row, "intensity"), float)
        order = np.argsort(-it)
        rows.append(dict(
            source="gen_train_val",
            accession=str(row.key),
            license="internal",
            key14=(key[:14] if key else ""),
            smiles=str(row.smiles),
            formula=formula,
            precursor_mz=float(row.precursor_mz),
            adduct=str(getattr(row, "adduct", "")) or "",
            ion_mode="",
            instrument=str(getattr(row, "instrument", "Other")),
            n_peaks=int(len(mz)),
            ms2_mzs=mz[order].tolist(),
            ms2_it=it[order].tolist(),
            neutral_mass=float(getattr(row, "neutral_mass", 0.0)),
        ))
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    print(f"-> {args.out}  {out.shape}")
    print(out[["key14", "formula", "instrument", "adduct"]].head(5).to_string())


if __name__ == "__main__":
    main()
