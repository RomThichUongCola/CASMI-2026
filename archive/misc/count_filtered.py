"""Đếm nhanh số dòng qua bộ lọc, chưa đụng tới cột đỉnh phổ."""
import sys, time
sys.path.insert(0, "src")
from casmi.data import load_meta
import pandas as pd

t0 = time.time()
df = load_meta()
print(f"  thời gian: {time.time()-t0:.1f}s, bộ nhớ: {df.memory_usage(deep=True).sum()/1e9:.2f} GB")
print()
print("=== cấu trúc unique ===")
print("inchikey14:", df.inchikey14.nunique(), "| smiles:", df.normalized_smiles.nunique())
print()
print("=== adduct (đã lọc) ===")
print(df.adduct.value_counts().to_string())
print()
print("=== ingest_lib (đã lọc) ===")
print(df.ingest_lib.value_counts().to_string())
print()
print("=== timsTOF ===")
print("số phổ timsTOF:", (df.instrument_type == "timsTOF").sum())
print("số cấu trúc trong timsTOF:", df.loc[df.instrument_type == "timsTOF", "inchikey14"].nunique())
