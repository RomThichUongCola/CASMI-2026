import sys, shutil, json
from pathlib import Path
import pandas as pd

work = Path("/tmp/k522/h17_smoke")
shutil.copy("/tmp/k522/koz521_out/baseline_submission.csv", work / "submission.csv")
shutil.copy("data/raw/test.parquet", work / "test.parquet")
sys.path.insert(0, "src")
sys.path.insert(0, ".")
from scripts.phase_h17_overlay import run_phase_h17_overlay

audit = run_phase_h17_overlay(
    work_dir=work,
    test_parquet=work / "test.parquet",
    sub_csv=work / "submission.csv",
    ice_pkg="/tmp/k522/ice_pkg",
    gl_pkg="/tmp/k522/gl_pkg",
    budget_s=900.0,
    grace_s=120.0,
)
print(json.dumps(audit, indent=1))
