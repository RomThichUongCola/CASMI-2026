"""H17 gate run: apply the ICEGL fusion to the val base submission, measure paired MRR@25 delta."""

import json, shutil, sys
from pathlib import Path
import pandas as pd

work = Path("/tmp/k522/h17_gate")
sys.path.insert(0, "src")
sys.path.insert(0, ".")
from scripts.phase_h17_overlay import run_phase_h17_overlay

audit = run_phase_h17_overlay(
    work_dir=work,
    test_parquet=work / "test_val.parquet",
    sub_csv=work / "submission.csv",
    ice_pkg="/tmp/k522/ice_pkg",
    gl_pkg="/tmp/k522/gl_pkg",
    budget_s=4500.0,
    grace_s=240.0,
)
print(json.dumps(audit, indent=1))
(work / "submission.csv").rename(work / "submission_h17.csv")
print("saved submission_h17.csv")
