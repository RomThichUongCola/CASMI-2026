"""FCLC offline gate: apply the double-consensus rank-1 swap to the H17-fused val submission, measure precision + paired MRR."""

import json, shutil, sys
from pathlib import Path
import pandas as pd

work = Path("/tmp/k522/h17_gate")
# FCLC runs ON TOP of the H17-fused list (which is what the H17b notebook will have)
shutil.copy(work / "submission_h17.csv", work / "submission_fclc_base.csv")
sys.path.insert(0, "src")
sys.path.insert(0, ".")
from scripts.phase_fclc_overlay import run_phase_fclc

audit = run_phase_fclc(
    work_dir=work,
    sub_csv=work / "submission_fclc_base.csv",
    ice_pkg="/tmp/k522/ice_pkg",
    gl_pkg="/tmp/k522/gl_pkg",
    budget_s=4500.0,
    grace_s=240.0,
)
print(json.dumps(audit, indent=1))
(work / "submission_fclc_base.csv").rename(work / "submission_fclc.csv")
print("saved submission_fclc.csv")
