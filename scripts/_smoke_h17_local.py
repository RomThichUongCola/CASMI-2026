"""Offline smoke test of scripts/phase_h17_overlay.py with real ICE/GL packages."""
import sys, json, shutil
from pathlib import Path
import pandas as pd

sys.path.insert(0, '/var/home/nguyenhuucong/ExtendStorage/PycharmProjects/CASMI-2026/src')
sys.path.insert(0, '/var/home/nguyenhuucong/ExtendStorage/PycharmProjects/CASMI-2026')

work = Path('/tmp/k522/h17_smoke')
work.mkdir(exist_ok=True)
# submission: use baseline_submission.csv (12 real mols from 0.521 commit)
shutil.copy('/tmp/k522/koz521_out/baseline_submission.csv', work / 'submission.csv')
sub = pd.read_csv(work / 'submission.csv', dtype=str, keep_default_na=False)
print('sub rows:', len(sub))
# test.parquet: competition visible file — where? Use /tmp/k522/koz521_out? Not present. Find local data
import glob
tp = None
for p in ['/tmp/k522/koz521_out/test.parquet', 'data/raw/test.parquet']:
    if Path(p).is_file():
        tp = p; break
print('test parquet:', tp)
if tp is None:
    raise SystemExit('NEED_TEST_PARQUET')
shutil.copy(tp, work / 'test.parquet')

from scripts.phase_h17_overlay import run_phase_h17_overlay
audit = run_phase_h17_overlay(
    work_dir=work,
    test_parquet=work / 'test.parquet',
    sub_csv=work / 'submission.csv',
    ice_pkg='/tmp/k522/ice_pkg',
    gl_pkg='/tmp/k522/gl_pkg',
    budget_s=300.0,
    grace_s=60.0,
)
print(json.dumps(audit, indent=1))
