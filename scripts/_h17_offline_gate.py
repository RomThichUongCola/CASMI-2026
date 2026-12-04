"""H17 offline gate: paired MRR@25 delta of the ICEGL fusion + AN2 insert on the clean-val 400."""
import json, sys, tarfile, shutil
from pathlib import Path
import pandas as pd

work = Path('/tmp/k522/h17_gate')
work.mkdir(exist_ok=True, parents=True)
val_dir = Path('artifacts/offline_pipeline_val_50_25_25_clean')

# 1. extract stage cache submission (the H13-era base list)
tar = tarfile.open(val_dir / 'stage_cache_502525_clean.tar.gz')
member = next(n for n in tar.getnames() if n.endswith('submission.csv') and n.count('/') == 1)
tar.extract(member, path=work)
base_sub = work / member
shutil.copy(base_sub, work / 'submission.csv')
print('base submission:', member, len(pd.read_csv(base_sub)))

gt = pd.read_parquet(val_dir / 'ground_truth.parquet')
print('truth:', len(gt))
print('classes:', gt.class_label.value_counts().to_dict())
