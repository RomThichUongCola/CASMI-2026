"""Paired MRR@25 delta: base vs H17 fusion on the clean-val subset with truth."""
import json, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, 'src'); sys.path.insert(0, '.')
from casmi.metrics import mrr_at_k  # existing repo metric? verify name below

work = Path('/tmp/k522/h17_gate')
gt = pd.read_parquet('artifacts/offline_pipeline_val_50_25_25_clean/ground_truth.parquet')
gt['ik14'] = gt.inchikey14.astype(str).str[:14]
truth = dict(zip(gt.molecule_id, gt.ik14))

def key14(smi):
    from rdkit import Chem
    from rdkit.Chem import inchi
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    try:
        k = inchi.MolToInchiKey(m)
        return k[:14] if k else None
    except Exception:
        return None

def mrr25(keys, truth_ik):
    for i, k in enumerate(keys[:25]):
        if k and k == truth_ik:
            return 1.0 / (i + 1)
    return 0.0

base = pd.read_csv(work / 'stage_cache_502525_clean/submission.csv', dtype=str, keep_default_na=False)
h17 = pd.read_csv(work / 'submission_h17.csv', dtype=str, keep_default_na=False)
m = base.merge(h17, on='molecule_id', suffixes=('_b', '_n'))
rows = []
for _, r in m.iterrows():
    t = truth.get(r.molecule_id)
    if t is None: continue
    kb = [key14(s) for s in r.smiles_b.split(';')]
    kn = [key14(s) for s in r.smiles_n.split(';')]
    rows.append((r.molecule_id, gt.set_index('molecule_id').loc[r.molecule_id, 'class_label'], mrr25(kb, t), mrr25(kn, t)))
df = pd.DataFrame(rows, columns=['mid', 'cls', 'base', 'h17'])
print('n =', len(df))
print('overall: base %.5f h17 %.5f delta %+.5f' % (df.base.mean(), df.h17.mean(), (df.h17 - df.base).mean()))
for cls, g in df.groupby('cls'):
    print('%s: n=%d base %.5f h17 %.5f delta %+.5f' % (cls, len(g), g.base.mean(), g.h17.mean(), (g.h17 - g.base).mean()))
# bootstrap CI on paired delta
import numpy as np
rng = np.random.default_rng(0)
delta = (df.h17 - df.base).values
boots = [rng.choice(delta, len(delta), replace=True).mean() for _ in range(20000)]
print('95%% CI: [%+.5f, %+.5f]' % (np.percentile(boots, 2.5), np.percentile(boots, 97.5)))
print('P(better) = %.4f' % (np.mean(np.array(boots) > 0)))
