"""FCLC gate scoring: swap precision + paired MRR@25 delta vs the H17-fused base."""
import json, sys
from pathlib import Path
import pandas as pd
import numpy as np

work = Path('/tmp/k522/h17_gate')
sys.path.insert(0, 'src'); sys.path.insert(0, '.')
from rdkit import Chem
from rdkit.Chem import inchi

gt = pd.read_parquet('artifacts/offline_pipeline_val_50_25_25_clean/ground_truth.parquet')
gt['ik14'] = gt.inchikey14.astype(str).str[:14]
truth = dict(zip(gt.molecule_id, gt.ik14))

def key14(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    try:
        k = inchi.MolToInchiKey(m)
        return k[:14] if k else None
    except Exception:
        return None

def mrr25(keys, t):
    for i, k in enumerate(keys[:25]):
        if k and k == t: return 1.0 / (i + 1)
    return 0.0

def toplist(s):
    return [k for k in (key14(x) for x in str(s).split(';') if x)]

base = pd.read_csv(work / 'submission_h17.csv', dtype=str, keep_default_na=False)
fclc = pd.read_csv(work / 'submission_fclc.csv', dtype=str, keep_default_na=False)
m = base.merge(fclc, on='molecule_id', suffixes=('_b', '_n'))
rows, swaps_true, swaps_false = [], 0, 0
for _, r in m.iterrows():
    t = truth.get(r.molecule_id)
    lb, ln = toplist(r.smiles_b), toplist(r.smiles_n)
    if lb[0] != ln[0]:
        # a rank-1 swap occurred: did it help?
        new_better = mrr25(ln, t) > mrr25(lb, t)
        rows.append((r.molecule_id, 'SWAP', int(new_better), mrr25(lb, t), mrr25(ln, t)))
        swaps_true += int(new_better); swaps_false += int(not new_better)
    else:
        rows.append((r.molecule_id, 'KEEP', 0, mrr25(lb, t), mrr25(ln, t)))
df = pd.DataFrame(rows, columns=['mid', 'ev', 'helped', 'base_mrr', 'fclc_mrr'])
sw = df[df.ev == 'SWAP']
print(f'swaps: {len(sw)} | helped: {swaps_true} | hurt: {swaps_false} | precision: {swaps_true/max(1,len(sw)):.3f}')
print(f'overall MRR: base {df.base_mrr.mean():.5f} -> fclc {df.fclc_mrr.mean():.5f} (delta {df.fclc_mrr.mean()-df.base_mrr.mean():+.5f})')
if len(sw):
    rng = np.random.default_rng(0)
    delta = (df.fclc_mrr - df.base_mrr).values
    boots = [rng.choice(delta, len(delta), replace=True).mean() for _ in range(20000)]
    print('95%% CI: [%+.5f, %+.5f]' % (np.percentile(boots, 2.5), np.percentile(boots, 97.5)))
    print('P(better) = %.4f' % (np.mean(np.array(boots) > 0)))
# per-class
for cls, g in df.groupby(df.mid.map(truth).map(gt.set_index('molecule_id').class_label)):
    d = (g.fclc_mrr - g.base_mrr).mean()
    print(f'{cls}: delta {d:+.5f}')
