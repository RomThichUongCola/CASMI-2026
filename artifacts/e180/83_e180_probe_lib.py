"""83: library of Enveda-180 (Zenodo record 20436851, CC BY 4.0) spectra whose structure is NOT in train.parquet, for the
E180 probe overlay (user question 13 Nov: are hidden-test molecules in the public release, outside train?).

What: streams enveda-180.jsonl.gz of both Zenodo versions (May and July 2026); train structures = the 277,566 inchikey14 of the identity-folds structure table
(every train.parquet structure); keeps rows with another inchikey14 and >= 3 peaks; positive-mode m/z minus one electron
mass (0.000548 Da), as the host applied to the hidden test; intensities max-normalised.
Output: /home/user/e180/out/e180_not_in_train.parquet (ik14, smiles, adduct, mode, precursor_mz, mzs, intensities) +
report.json. Usage: python 83_e180_probe_lib.py
"""
import gzip, json, os
import numpy as np, pandas as pd
SRCS, OUT = ['/home/user/e180/enveda-180.jsonl.gz', '/home/user/e180/enveda-180-v2.jsonl.gz'], '/home/user/e180/out'   # records 20436851 (May) + 21346580 (Jul)
os.makedirs(OUT, exist_ok=True)
train = set(pd.read_parquet('/home/user/benchdata/folds/structure_splits.parquet', columns=['inchikey14']).inchikey14)
rows, n, keys, seen = [], 0, {}, set()
for line in (l for src in SRCS if os.path.exists(src) for l in gzip.open(src, 'rt')):
    if True:
        n += 1; r = json.loads(line); ik = (r.get('inchikey') or '')[:14]
        if n == 1:
            print('fields', sorted(r)[:40], flush=True)
        if not ik or ik in train:
            continue
        try:
            mz = np.array([float(x) for x in r['mzs']]); it = np.array([float(x) for x in r['intensities']])
        except Exception:
            continue
        if len(mz) < 3 or it.max() <= 0:
            continue
        sig = (ik, r.get('adduct'), r.get('pepmass'), len(mz))
        if sig in seen:
            continue
        seen.add(sig)
        pos = 'Positive' in str(r.get('ionmode', ''))
        sh = 0.000548 if pos else 0.0; o = np.argsort(mz)
        rows.append(dict(ik14=ik, smiles=r.get('smiles'), adduct=r.get('adduct'), mode='positive' if pos else 'negative',
                         precursor_mz=round(float(r['pepmass']) - sh, 4), mzs=np.round(mz[o] - sh, 4), intensities=it[o] / it.max()))
        keys[ik] = 1
        if n % 200000 == 0:
            print(n, 'read', len(rows), 'kept', flush=True)
df = pd.DataFrame(rows); df.to_parquet(f'{OUT}/e180_not_in_train.parquet', index=False)
rep = dict(read=n, kept_spectra=len(df), structures=len(keys), adducts=df.adduct.value_counts().head(12).to_dict(),
           source='Zenodo 20436851 (md5 a405415d649e5b62ba64beede7f483c9) + 21346580 (md5 87405d690cb99f462c24e6bd38809248) enveda-180.jsonl.gz, duplicate spectra dropped')
json.dump(rep, open(f'{OUT}/report.json', 'w'), indent=1); print(json.dumps(rep, indent=1))
