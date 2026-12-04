"""Prep the H17 offline gate inputs: base submission (from stage cache) + a test-format spectra parquet for 250 val mids."""
import shutil, tarfile
from pathlib import Path
import pandas as pd

work = Path('/tmp/k522/h17_gate')
work.mkdir(exist_ok=True, parents=True)

# 1. base submission from stage cache (already extracted earlier)
base = Path('/tmp/k522/h17_gate/stage_cache_502525_clean/submission.csv')
if not base.is_file():
    tar = tarfile.open('artifacts/offline_pipeline_val_50_25_25_clean/stage_cache_502525_clean.tar.gz')
    member = next(n for n in tar.getnames() if n.endswith('submission.csv') and n.count('/') == 1)
    tar.extract(member, path=work)
    base = work / member
shutil.copy(base, work / 'submission.csv')

gt = pd.read_parquet('artifacts/offline_pipeline_val_50_25_25_clean/ground_truth.parquet')
gt['ik14'] = gt.inchikey14.astype(str).str[:14]
spec = pd.read_parquet('artifacts/true_zero_leak_c3_val/true_c3_val_spectra.parquet')
spec['ik14'] = spec.inchikey14.astype(str).str[:14]

iks = set(spec.ik14)
covered = gt[gt.ik14.isin(iks)]
print('covered mols:', len(covered), covered.class_label.value_counts().to_dict())

mid_by_ik = dict(zip(covered.ik14, covered.molecule_id))
spec = spec[spec.ik14.isin(mid_by_ik)].copy()
spec['molecule_id'] = spec.ik14.map(mid_by_ik)
# add the instrument/ce columns build_ice_input reads (may be absent -> None is fine)
for col in ['instrument_type', 'collision_energy_ev', 'collision_energy_orig', 'collision_energy_orig_units']:
    if col not in spec.columns:
        spec[col] = None
spec = spec[['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct', 'ionization_mode', 'instrument_type', 'collision_energy_ev', 'collision_energy_orig', 'collision_energy_orig_units']]
spec.to_parquet(work / 'test_val.parquet')
print('spectra rows:', len(spec), 'mols:', spec.molecule_id.nunique())

# restrict submission to covered mids? No — keep 400 lists; overlay only touches mids with spectra.
sub = pd.read_csv(work / 'submission.csv', dtype=str, keep_default_na=False)
assert sub.molecule_id.isin(mid_by_ik.values()).sum() == len(covered)
print('base submission aligned.')
