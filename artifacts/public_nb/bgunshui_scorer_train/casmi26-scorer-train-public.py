# casmi26-scorer-train-v1: train our own spectrum->structure scorer with the public kit.
# Differences vs the shipped recipe (one-dimensional experiment): longer schedule
# (epochs 40 instead of 16, time budgets 4h+4h so they never bind) and a new output dir.
# Everything else is the kit's own config verbatim; the only source edit is the shipped
# prepare.py alias fix (normalized_smiles), exactly as the public reproduction needs.
import json, os, sys, time, hashlib, shutil, subprocess, threading
from pathlib import Path

T0 = time.time()


def log(*a):
    print(*a, flush=True)


def heartbeat():
    while True:
        time.sleep(60)
        log(f'HEARTBEAT {round(time.time() - T0)}s')


threading.Thread(target=heartbeat, daemon=True).start()

import numpy, pandas, pyarrow, torch  # noqa: E402
_gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'
log('ENV python', sys.version.split()[0], '| torch', torch.__version__, '| cuda', _gpu)

try:
    from rdkit import rdBase
except ImportError:
    _wh = sorted(Path('/kaggle/input').rglob('rdkit-*.whl'))
    assert _wh, 'rdkit wheel dataset not attached'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links',
                    str(_wh[0].parent), 'rdkit==2026.03.3'], check=True)
    from rdkit import rdBase
assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion
log('rdkit', rdBase.rdkitVersion)

# ---- locate the public training kit
_hits = sorted(Path('/kaggle/input').rglob('casmi_spectrum_model_v1/train.py'))
assert len(_hits) == 1, _hits
kit_dir = _hits[0].parent
log('KIT_DIR', kit_dir)
stage = Path('/kaggle/working/kit_staged')
shutil.copytree(kit_dir, stage, dirs_exist_ok=True)
prep = stage / 'prepare.py'
src = prep.read_text()
OLD = "'smiles':['smiles','canonical_smiles']"
NEW = "'smiles':['smiles','canonical_smiles','normalized_smiles']"
if OLD in src:
    prep.write_text(src.replace(OLD, NEW))
    log('KIT_DELTA applied: normalized_smiles alias')
sys.path.insert(0, str(stage))
import prepare, train  # noqa: E402

cfg = json.loads((kit_dir / 'config.json').read_text())
_comp = sorted(Path('/kaggle/input').rglob('train.parquet'))
assert len(_comp) == 1, _comp
cfg['train_path'] = str(_comp[0])
cfg['work'] = '/kaggle/working/casmi_training_cache_ours_v2'
cfg['output'] = '/kaggle/working/casmi_spectrum_model_ours_v2'
cfg['epochs'] = 80
cfg['holdout_hours'] = 5.0
cfg['refit_hours'] = 6.0
cfg['external_paths'] = []
log('CFG', json.dumps({k: cfg[k] for k in ('seed', 'epochs', 'batch_size', 'steps_per_epoch',
                                           'holdout_hours', 'refit_hours', 'width', 'layers', 'heads')}))
log('TRAIN_PATH', cfg['train_path'])

audit = prepare.prepare(cfg)
log('PREP_AUDIT', json.dumps(audit)[:800])
work, out = Path(cfg['work']), Path(cfg['output'])
out.mkdir(parents=True, exist_ok=True)
shutil.copy2(work / 'data_audit.json', out / 'data_audit.json')
log('PREP_DONE', round(time.time() - T0, 1), 's')

result = train.run(cfg)
log('TRAIN_RESULT', json.dumps(result))
(out / 'training_result.json').write_text(json.dumps(result, indent=2))
shutil.copy2(kit_dir / 'config.json', out / 'config_used.json')
# keep the kernel output small: model bundle only
for name in ('model.py', 'features.py'):
    shutil.copy2(kit_dir / name, out / name)
for p in sorted(out.iterdir()):
    log('ARTIFACT', p.name, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()[:16])
shutil.rmtree(work, ignore_errors=True)
log('WORK_CACHE_REMOVED')
log(f'SCORER_OURS_V2_DONE {round(time.time() - T0, 1)}s')
