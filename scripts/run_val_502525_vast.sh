#!/usr/bin/env bash
set -euo pipefail

mkdir -p /kaggle/input/casmi26-offline-pipeline-val /kaggle/input/enveda-CASMI26-molecule-id-mass-spectra /kaggle/working /workspace/stage_cache_502525
mkdir -p /root/.kaggle
chmod 600 /root/.kaggle/kaggle.json

echo "[setup] Installing python deps..."
pip install -q kaggle papermill nbconvert ipykernel pyarrow pandas numpy scipy scikit-learn lightgbm xgboost catboost rdkit tqdm matplotlib seaborn joblib

echo "[setup] Downloading competition train.parquet..."
kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -f train.parquet -p /kaggle/input/enveda-CASMI26-molecule-id-mass-spectra
if [ -f /kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/train.parquet.zip ]; then
  unzip -o -q /kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/train.parquet.zip -d /kaggle/input/enveda-CASMI26-molecule-id-mass-spectra
  rm -f /kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/train.parquet.zip
fi

echo "[setup] Downloading 16 Kaggle datasets in parallel (4 workers, unzip & delete zip)..."
DATASETS=(
  "samartalwar/casmi-2026-spectral-library-massbankharmonized"
  "sanpier/casmi-spectrum-model-v1"
  "taeyangg4/casmi26-extlib-gnps-full"
  "dmitriigluzdov/casmi26-fold-safe-fpnet"
  "taeyangg4/casmi26-fr3to25-clean"
  "dmitriigluzdov/casmi26-natural-product-knowledge-table"
  "dmitriigluzdov/casmi26-natural-product-panel-benchmark"
  "dmitriigluzdov/casmi26-pubchem-popularity-prior"
  "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets"
  "bgunshui/casmi26-scorer-v2-model"
  "ishankarnick/casmi-scorer-x1full"
  "ishankarnick/casmi26-vt0"
  "ishankarnick/casmi26-vtlp"
  "ishankarnick/casmi26-vtpid"
  "sanpier/catalogue-experiment-saner"
  "metric/rdkit-2026-3-3-wheel"
)

dl_ds() {
  local slug="$1"
  local name="${slug#*/}"
  local dst="/kaggle/input/${name}"
  if [ -d "$dst" ] && [ "$(ls -A "$dst" 2>/dev/null | wc -l)" -gt 0 ]; then
    echo "[dl] skip existing $name"
    return 0
  fi
  mkdir -p "$dst"
  echo "[dl] start $slug -> $dst"
  kaggle datasets download -d "$slug" -p "$dst" --unzip -q
  echo "[dl] done  $name"
}
export -f dl_ds

printf "%s\n" "${DATASETS[@]}" | xargs -P 4 -I {} bash -c 'dl_ds "$@"' _ {}

echo "[setup] Downloading kernel output popwenman/casmi26-scorer-train-v80..."
mkdir -p /kaggle/input/casmi26-scorer-train-v80
kaggle kernels output popwenman/casmi26-scorer-train-v80 -p /kaggle/input/casmi26-scorer-train-v80

df -h / /workspace /kaggle/input || true

echo "[run] Executing casmi26-val-0512-400mol.ipynb on 50/25/25 val set..."
cd /kaggle/working
export CASMI_STAGE_CACHE=/workspace/stage_cache_502525
export KAGGLE_IS_COMPETITION_RERUN=1
papermill /workspace/casmi26-val-0512-400mol.ipynb /workspace/stage_cache_502525/casmi26-val-0512-502525.out.ipynb --log-output --cwd /kaggle/working

echo "[run] Copying final artifacts to /workspace/stage_cache_502525/..."
cp -f /kaggle/working/submission*.csv /workspace/stage_cache_502525/ 2>/dev/null || true
cp -f /kaggle/working/vt_lists.json /workspace/stage_cache_502525/ 2>/dev/null || true
cp -f /kaggle/working/frozen_candidate_evidence.parquet /workspace/stage_cache_502525/ 2>/dev/null || true

echo "[eval] Computing exact 50/25/25 offline val metrics..."
python - << 'PYEOF'
import json, numpy as np, pandas as pd
from pathlib import Path
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

gt = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/ground_truth.parquet")
sub = pd.read_csv("/workspace/stage_cache_502525/submission.csv")
mp = {str(r.molecule_id): [s.strip() for s in str(r.smiles).split(";") if s.strip()][:25] for r in sub.itertuples(index=False)}
by = {"C1": [], "C2": [], "C3": []}
hit = {"C1": [], "C2": [], "C3": []}
for r in gt.itertuples(index=False):
    mid, cls, gik = str(r.molecule_id), str(r.class_label), str(r.inchikey14)[:14]
    iks = [Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] if Chem.MolFromSmiles(s) else "" for s in mp.get(mid, [])]
    if gik in iks:
        rk = iks.index(gik) + 1
        by[cls].append(1.0 / rk); hit[cls].append(1.0)
    else:
        by[cls].append(0.0); hit[cls].append(0.0)
res = {
    "overall": round(float(np.mean(by["C1"] + by["C2"] + by["C3"])), 5),
    "c1": round(float(np.mean(by["C1"])), 5),
    "c2": round(float(np.mean(by["C2"])), 5),
    "c3": round(float(np.mean(by["C3"])), 5),
    "c1_hit25": round(100.0 * float(np.mean(hit["C1"])), 1),
    "c2_hit25": round(100.0 * float(np.mean(hit["C2"])), 1),
    "c3_hit25": round(100.0 * float(np.mean(hit["C3"])), 1),
}
Path("/workspace/stage_cache_502525/offline_val_metrics.json").write_text(json.dumps(res, indent=2))
print("=== 50/25/25 0.512 BASELINE METRICS ===", res, flush=True)
PYEOF

tar -czf /workspace/stage_cache_502525.tar.gz -C /workspace stage_cache_502525
ls -lh /workspace/stage_cache_502525.tar.gz /workspace/stage_cache_502525/
echo "=== ALL DONE 50/25/25 ==="
