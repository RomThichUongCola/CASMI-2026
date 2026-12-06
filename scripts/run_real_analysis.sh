#!/usr/bin/env bash
# Chờ lượt chấm "thư viện tham chiếu thưa" xong rồi phân tích.
set -u
cd "$(dirname "$0")/.." || exit 1
echo "[chờ] real0 ..."
until ! pgrep -f "[s]core_chan" >/dev/null 2>&1; do sleep 30; done
echo "[chờ] xong $(date '+%H:%M:%S')"
for t in real0; do
  [ -f "artifacts/channel_scores_${t}.pkl" ] || { echo "thiếu $t"; continue; }
  uv run --with scikit-learn python scripts/eval_policies.py --tag "$t" > "artifacts/policy_${t}.log" 2>&1
  uv run --with scikit-learn python scripts/eval_neighbors.py --tag "$t" > "artifacts/neighbor_${t}.log" 2>&1
  uv run --with scikit-learn python scripts/eval_oof_gate.py --tag "$t" > "artifacts/oof_${t}.log" 2>&1
  uv run --with scikit-learn python scripts/eval_ranker.py --tag "$t" --no-lib-feats > "artifacts/ranker_${t}.log" 2>&1
done
echo "[xong real] $(date '+%H:%M:%S')"
