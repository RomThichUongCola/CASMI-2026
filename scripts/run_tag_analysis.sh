#!/usr/bin/env bash
# Chờ mọi lượt chấm kênh kết thúc rồi chạy trọn bộ phân tích cho (các) tag được nêu.
#   bash scripts/run_tag_analysis.sh molf30
set -u
cd "$(dirname "$0")/.." || exit 1
until ! pgrep -f "[s]core_chan" >/dev/null 2>&1; do sleep 30; done
echo "[chờ xong] $(date '+%H:%M:%S')"
for t in "$@"; do
  [ -f "artifacts/channel_scores_${t}.pkl" ] || { echo "thiếu $t"; continue; }
  echo "===== $t ====="
  uv run --with scikit-learn python scripts/eval_policies.py  --tag "$t" > "artifacts/policy_${t}.log"  2>&1
  uv run --with scikit-learn python scripts/eval_neighbors.py --tag "$t" > "artifacts/neighbor_${t}.log" 2>&1
  uv run --with scikit-learn python scripts/eval_oof_gate.py  --tag "$t" > "artifacts/oof_${t}.log"      2>&1
  uv run --with scikit-learn python scripts/diagnose_failures.py --tag "$t" > "artifacts/faildiag_${t}.log" 2>&1
done
uv run python scripts/coverage_curve.py > artifacts/coverage_curve.log 2>&1
echo "[xong hết] $(date '+%H:%M:%S')"
