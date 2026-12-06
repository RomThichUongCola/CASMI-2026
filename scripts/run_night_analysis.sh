#!/usr/bin/env bash
# Chờ phần chấm điểm kênh xong rồi chạy toàn bộ phân tích trên kết quả.
# Tách thành tệp để tránh việc `pgrep -f` khớp chính dòng lệnh gọi nó.
set -u
cd "$(dirname "$0")/.." || exit 1

echo "[chờ] chấm điểm kênh kết thúc ..."
until ! pgrep -f "[s]core_chan" >/dev/null 2>&1; do sleep 20; done
echo "[chờ] xong lúc $(date '+%H:%M:%S')"

for s in 0 1; do
  f="artifacts/channel_scores_seed${s}.pkl"
  if [ ! -f "$f" ]; then
    echo "[bỏ qua] thiếu $f"
    continue
  fi
  echo "===== QUÉT CHÍNH SÁCH seed${s} ====="
  uv run --with scikit-learn python scripts/eval_policies.py --tag "seed${s}" \
      > "artifacts/policy_run_seed${s}.log" 2>&1
  echo "  -> artifacts/policy_run_seed${s}.log"

  echo "===== QUÉT SỐ HÀNG XÓM seed${s} ====="
  uv run --with scikit-learn python scripts/eval_neighbors.py --tag "seed${s}" \
      > "artifacts/neighbor_run_seed${s}.log" 2>&1
  echo "  -> artifacts/neighbor_run_seed${s}.log"

  echo "===== CỔNG OOF seed${s} ====="
  uv run --with scikit-learn python scripts/eval_oof_gate.py --tag "seed${s}" \
      > "artifacts/oof_run_seed${s}.log" 2>&1
  echo "  -> artifacts/oof_run_seed${s}.log"
done
echo "[xong] $(date '+%H:%M:%S')"
