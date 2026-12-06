#!/usr/bin/env bash
# Chờ tới khi KHÔNG còn submission nào ở trạng thái PENDING, rồi in bảng điểm.
# Code competition chạy lại notebook đầy đủ trên tập ẩn nên mất ~2-4 giờ.
set -u
cd "$(dirname "$0")/.." || exit 1
export KAGGLE_API_TOKEN="${KAGGLE_API_TOKEN:-$HOME/.kaggle/access_token_289}"
COMP=enveda-CASMI26-molecule-id-mass-spectra
for i in $(seq 1 120); do
  out=$(kaggle competitions submissions -c "$COMP" 2>&1)
  n=$(printf '%s\n' "$out" | grep -c "PENDING" || true)
  echo "[$(date '+%H:%M')] còn $n submission PENDING"
  if [ "$n" = "0" ]; then
    echo "=== XONG HẾT ==="
    printf '%s\n' "$out" | head -10
    exit 0
  fi
  sleep 600
done
echo "[hết thời gian theo dõi]"
printf '%s\n' "$(kaggle competitions submissions -c "$COMP" 2>&1)" | head -10
