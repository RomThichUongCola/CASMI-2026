#!/usr/bin/env bash
# Đẩy một notebook lên Kaggle, thử lại khi hết slot GPU.
#   dùng: push_with_retry.sh <đường dẫn thư mục biến thể>
#
# "Maximum batch GPU session count of 2 reached" = hết slot GPU, KHÔNG phải lỗi chí mạng:
# chỉ cần chờ. Mỗi lần thử cách nhau 8 phút để không làm nóng API.
set -u
export KAGGLE_API_TOKEN="$HOME/.kaggle/access_token_289"
DIR=$1
LOG=artifacts/push_retry.log
mkdir -p artifacts
say() { echo "[$(date -u '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }

for i in $(seq 1 60); do
  out=$(kaggle kernels push -p "$DIR/" 2>&1)
  if echo "$out" | grep -q "successfully pushed"; then
    say "ĐÃ ĐẨY $DIR — $(echo "$out" | tail -1)"
    exit 0
  fi
  first=$(echo "$out" | tail -1 | cut -c1-110)
  say "lần $i: $first"
  case "$first" in
    *"Maximum batch GPU session count"*) sleep 480 ;;
    *) sleep 120 ;;
  esac
done
say "BỎ: không đẩy được $DIR"
exit 1
