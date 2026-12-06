#!/usr/bin/env bash
# Đẩy nhiều biến thể lên Kaggle, thử lại khi hết slot GPU.
#   dùng: push_all.sh <thư mục1> <thư mục2> ...
# "Maximum batch GPU session count of 2 reached" = hết slot GPU, KHÔNG phải lỗi chí mạng.
set -u
export KAGGLE_API_TOKEN="$HOME/.kaggle/access_token_289"
LOG=artifacts/push_retry.log
mkdir -p artifacts
say() { echo "[$(date -u '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }

for DIR in "$@"; do
  ok=0
  for i in $(seq 1 90); do
    # `-t 14400` (4 h) là bắt buộc: Kaggle GIỮ CHỖ toàn bộ timeout của phiên vào hạn
    # mức GPU. Mặc định 12 h => hai phiên song song khoá 24 h trong trần 30 h/tuần,
    # dù mỗi lượt chỉ chạy ~2,9 h. Đo ngày 24/10: timeReserved 43.047 s cho MỘT phiên.
    out=$(kaggle kernels push -p "$DIR/" -t 14400 2>&1)
    if echo "$out" | grep -q "successfully pushed"; then
      say "ĐÃ ĐẨY $DIR — $(echo "$out" | tail -1)"
      ok=1; break
    fi
    first=$(echo "$out" | tail -1 | cut -c1-110)
    say "  $DIR lần $i: $first"
    case "$first" in
      *"Maximum batch GPU session count"*) sleep 300 ;;
      *) sleep 120 ;;
    esac
  done
  [ "$ok" -eq 1 ] || say "BỎ: không đẩy được $DIR"
done
say "=== hết danh sách đẩy ==="
