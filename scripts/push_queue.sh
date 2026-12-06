#!/usr/bin/env bash
# Đẩy các biến thể notebook theo hàng đợi, chờ chỗ GPU trống.
#
# Kaggle giới hạn **2 phiên GPU song song** mỗi tài khoản: đẩy cái thứ ba trả
# "Maximum batch GPU session count of 2 reached". Thay vì đoán chỗ trống, cứ thử
# đẩy rồi thử lại sau — cách này tự đúng và không cần biết API trạng thái.
#
#   bash scripts/push_queue.sh libtau099 alpha10
set -u
cd "$(dirname "$0")/.." || exit 1
export KAGGLE_API_TOKEN="${KAGGLE_API_TOKEN:-$HOME/.kaggle/access_token_289}"

for v in "$@"; do
  dir="kaggle/var-$v"
  if [ ! -d "$dir" ]; then
    echo "[bỏ qua] không có $dir"
    continue
  fi
  echo "[hàng đợi] $v ..."
  for attempt in $(seq 1 60); do
    out=$(kaggle kernels push -p "$dir/" 2>&1 | tail -2)
    case "$out" in
      *successfully*pushed*)
        echo "  [đẩy được] $v (lần thử $attempt) lúc $(date '+%H:%M:%S')"
        echo "$out" | tail -1
        break ;;
      *"Maximum batch GPU session"*)
        sleep 300 ;;
      *)
        echo "  [lỗi khác] $v: $out"
        sleep 120 ;;
    esac
  done
done
echo "[hàng đợi xong] $(date '+%H:%M:%S')"
