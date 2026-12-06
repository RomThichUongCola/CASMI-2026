#!/usr/bin/env bash
# Đẩy bốn notebook NỘP BÀI, chờ chỗ GPU (Kaggle cho 2 phiên song song).
set -u
cd "$(dirname "$0")/.." || exit 1
export KAGGLE_API_TOKEN="${KAGGLE_API_TOKEN:-$HOME/.kaggle/access_token_289}"
for v in "$@"; do
  dir="kaggle/submit-$v"
  [ -d "$dir" ] || { echo "[bỏ qua] không có $dir"; continue; }
  echo "[nộp] $v ..."
  for attempt in $(seq 1 40); do
    out=$(kaggle kernels push -p "$dir/" 2>&1 | tail -2)
    case "$out" in
      *successfully*pushed*)
        echo "  [đẩy được] $v (lần $attempt) $(date '+%H:%M:%S')"; break ;;
      *"Maximum batch GPU session"*) sleep 180 ;;
      *) echo "  [lỗi] $v: $out"; sleep 120 ;;
    esac
  done
done
echo "[xong] $(date '+%H:%M:%S')"
