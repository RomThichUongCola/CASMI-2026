#!/usr/bin/env bash
# Chờ kernel nộp bài chạy xong (bước commit chỉ chạy SMOKE 12 phân tử, ~18 phút),
# rồi nộp. Kaggle sẽ CHẠY LẠI đầy đủ trên tập ẩn khi tính điểm — đó là cách duy nhất
# với code competition.
set -u
cd "$(dirname "$0")/.." || exit 1
export KAGGLE_API_TOKEN="${KAGGLE_API_TOKEN:-$HOME/.kaggle/access_token_289}"
COMP=enveda-CASMI26-molecule-id-mass-spectra

for v in "$@"; do
  slug="cngnguynhuuz/casmi26-sub-$v"
  echo "[chờ] $slug ..."
  ok=0
  for attempt in $(seq 1 90); do
    st=$(kaggle kernels status "$slug" 2>&1 | tail -1)
    case "$st" in
      *COMPLETE*) ok=1; break ;;
      *ERROR*|*CANCEL*) echo "  [CHẾT] $v: $st"; break ;;
    esac
    sleep 60
  done
  if [ "$ok" != "1" ]; then echo "  [bỏ qua nộp] $v — kernel không COMPLETE"; continue; fi
  echo "  [nộp] $v lúc $(date '+%H:%M:%S')"
  kaggle competitions submit -c "$COMP" -k "$slug" \
      -m "holdout: null (xem docs/nhat-ky.md muc 19)" 2>&1 | tail -4
  sleep 20
done
echo "[xong hết] $(date '+%H:%M:%S')"
