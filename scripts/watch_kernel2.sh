#!/usr/bin/env bash
# Chờ kernel Kaggle xong, tải CHỈ những tệp nhỏ cần thiết, rồi chấm holdout.
#
# Hai bài học vận hành gộp vào đây:
#  1. `kaggle kernels output` có `--file-pattern`. Không dùng nó thì mỗi lần tải kéo
#     về cả `ice_site` (~1 GB, một bản cài RDKit) và mất ~40 phút. Chỉ cần .csv/.json.
#  2. `/tmp` ở máy này là tmpfs tức RAM, nên tải nặng là tự bóp nghẹt bộ nhớ.
#
#   bash scripts/watch_kernel2.sh <slug> <thư-mục-tải>
set -u
cd "$(dirname "$0")/.." || exit 1
export KAGGLE_API_TOKEN="${KAGGLE_API_TOKEN:-$HOME/.kaggle/access_token_289}"

SLUG="${1:?cần slug kernel}"
OUT="${2:-/tmp/kout_$(basename "$SLUG")}"

echo "[chờ] $SLUG ..."
while true; do
  ST=$(kaggle kernels status "$SLUG" 2>&1 | tail -1)
  case "$ST" in *COMPLETE*|*ERROR*|*CANCEL*) break ;; esac
  sleep 60
done
echo "[xong] $ST  lúc $(date '+%H:%M:%S')"

rm -rf "$OUT"; mkdir -p "$OUT"
kaggle kernels output "$SLUG" -p "$OUT" --file-pattern '\.(csv|json)$' \
    >"$OUT/download.log" 2>&1
echo "[tải xong] $(date '+%H:%M:%S')"; ls "$OUT" | head -20

if [ -f "$OUT/submission.csv" ]; then
  TAG=$(basename "$SLUG" | tr -c 'a-z0-9' '_')
  uv run python scripts/score_holdout.py --sub "$OUT/submission.csv" \
      --out "holdout_e2e_${TAG}.csv" 2>&1 | tee "$OUT/score.log"
else
  echo "[chấm] KHÔNG có submission.csv — kernel chết trước khi ghi bài nộp."
fi
echo "[kết thúc] $(date '+%H:%M:%S')"
