#!/usr/bin/env bash
# Chờ một kernel Kaggle chạy xong, tải output về, và chấm điểm holdout nếu có
# submission.csv. Tách thành tệp để tránh `pgrep` khớp chính dòng lệnh gọi nó.
#
#   bash scripts/watch_kernel.sh <slug> <thư-mục-tải>
set -u
cd "$(dirname "$0")/.." || exit 1
export KAGGLE_API_TOKEN="${KAGGLE_API_TOKEN:-$HOME/.kaggle/access_token_289}"

SLUG="${1:?cần slug kernel, ví dụ cngnguynhuuz/casmi26-holdout-h1}"
OUT="${2:-/tmp/kout_$(basename "$SLUG")}"

echo "[chờ] $SLUG ..."
while true; do
  ST=$(kaggle kernels status "$SLUG" 2>&1 | tail -1)
  case "$ST" in
    *COMPLETE*|*ERROR*|*CANCEL*) break ;;
  esac
  sleep 60
done
echo "[xong] $ST  lúc $(date '+%H:%M:%S')"

rm -rf "$OUT"; mkdir -p "$OUT"
kaggle kernels output "$SLUG" -p "$OUT" >"$OUT/download.log" 2>&1
echo "[tải] các tệp:"
ls -la "$OUT" | head -30

if [ -f "$OUT/submission.csv" ]; then
  echo "[chấm] submission.csv -> MRR đầu-cuối"
  TAG=$(basename "$SLUG" | tr -c 'a-z0-9' '_')
  uv run python scripts/score_holdout.py --sub "$OUT/submission.csv" \
      --out "holdout_e2e_${TAG}.csv" 2>&1 | tee "$OUT/score.log"
else
  echo "[chấm] KHÔNG có submission.csv — kernel chết trước khi ghi bài nộp."
  echo "       xem $OUT/download.log và log kernel trên Kaggle."
fi
echo "[kết thúc] $(date '+%H:%M:%S')"
