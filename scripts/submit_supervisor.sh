#!/usr/bin/env bash
# Giám sát vòng nộp: nếu chết (phiên kết thúc giết nhóm tiến trình) thì khởi động lại.
# `setsid` tách khỏi nhóm tiến trình của phiên — không có nó, mỗi lần phiên kết thúc
# là mất vòng nộp (đã xảy ra 21/10: mất 6,5 giờ vì 429 + tiến trình bị giết).
set -u
cd "$(dirname "$0")/.."
mkdir -p artifacts
while true; do
  echo "[$(date -u '+%m-%d %H:%M')] giám sát: khởi động vòng nộp" >> artifacts/submit_loop.log
  uv run --no-project python scripts/submit_loop.py >> artifacts/submit_loop.log 2>&1
  echo "[$(date -u '+%m-%d %H:%M')] giám sát: vòng nộp kết thúc, khởi động lại sau 60s" >> artifacts/submit_loop.log
  sleep 60
done
