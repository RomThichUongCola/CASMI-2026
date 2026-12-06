#!/usr/bin/env bash
# Kaggle trả về cả `ice_site` (bản cài RDKit ~1 GB) trong output kernel. `/tmp` ở
# máy này là tmpfs, tức RAM — để nguyên là tự bóp nghẹt bộ nhớ.
#
# CHỈ dọn khi KHÔNG có tiến trình `kaggle` nào đang chạy: xoá giữa chừng lúc đang
# tải có thể làm hỏng cả lượt tải và mất luôn submission.csv.
set -u
while true; do
  if ! pgrep -f "[k]aggle kernels output" >/dev/null 2>&1; then
    for d in /tmp/kout_*; do
      [ -d "$d/ice_site" ] && rm -rf "$d/ice_site"
      [ -d "$d/ice_work" ] && rm -rf "$d/ice_work"
      [ -d "$d/__pycache__" ] && rm -rf "$d/__pycache__"
      [ -d "$d/numba_cache" ] && rm -rf "$d/numba_cache"
    done
  fi
  sleep 120
done
