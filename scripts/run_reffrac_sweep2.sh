#!/usr/bin/env bash
# Quét tiếp với độ phủ cấu trúc THẤP hơn. Chú ý: --ref-frac thưa theo DÒNG, mà mỗi
# phân tử có ~7 phổ, nên độ phủ theo CẤU TRÚC giảm chậm: 1-(1-f)^7.
#   f=0,10 -> ~52%   f=0,03 -> ~19%   f=0,01 -> ~7%
set -u
cd "$(dirname "$0")/.." || exit 1
echo "[chờ] quét 1 xong ..."
until grep -q "\[xong quét\]" artifacts/reffrac_sweep.log 2>/dev/null; do sleep 60; done
for fr in 0.10 0.03 0.01; do
  tag="rf${fr/./}"
  echo "[chấm] ref-frac=$fr -> $tag  $(date '+%H:%M:%S')"
  uv run python -u scripts/score_channels.py --n-molecules 400 --seed 0 \
      --tag "$tag" --ref-frac "$fr" > "artifacts/score_${tag}.log" 2>&1
  uv run --with scikit-learn python scripts/eval_policies.py --tag "$tag" > "artifacts/policy_${tag}.log" 2>&1
  uv run --with scikit-learn python scripts/eval_neighbors.py --tag "$tag" > "artifacts/neighbor_${tag}.log" 2>&1
  echo "[xong] $tag $(date '+%H:%M:%S')"
done
echo "[xong quét 2] $(date '+%H:%M:%S')"
