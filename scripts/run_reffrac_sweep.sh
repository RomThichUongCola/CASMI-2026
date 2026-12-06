#!/usr/bin/env bash
# Quét độ phủ thư viện tham chiếu: kênh cosine đáng trộn vào đến mức nào thì phụ
# thuộc vào tỉ lệ ứng viên CÓ phổ tham chiếu. Chạy tuần tự vì máy chỉ chịu một lượt.
set -u
cd "$(dirname "$0")/.." || exit 1
for fr in 0.50 0.20; do
  tag="rf${fr/./}"
  echo "[chấm] ref-frac=$fr -> $tag  $(date '+%H:%M:%S')"
  uv run python -u scripts/score_channels.py --n-molecules 400 --seed 0 \
      --tag "$tag" --ref-frac "$fr" > "artifacts/score_${tag}.log" 2>&1
  for s in policies neighbors oof; do :; done
  uv run --with scikit-learn python scripts/eval_policies.py --tag "$tag" > "artifacts/policy_${tag}.log" 2>&1
  uv run --with scikit-learn python scripts/eval_neighbors.py --tag "$tag" > "artifacts/neighbor_${tag}.log" 2>&1
  uv run --with scikit-learn python scripts/eval_oof_gate.py --tag "$tag" > "artifacts/oof_${tag}.log" 2>&1
  echo "[xong] $tag $(date '+%H:%M:%S')"
done
echo "[xong quét] $(date '+%H:%M:%S')"
