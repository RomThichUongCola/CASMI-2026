#!/usr/bin/env bash
# Chạy TUẦN TỰ lượt chấm có ứng viên nhiễu cho seed 1, rồi phân tích nó.
#
# Phải tuần tự: mỗi lượt chấm ngốn ~2,4 GB (ma trận phổ thưa + chỉ mục tham chiếu),
# máy chỉ có 15 GB. Chạy song song hai lượt đã đẩy bộ nhớ trống về 0 GB và suýt
# làm trình chấm bị OOM.
set -u
cd "$(dirname "$0")/.." || exit 1

echo "[chờ] chuỗi decoy0 xong ..."
until grep -q "\[xong hết\]" artifacts/decoy_chain.log 2>/dev/null; do sleep 60; done
echo "[chờ] xong lúc $(date '+%H:%M:%S')"

echo "[chấm] decoy1 ..."
uv run python -u scripts/score_channels.py --n-molecules 400 --seed 1 \
    --tag decoy1 --decoys 200 > artifacts/score_decoy1.log 2>&1

for t in decoy1; do
  echo "===== CHÍNH SÁCH $t ====="
  uv run --with scikit-learn python scripts/eval_policies.py --tag "$t" \
      > "artifacts/policy_${t}.log" 2>&1
  echo "===== HÀNG XÓM $t ====="
  uv run --with scikit-learn python scripts/eval_neighbors.py --tag "$t" \
      > "artifacts/neighbor_${t}.log" 2>&1
  echo "===== CỔNG OOF $t ====="
  uv run --with scikit-learn python scripts/eval_oof_gate.py --tag "$t" \
      > "artifacts/oof_${t}.log" 2>&1
  echo "===== RANKER OOF $t ====="
  uv run --with scikit-learn python scripts/eval_ranker.py --tag "$t" --no-lib-feats \
      > "artifacts/ranker_${t}.log" 2>&1
done
echo "[xong decoy1] $(date '+%H:%M:%S')"
