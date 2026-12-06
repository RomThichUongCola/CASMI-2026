#!/usr/bin/env bash
# Chờ hai lượt chấm điểm có ứng viên nhiễu xong, rồi quét chính sách và cổng OOF
# trên chúng. Mục đích: kiểm xem kết luận "trộn kênh thư viện phá Class 2" có
# sống sót khi bể ứng viên giống thực tế hơn (phần lớn ứng viên không có phổ tham
# chiếu) hay không.
set -u
cd "$(dirname "$0")/.." || exit 1

echo "[chờ] hai lượt chấm decoy kết thúc ..."
until ! pgrep -f "[s]core_chan" >/dev/null 2>&1; do sleep 30; done
echo "[chờ] xong lúc $(date '+%H:%M:%S')"

for t in decoy0 decoy1; do
  f="artifacts/channel_scores_${t}.pkl"
  [ -f "$f" ] || { echo "[bỏ qua] thiếu $f"; continue; }
  echo "===== CHÍNH SÁCH $t ====="
  uv run --with scikit-learn python scripts/eval_policies.py --tag "$t" \
      > "artifacts/policy_${t}.log" 2>&1
  echo "===== HÀNG XÓM $t ====="
  uv run --with scikit-learn python scripts/eval_neighbors.py --tag "$t" \
      > "artifacts/neighbor_${t}.log" 2>&1
  echo "===== CỔNG OOF $t ====="
  uv run --with scikit-learn python scripts/eval_oof_gate.py --tag "$t" \
      > "artifacts/oof_${t}.log" 2>&1
  echo "===== RANKER OOF $t (bỏ đặc trưng thư viện) ====="
  uv run --with scikit-learn python scripts/eval_ranker.py --tag "$t" --no-lib-feats \
      > "artifacts/ranker_${t}.log" 2>&1
done
echo "[xong hết] $(date '+%H:%M:%S')"
