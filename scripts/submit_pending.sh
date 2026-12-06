#!/usr/bin/env bash
# Nộp các version đang chờ, rồi chờ điểm. Chạy bằng nohup để sống độc lập với phiên Claude.
#
# 403 Forbidden ở CreateCodeSubmission KHÔNG phải lỗi chí mạng: nó cũng là phản hồi khi
# kernel version CHƯA chạy xong (QUEUED/RUNNING). Chỉ chuỗi "exceeded" (hết lượt trong
# ngày) mới là lý do dừng thật. Xem memory casmi-submission-channel.
set -u
export KAGGLE_API_TOKEN="$HOME/.kaggle/access_token_289"
COMP=enveda-CASMI26-molecule-id-mass-spectra
LOG="${LOG:-artifacts/submit_pending.log}"
say() { echo "[$(date -u '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }

KERNEL_PREFIX=cngnguynhuuz/casmi26-sub-
submit_one () {  # $1=tên ngắn (không gồm tiền tố)  $2=version  $3=message
  local slug=$1 ver=$2 msg=$3 out st ref="$KERNEL_PREFIX$1"
  for i in $(seq 1 400); do
    out=$(kaggle competitions submit -c "$COMP" -k "$ref" -f submission.csv -v "$ver" -m "$msg" 2>&1)
    case "$out" in *"submissions remaining"*) say "ĐÃ NỘP $slug (v$ver)"; return 0;; esac
    case "$out" in *"exceeded"*) say "HẾT LƯỢT trong ngày — dừng"; return 1;; esac
    st=$(timeout 45 kaggle kernels status "$ref" 2>&1 | head -1)
    case "$st" in
      *ERROR*|*CANCELLED*) say "KERNEL $slug HỎNG ($st) — thử lại vô ích"; return 2;;
    esac
    say "chờ $slug v$ver… lần thử $i | status: $st"
    sleep 150
  done
  say "HẾT VÒNG CHỜ $slug"; return 3
}

submit_one chebi98b 15 "Doi dataset ChEBI/LMSD 63k -> 98k (CC BY), kernel moi" || true
submit_one pop015   16 "POP_LAM 0.25 -> 0.15 (ten ban cong khai: v15-pop015)"      || true
submit_one chebi98  13 "Doi dataset ChEBI/LMSD 63k -> 98k — thu lai (kernel cu bi 403)" || true

say "=== chờ điểm (tối đa 6 giờ) ==="
for i in $(seq 1 360); do
  s=$(kaggle competitions submissions -c "$COMP" 2>&1) || { sleep 60; continue; }
  if ! grep -q PENDING <<<"$s"; then say "=== BẢNG ĐIỂM ==="; echo "$s" | head -9 | tee -a "$LOG"; break; fi
  [ $((i % 30)) -eq 0 ] && say "vẫn còn bài PENDING… ($i phút)"
  sleep 60
done
say "kết thúc"
