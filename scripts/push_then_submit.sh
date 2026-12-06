#!/usr/bin/env bash
# Đẩy một notebook lên Kaggle (thử lại khi hết slot GPU), rồi nộp và chờ điểm.
#   dùng: push_then_submit.sh <tên trong kaggle/submit-*> "<mô tả>"
set -u
export KAGGLE_API_TOKEN="$HOME/.kaggle/access_token_289"
COMP=enveda-CASMI26-molecule-id-mass-spectra
NAME=$1; MSG=$2
LOG="${LOG:-artifacts/push_then_submit.log}"
say() { echo "[$(date -u '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }

# "Maximum batch GPU session count of 2 reached" = hết slot, KHÔNG phải lỗi chí mạng.
VER=""
for i in $(seq 1 400); do
  out=$(kaggle kernels push -p "kaggle/submit-$NAME/" 2>&1)
  VER=$(sed -n 's/.*Kernel version \([0-9]*\) successfully pushed.*/\1/p' <<<"$out")
  [ -n "$VER" ] && { say "ĐÃ ĐẨY $NAME v$VER"; break; }
  say "chờ slot GPU để đẩy $NAME… lần $i | $(head -1 <<<"$out")"
  sleep 300
done
[ -z "$VER" ] && { say "BỎ: không đẩy được $NAME"; exit 1; }

# Ngày 20/10: script này và submit_loop.sh cùng nộp stack53 — hai tiến trình độc lập,
# cùng version 21, cách nhau 7 giây, và CẢ HAI đều được chấp nhận (Kaggle không chặn
# nộp trùng version như tôi vẫn tin). Một lượt hôm nay bị ăn mất vì thế.
# Sửa: cả hai script đều đọc artifacts/submitted.txt trước khi nộp và ghi lại sau khi nộp.
DONE=artifacts/submitted.txt
touch "$DONE"
if grep -qx "$NAME" "$DONE"; then say "BỎ $NAME — đã nộp rồi"; exit 0; fi
for i in $(seq 1 400); do
  out=$(kaggle competitions submit -c "$COMP" -k "cngnguynhuuz/casmi26-sub-$NAME" \
        -f submission.csv -v "$VER" -m "$MSG" 2>&1)
  case "$out" in *"submissions remaining"*) echo "$NAME" >> "$DONE"; say "ĐÃ NỘP $NAME v$VER"; exit 0;; esac
  case "$out" in
    *"exceeded"*)
      # Hết lượt hôm nay. Kernel ĐÃ đẩy xong thì không nên bỏ rơi: đăng ký vào hàng nộp
      # để submit_loop.sh nộp lúc 00:00 UTC khi lượt reset.
      say "HẾT LƯỢT hôm nay — đăng ký $NAME v$VER vào hàng nộp để lượt reset nộp sau"
      grep -q "^$NAME " artifacts/submit_targets.txt 2>/dev/null || \
        echo "$NAME $VER $MSG" >> artifacts/submit_targets.txt
      exit 1;;
  esac
  sleep 180
done
say "BỎ: không nộp được $NAME"
