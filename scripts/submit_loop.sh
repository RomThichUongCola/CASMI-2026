#!/usr/bin/env bash
# Vòng tròn nộp bài — MỘT tiến trình duy nhất, có lùi khi bị giới hạn tốc độ.
#
#   định dạng mỗi dòng trong artifacts/submit_targets.txt:
#     <tên-không-tiền-tố> <version> <mô tả...>
#
# Vì sao chỉ MỘT tiến trình: ngày 20/10 lúc 18:15 (ngay sau khi lượt reset 17:00 UTC) có
# TỚI BỐN tiến trình cùng gọi API nộp mỗi 3 phút — Kaggle trả 429 và ta mất trọn 6,5 giờ
# không nộp được gì. Lần này: một tiến trình, giữa các lần thử nghỉ 10 phút, và gặp 429
# thì DỪNG HẾT mọi lần thử trong 45 phút rồi mới thử tiếp.
#
# Mục tiêu đọc lại tệp mỗi vòng nên thêm được lúc đang chạy.
set -u
export KAGGLE_API_TOKEN="$HOME/.kaggle/access_token_289"
COMP=enveda-CASMI26-molecule-id-mass-spectra
DIR=artifacts
TARGETS="$DIR/submit_targets.txt"
DONE="$DIR/submitted.txt"
LOG="$DIR/submit_loop.log"
BASE_WAIT=600        # 10 phút giữa hai vòng thử
COOLDOWN=2700        # 45 phút nghỉ sau khi gặp 429
mkdir -p "$DIR"; touch "$TARGETS" "$DONE"
say() { echo "[$(date -u '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }

say "bắt đầu vòng nộp (một tiến trình, nghỉ ${BASE_WAIT}s/vòng, nghỉ ${COOLDOWN}s khi gặp 429)"
for round in $(seq 1 500); do
  pending=0
  hit429=0
  while read -r name ver msg; do
    [ -z "${name:-}" ] && continue
    grep -qx "$name" "$DONE" && continue
    pending=$((pending + 1))
    out=$(kaggle competitions submit -c "$COMP" -k "cngnguynhuuz/casmi26-sub-$name" \
          -f submission.csv -v "$ver" -m "$msg" 2>&1)
    case "$out" in
      *"submissions remaining"*)
        echo "$name" >> "$DONE"; say "ĐÃ NỘP $name v$ver  (tổng hôm nay: $(grep -c . "$DONE"))";;
      *"Too Many Requests"*|*"429"*)
        say "BỊ GIỚI HẠN TỐC ĐỘ (429) khi nộp $name — DỪNG mọi lần thử trong $((COOLDOWN/60)) phút"
        hit429=1; break;;
      *"exceeded"*)
        say "HẾT LƯỢT hôm nay — ngủ $((COOLDOWN/60)) phút rồi thử lại"; sleep "$COOLDOWN"; continue;;
      *"Permission 'competitions.participate'"*)
        say "hết lượt tham gia (403) — $name v$ver chưa nộp được";;
      *)
        say "chưa được $name v$ver: $(head -1 <<<"$out" | cut -c1-90)";;
    esac
  done < "$TARGETS"
  [ "$pending" -eq 0 ] && { say "hết mục tiêu — chờ điểm"; break; }
  [ "$hit429" -eq 1 ] && { sleep "$COOLDOWN"; continue; }
  sleep "$BASE_WAIT"
done

say "=== chờ điểm ==="
for i in $(seq 1 400); do
  s=$(kaggle competitions submissions -c "$COMP" 2>&1) || { sleep 120; continue; }
  if ! grep -q PENDING <<<"$s"; then say "=== BẢNG ĐIỂM ==="; echo "$s" | head -10 | tee -a "$LOG"; break; fi
  [ $((i % 15)) -eq 0 ] && say "vẫn còn PENDING… ($i phút)"
  sleep 120
done
