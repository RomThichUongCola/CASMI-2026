#!/usr/bin/env bash
# Chờ các kernel holdout chạy xong, tải submission.csv, chấm MRR@25 cục bộ.
#
# KIỂM TRA CHỐNG NHẦM KERNEL: `kaggle kernels output` từng trả về nội dung của kernel
# KHÁC cho cùng một ref (md5 giống hệt ở bốn tệp, 20/10). Nên ta chỉ chấm khi tệp tải về
# có molecule_id bắt đầu bằng "h0_" — đó là tiền tố của tập tổng hợp của holdout.
#
# TUYỆT ĐỐI KHÔNG nộp kernel holdout: nó thay test.parquet bằng tập tổng hợp nên bài nộp
# sẽ sai định danh phân tử.
set -u
export KAGGLE_API_TOKEN="$HOME/.kaggle/access_token_289"
LOG=artifacts/score_holdout_batch.log
say() { echo "[$(date -u '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }
cd "$(dirname "$0")/.."
for name in "$@"; do
  # Kaggle TỰ đổi "_" thày "-" khi tạo slug kernel. Tên biến thể dùng gạch dưới
  # ("apexfull_ds_pub_tb") nên slug thật là gạch nối — đọc từ kernel-metadata.json
  # rồi chuẩn hóa, đừng ghép tay.
  slug=""
  for cand in "kaggle/holdout/casmi26-ho-$name/kernel-metadata.json" \
              "kaggle/holdout/$(echo "$name" | tr '_' '-')/kernel-metadata.json"; do
    if [ -f "$cand" ]; then
      slug=$(python3 -c "import json;print(json.load(open('$cand')).get('id','').replace('_','-'))" 2>/dev/null)
      [ -n "$slug" ] && break
    fi
  done
  [ -z "$slug" ] && slug="cngnguynhuuz/casmi26-ho-$(echo "$name" | tr '_' '-')"
  out="/tmp/ho-$name"
  done_ok=0
  for i in $(seq 1 200); do
    rm -rf "$out"; mkdir -p "$out"
    kaggle kernels output "$slug" -p "$out" --file-pattern '\.(csv|json)$' >"$out/dl.log" 2>&1
    if [ -f "$out/submission.csv" ] && head -3 "$out/submission.csv" | grep -q 'h0_'; then
      say "$name: đã tải được bài nộp holdout — chấm điểm"
      uv run python scripts/score_holdout.py --sub "$out/submission.csv" \
            --out "holdout_e2e_ho_$name.csv" 2>&1 | tee -a "$LOG"
      done_ok=1
      break
    fi
    [ $((i % 6)) -eq 0 ] && say "$name: chưa xong (lần $i) — $(tail -1 "$out/dl.log" 2>/dev/null | cut -c1-80)"
    sleep 600
  done
  [ "$done_ok" -eq 0 ] && say "$name: HẾT VÒNG CHỜ"
done
say "xong lô chấm"
