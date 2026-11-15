---
title: "CASMI 2026: 429 là lỗi tự gây ra — một tiến trình nộp, thử chậm và có lùi"
author: Nguyenhuucong
date: 2026-10-21
branch: main
cost: { minutes: 25, tokens: 401818 }
touches:
  - ".python-version"
  - artifacts/adversarial_importance.csv
  - artifacts/adversarial_query_profile.csv
  - artifacts/adversarial_run.log
  - artifacts/adversarial_summary.csv
  - artifacts/aggregation_seed0.csv
  - artifacts/analog_bins.npz
  - artifacts/channel_scores_decoy0.pkl
  - artifacts/channel_scores_molf30.pkl
  - artifacts/channel_scores_real0.pkl
---

## Decided

- **Một tiến trình nộp duy nhất, và thử CHẬM.** Ngày 20/10 lúc 18:15 (ngay sau khi lượt nộp
  reset 17:00 UTC) có tới **BỐN** tiến trình cùng gọi API nộp mỗi 3 phút (~40 lần gọi/3 phút):
  một `submit_loop.sh` + ba `push_then_submit.sh`. Kaggle trả
  `{"code": 429, "message": "Too many requests"}` và ta **mất 6 giờ 25 phút không nộp được
  gì**, trong đó trọn vẹn là cửa sổ nộp vừa mở — 6 kernel đã chạy xong nằm chờ.
  `scripts/submit_loop.sh` viết lại: một tiến trình, nghỉ **10 phút** giữa các vòng thử,
  **45 phút nghỉ hoàn toàn** khi gặp 429, và phân nhánh riêng cho 429 (giới hạn tốc độ) với
  403 `competitions.participate` (hết lượt).

- **Phân biệt 403 và 429 bằng nội dung phản hồi**, không phải mã HTTP: 403
  `competitions.participate` = hết lượt trong ngày; 429 = mình gọi quá nhiều.

## Tried and ruled out

- Bốn tiến trình nộp song song để "nhanh hơn" — **ngược lại**: nó khiến ta mất cửa sổ nộp cả
  ngày. Đừng chạy song song các lần gọi ghi vào cùng một tài khoản.

## Watch out

- **Ghi log không cứu được việc gọi API quá nhiều lần.** Lần thứ hai trong hai ngày tôi tự làm
  hỏng đường nộp bằng tự động hóa (đêm 16–17/10 cũng tương tự). Cần CẢ HAI: ghi log *và* lùi.
- Khi một thay đổi hệ thống vừa xảy ra (lượt reset), **kiểm tra xem có bao nhiêu tiến trình
  đang gọi API** trước khi để chúng chạy tiếp.
