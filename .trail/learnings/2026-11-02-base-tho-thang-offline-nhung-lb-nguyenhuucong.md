---
title: "BASE tho thang offline nhung LB bac: hai benchmark nội bộ bão hoà ở vùng dễ"
author: Nguyenhuucong
date: 2026-11-02
branch: main
cost: { minutes: 27, tokens: 202310 }
touches:
  - ".python-version"
  - ".serena/.gitignore"
  - ".serena/project.yml"
  - CLAUDE.md
  - artifacts/adversarial_importance.csv
  - artifacts/adversarial_query_profile.csv
  - artifacts/adversarial_run.log
  - artifacts/adversarial_summary.csv
  - artifacts/aggregation_seed0.csv
  - artifacts/analog_bins.npz
---

## Decided
Đóng hướng "dùng thứ hạng thô của engine thay cho hậu xử lý" (base-only). LB trả lời dứt điểm:
ref 57885906 -> 0,363, trong khi nền đang giữ là 0,479.

## Tried and ruled out
Đo `BASE_TAIL_CANDIDATES` (thứ hạng thô của engine v3.6/v1, trước fusion/ICEBERG/GLACIER/tail)
so với submission cuối trên hai tập độc lập:
- holdout 400 phân tử: MRR 0,9800 vs 0,8302; chéo hạng 1 là 105 ca chỉ BASE đúng, 7 ca ngược lại.
- enveda-180: MRR 0,8533 vs 0,5378; 75 ca bị đẩy khỏi hạng 1, 0 ca được cứu.
- `PREFUSION_LISTS` là TẬP CON THỰC SỰ của `base_tail` trên cả hai (0 ca ngược lại cả hai lần).
Biên độ 0,15-0,17, nhất quán, lặp lại được — và vẫn SAI trên LB.

Kết quả nộp: 0,363, gần khít con số 0,359 đã ghi cho "ép neural scorer lên hạng 1". Tức engine
thô và neural scorer tương đương nhau ở hạng 1, cả hai đều thua consensus.

## Watch out
Hai benchmark nội bộ này (holdout và enveda-180) BÃO HOÀ ở vùng dễ: base đạt MRR 0,98 nghĩa là
gần như mọi ca đã đúng hạng 1 bằng tín hiệu thư viện, nên bất cứ thứ gì "không phá" đều thắng.
Chúng chỉ dùng được để đo độ phủ (recall@25) và so các biến thể KHÔNG đụng hạng 1.
Đừng bao giờ kết luận về hạng 1 từ chúng, dù biên độ lớn tới 0,17.

Bối cảnh phụ đáng nhớ: nền 0,479 vốn đã có `outsiders.py` đọc `e004_candidate_inputs.json`
nhưng chỉ dùng `base_tail` làm `main_tail` — nguồn lấp đuôi từ rank 26 trở đi. Việc khoá thứ
hạng thô ra khỏi 25 vị trí đầu là CÓ CHỦ Ý và đúng.
