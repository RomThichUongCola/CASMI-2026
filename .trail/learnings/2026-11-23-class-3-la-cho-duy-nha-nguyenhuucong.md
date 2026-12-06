---
title: "Class 3 là chỗ duy nhất còn đủ phân tử để lật LB: ~130/400 phân tử, pipeline đúng hạng 1…"
author: Nguyenhuucong
date: 2026-11-23
id: l-c6c2ac0d
scope: repo
status: active
touches:
  - scripts/class3_rig.py
  - src/casmi/harness.py
---

## Decided
Tổng hợp bằng chứng ngày 25/10/2026, từ thảo luận công khai + notebook v20.

**Class 3 chiếm ~1/3 tập ẩn.** Kino Lutor (thảo luận 750241, 17/10): V22 "places the
correct structure first only 7 times" trên **130 phân tử vắng mặt trong các CSDL ứng
viên**. 130/400 = 32,5% — khớp với ước lượng cộng đồng. Ban tổ chức xác nhận có phân tử
"completely novel and not in any public database (not even in PubChem)" (741815) nhưng
không công bố tỷ lệ (745758).

**Nút thắt là XẾP HẠNG candidate sinh, không phải sinh.** Cùng nguồn: engine-1 generator
**sinh ra được cấu trúc đúng cho 100/130** phân tử nếu có analog khởi đầu phù hợp.
Pipeline mặc định chỉ khởi đầu từ **6 analog gần nhất**. Tức 77% ca Class 3 đã có đáp án
trong tay mà vẫn chỉ đúng 7.

**Mở rộng generation một cách ngây thơ thì HẠI.** v20: 20 analog thay vì 6 → 0,464 →
0,456 (−1 phân tử). Cơ chế: MRR phạt cực nặng việc đẩy hạng 1 xuống hạng 2; candidate
sinh thêm làm ranker engine-1 (dùng đặc trưng tương đối theo danh sách: rank, z, gap,
softmax) **chấm lại cả ứng viên gốc**, xáo top-5 ở ~50% phân tử. Aryan Awasthi đo được
trên bench "thin class-1": gen20 không cổng đẩy đáp án khỏi hạng 1 ở **18/270** phân tử;
"genfix" (giữ nguyên lượt engine-1 gốc, chỉ chèn cấu trúc mới với điểm trừ δ=2) đẩy ở
**0/270** (thảo luận 752356).

**Chẩn đoán then chốt:** Class 3 là bài toán *phát hiện retrieval đã thất bại* +
*chấm candidate sinh bằng tín hiệu độc lập*. Với phân tử Class 3, danh sách retrieval
…

## Watch out
Trước khi tiêu GPU, dựng rig Class-3: dùng `harness.build(mix=(0,0,1))`
(`hidden_keys` loại cấu trúc khỏi bể, xem `src/casmi/harness.py:46`) và panel 250
natural product của `dmitriigluzdov/casmi26-natural-product-panel-benchmark` (có sẵn ca
"answer removed from pool") + `casmi26-identity-disjoint-validation-folds`. Đo hai con số
tách biệt: **recall@25 của generator** và **rank-1 của candidate sinh**. Đừng trộn.

**ĐO TRÊN PANEL 25/10/2026 — panel KHÔNG phải Class 3**

Panel đã tải về `artifacts/datasets/np_panel/`. Thành phần: **249/250 đáp án nằm trong
…

_From Claude Code's memory of this repo, last updated Oct 26._
