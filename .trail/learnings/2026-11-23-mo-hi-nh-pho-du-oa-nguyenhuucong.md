---
title: Mô hình phổ DỰ ĐOÁN (GLACIER) là kênh dành riêng cho Class 2
author: Nguyenhuucong
date: 2026-11-23
id: l-471401ac
scope: repo
status: active
touches:
  - scripts/eval_forward_fusion.py
---

## Decided
Đo MIỄN PHÍ ngày 17/10/2026, bằng cách chấm lại artifact của lượt chạy holdout trước
(`gl_work/gl_out.json` = `{molecule_id: {smiles: điểm}}` do GLACIER sinh ra), không tốn
giây GPU nào. Script: `scripts/eval_forward_fusion.py`.

| | MRR@25 | top1 |
|---|---|---|
| GLACIER một mình | 0,6421 | 0,496 |
| bài nộp đầy đủ (cùng 367 phân tử) | 0,8164 | 0,673 |

GLACIER xếp đúng hạng 1 ở **43 phân tử** mà bài nộp sai; bài nộp đúng ở 99 phân tử
GLACIER sai ⇒ tín hiệu bổ sung là thật.

**Trộn thật bằng RRF, tách theo lớp — đây là phần quan trọng:**

| trọng số GLACIER | tổng | Class 1 | Class 2 |
|---|---|---|---|
| 0 (chỉ bài nộp) | 0,8164 | 0,9097 | 0,7275 |
| 0,25 | +0,0012 | −0,0019 | **+0,0041** |
| 0,50 | −0,0071 | −0,0279 | **+0,0128** |
| 1,00 | −0,0438 | −0,0969 | +0,0068 |

**Mô hình phổ dự đoán GIÚP Class 2 và HẠI Class 1; tổng bằng 0 vì hai phần triệt nhau.**
Mức lợi cho Class 2 chưa đạt ý nghĩa thống kê (n=188, khoảng tin cậy rộng).

**Lỗi thiết kế phơi ra:** nhánh GLACIER ở ô 33 của notebook là `if ice and gl:` —
**không cổng** — nên nó phá Class 1 để đổi lấy Class 2. Cổng đúng là mẫu
`lib_max < LIB_TAU` mà notebook đã dùng cho kênh PubChem, và dùng được ngay vì
`BASE[mid] = (smis, keys, lib_max, scs, forms)` ⇒ `BASE[mid][2]` là `lib_max`.
Trần lợi nếu cổng hoàn hảo: **+0,0064** trên mix 50/50.

**Why:** Đây là tín hiệu dương DUY NHẤT tìm được trong hai ngày, và nó chỉ ra rằng hướng
"thêm tín hiệu mới" là đúng nhưng phải **cổng theo lớp**, không phải bật đại trà.
…

_From Claude Code's memory of this repo, last updated Oct 17._
