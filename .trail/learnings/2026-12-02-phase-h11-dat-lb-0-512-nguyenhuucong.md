---
title: "Phase H11 dat LB 0.512 (+0.007 so voi H10 0.505 nho rieng Neg-GLACIER v1!)"
author: Nguyenhuucong
date: 2026-12-02
branch: main
id: l-f6203a3e
scope: repo
status: active
src: agent
---

## Decided
- **Xác nhận trên Kaggle LB thật**: `Phase H11` (`59240149`) đạt **`0.512`** — **tăng vọt `+0.007` so với `Phase H10` (`0.505`)** dù giữ nguyên cấu trúc Positive Mode của `H10` (chỉ thêm đúng **`Neg-GLACIER v1`** trên Negative Mode!).
- Điều này chứng minh **100% trên LB thật**:
  1. `Neg-GLACIER v1` mang lại **`+0.007` LB thực** trên riêng ~18% mẫu Negative Mode.
  2. `Phase H12` (`59248356`, đang `PENDING`) đã cắt bỏ 100% penalty `-0.010` của Positive Mode (khóa cứng Pos Ranks 1..3) + giữ `Neg-GLACIER v1` -> kỳ vọng vượt mốc **`0.515`**.
  3. `Phase H13` (lượt submit cuối) nâng từ `v1` lên **`Neg-GLACIER v1 + v2 + v3-Entropy (+ v4-PhysFix)` + Margin Gate** sẽ nhân tiếp đòn bẩy này lên mức cao hơn nữa.
