---
title: "QUICK_SAVE lưu được phiên bản kernel KHÔNG tốn hạn mức GPU, nhưng phiên bản đó KHÔNG nộp…"
author: Nguyenhuucong
date: 2026-11-23
id: l-05681240
scope: repo
status: active
touches:
  - scripts/quick_save_kernel.py
---

## Decided
Ngày 23/10/2026 hạn mức GPU đã cạn (29.815 s / 21.600 s, khoá tới 24/10 00:00), nhưng vẫn
còn 5 lượt nộp chưa dùng. Người dùng gợi ý **"quick save + submit"**. Đã dựng và đo.

**Phần ĐÚNG: QUICK_SAVE lưu phiên bản mà không chạy, không tốn GPU**

`kaggle kernels push` mặc định là `KernelExecutionType.SAVE_AND_RUN_ALL` nên bị chặn khi
hết hạn mức. SDK có `KernelExecutionType.QUICK_SAVE = 3`
(`kagglesdk/kernels/types/kernels_enums.py`) và `ApiSaveKernelRequest.kernel_execution_type`.
Đặt cờ này thì `save_kernel()` tạo phiên bản **thành công, không chạy, không tốn GPU**.
Script: **`scripts/quick_save_kernel.py`**.

**Bẫy đã mắc:** trường `slug` của `ApiSaveKernelRequest` phải là **chuỗi đầy đủ
`owner/tên`** (CLI đặt `slug = meta_data["id"]`), không phải phần sau dấu `/`. Truyền
thiếu owner ⇒ server trả `Invalid slug`.

**Phần SAI: phiên bản quick-save KHÔNG nộp được**

`CreateCodeSubmission` trả **400 Bad Request** cho phiên bản chưa chạy. Đã thử hai lần:

| thử | kết quả |
|---|---|
| kernel MỚI `casmi26-sub-apexfull-ds-pub-g075`, v1 quick-save | 400 |
| kernel ĐÃ CHẠY `casmi26-sub-apexfull-ds-pub`, v2 quick-save | 400 |
| **đối chứng**: chính kernel đó, **v1 đã chạy xong** | **OK — "4 submissions remaining today"** |

⇒ Code competition **bắt buộc phiên bản phải có lần chạy hoàn tất** mới nộp được. Chạy
cần GPU, GPU là nút thắt ⇒ **QUICK_SAVE không mở được đường nộp**. (`kaggle kernels
status` vẫn báo COMPLETE cho kernel quick-save — trạng thái đó **không** đủ để kết luận
…

## Watch out
khi hạn mức GPU cạn thì **không có đường nộp mới** — đừng mất thời gian
tìm cách lách; chờ mốc `quotaRefreshTime` (xem casmi-compute-quota-and-durable-data).
Muốn dùng lượt nộp cho kernel chưa từng chạy thì phải chờ hạn mức. Xem
casmi-submit-endpoint-is-cli-only cho các bẫy khác của đường nộp.

_From Claude Code's memory of this repo, last updated Oct 23._
