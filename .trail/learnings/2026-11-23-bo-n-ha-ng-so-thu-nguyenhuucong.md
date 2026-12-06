---
title: Bốn hằng số thủ công của notebook đều NULL khi đo đầu-cuối trên holdout
author: Nguyenhuucong
date: 2026-11-23
id: l-234250ea
scope: repo
status: active
touches:
  - scripts/compare_holdout.py
---

## Decided
**PHẠM VI BỊ GIỚI HẠN LẠI (19/10/2026).** Kết luận dưới đây chỉ nói về BỐN hằng số đã
quét, không nói về "mọi tham số". Ngày 19/10 tôi đọc notebook công khai và thấy
`REL_TH` — một hằng số **chưa từng quét trong vùng có tác dụng** — chính là bậc đầu
tiên của dòng dõi 0,441 → 0,455. Bài học đầy đủ ở
casmi-null-sweep-scope-error: một phép quét null chỉ giết được đúng những giá
trị đã thử, không giết cả trục.

Đo ngày 17/10/2026 bằng holdout đầu-cuối 400 phân tử (200 Class 1 + 200 Class 2,
`scripts/compare_holdout.py`, so bắt cặp theo phân tử). Baseline MRR = 0,8095.

| biến thể | vá gì | MRR | hiệu | khoảng tin cậy 95% |
|---|---|---|---|---|
| `libtau099` | LIB_TAU 0,9→0,99 | 0,8068 | −0,0027 | [−0,0069; +0,0004] |
| `libtau080` | LIB_TAU 0,9→0,80 | 0,8101 | +0,0006 | [−0,0031; +0,0044] |
| `fraglam0` | λ 0,5→0 (tắt MetFrag-lite) | 0,8078 | −0,0018 | [−0,0075; +0,0038] |
| `psim8` | P_SIM 3→8 | 0,8095 | −0,0000 | [−0,0069; +0,0066] |

**Cơ chế, đo bằng cách so trực tiếp bài nộp:**

| biến thể | chuỗi ứng viên đổi | số phân tử ĐỔI HẠNG đáp án |
|---|---|---|
| `psim8` | **97,2%** (389/400) | **14** (9 lên, 5 xuống) |
| `fraglam0` | 7,8% | 8 |
| `libtau099` | 14,5% | 5 |
| `libtau080` | 17,5% | 4 |

`psim8` viết lại 97% số bài nộp mà chỉ làm 14/400 phân tử đổi hạng đáp án. Thứ tự ở
**đỉnh** danh sách rất bền trước các tham số này — chúng xáo phần đuôi của 25 ứng viên.

**Why:** Vặn BỐN hằng số này là vô ích. Chúng chỉ xáo phần đuôi; muốn đổi hạng 1 phải
…

## Watch out
Đọc biên giới công khai trước khi chọn thí nghiệm kế tiếp
(casmi-null-sweep-scope-error). Ứng viên cho tín hiệu mới đã được chỉ ra bằng phép đo: mô hình phổ
DỰ ĐOÁN (ICEBERG/GLACIER trong notebook, hiện dùng dè dặt với `BASE_ICE=False` và
`CELL19_ICE=False`). Lý do: kênh lan truyền tương tự KHÔNG THỂ cho điểm cao một cấu
trúc xa mọi hàng xóm phổ, mà đó đúng là hình dạng thất bại đo được. Xem
casmi-class2-and-fusion và casmi-library-channel-coverage.



**XÁC NHẬN TRÊN LB THẬT (18/10/2026).** Nộp `LIB_TAU = 2,0` (tắt hẳn cổng) lên cuộc thi:
…

_From Claude Code's memory of this repo, last updated Oct 19._
