---
title: Bản nền của ta VÔ HIỆU ICEBERG trong ô trộn và vứt proxy GLACIER
author: Nguyenhuucong
date: 2026-11-23
id: l-0091cc0e
scope: repo
status: active
touches:
  - scripts/build_n1x_variant.py
---

## Decided
Bảng thang bậc công khai nằm trong ô 57 của `guhongbin/casmi26-v497-dg-gate-loose`
(`kaggle kernels pull guhongbin/casmi26-v497-dg-gate-loose`):

```
| 13 | GLACIER proxies for molecules without an [M+H]+ spectrum                | 0,456 |
| 16 | GLACIER proxies KEPT where ICEBERG scores exist; JOINT ICEBERG and      | 0,464 |
|    | GLACIER re-ordering of proxy-covered lists                              |       |
| 17 | 20 spectral analogues instead of 6                                      | 0,456 |
| 19 | back to 6 analogues + five fold-safe FPNet models                       | 0,464 |
```

**Bước 16 đáng +0,008 — lớn hơn mọi thứ ta làm được bằng vặn ngưỡng phá hòa (+0,004).**

Bản nền `apexfull_ds_pub` (0,456) khác bước 16 ở **đúng hai chỗ**, đã kiểm trong mã:

1. `N1_COMPLEMENT = True` (ô 22, dòng ~157) — bộ lọc `n1_complement` **vứt** điểm proxy
   GLACIER ở mọi phân tử mà ICEBERG đã chấm điểm hữu hạn. Bước 16 **giữ** chúng.
2. Ô 30 dòng 39 truyền `[{}, _gl]` — **ICEBERG rỗng**, nên nó không bao giờ tham gia xếp
   lại dù đã được chấm (ngân sách 5400 s GPU). Bước 16 truyền `[_ice, _gl]`.

⇒ **ICEBERG bị trả tiền GPU rồi không dùng.** Đây là lỗi kiến trúc, không phải tinh chỉnh.

Biến thể đã dựng: **`kaggle/submit-apexfull_ds_pub_n1x`** (`scripts/build_n1x_variant.py`,
vá theo chuỗi có khẳng định khớp đúng 1 lần) và bản holdout
`kaggle/holdout/casmi26-ho-apexfull-ds-pub-n1x` để đo offline.
…

## Watch out
đẩy `n1x` là ưu tiên số 1 khi hạn mức GPU mở (24/10 00:00 UTC), trước
`g075`/`g10`. Xem thêm casmi-frontier-diff-v7c-v465 (bản đồ 6 ô khác giữa ta và bản
0,455) và casmi-tiebreak-lb-results.

_From Claude Code's memory of this repo, last updated Oct 23._
