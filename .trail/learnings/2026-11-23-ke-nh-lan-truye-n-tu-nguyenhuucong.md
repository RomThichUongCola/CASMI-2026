---
title: Kênh lan truyền tương tự phải dùng max CÓ TRỌNG SỐ sim^3
author: Nguyenhuucong
date: 2026-11-23
id: l-9124647c
scope: repo
status: active
touches:
  - src/casmi/validation.py
  - scripts/score_holdout.py
---

## Decided
Đo lại ngày 16/10/2026 bằng thước đo mới (`src/casmi/validation.py`, miền 400 phân
tử, hai seed, khoảng tin cậy bootstrap, phép so bắt cặp theo phân tử):

| chính sách | MRR | Class 1 | Class 2 |
|---|---|---|---|
| trần (xếp đáp án hạng 1) | 0,6700 | 1,0000 | 1,0000 |
| **chỉ tương tự, max có trọng số sim³, k=200** | **0,5433** | 0,8508 | **0,7697** |
| cổng học được ngoài mẫu (GBDT) | 0,5422 | 0,8599 | 0,7571 |
| cổng cứng τ=0,90 (ngưỡng notebook dùng) | 0,5194 | 0,8441 | 0,7043 |
| trộn RRF đều | ~0,35 | ~0,81 | ~0,23 |


**Đo đầu-cuối toàn pipeline (holdout 400 phân tử, 200 Class 1 + 200 Class 2)**

Kernel `casmi26-ho-probe3`, chấm bằng `scripts/score_holdout.py` (17/10/2026):

| | MRR@25 | top1 | phủ @25 |
|---|---|---|---|
| tổng | 0,8095 (CI 95% [0,782; 0,836]) | — | — |
| Class 1 | 0,9071 | 0,825 | **1,000** |
| Class 2 | 0,7120 | 0,505 | **1,000** |

Phân bố hạng: Class 1 không bao giờ tệ hơn hạng 4; Class 2 không bao giờ tệ hơn hạng 8.
⇒ **Độ phủ 100% cho cả hai lớp; toàn bộ phần mất là THỨ HẠNG**, cụ thể là đưa đáp án
từ hạng 2–3 lên hạng 1.

**Thất bại không phải do nhầm đồng phân.** Khi trượt hạng 1, ứng viên đứng trên đáp
án chỉ giống đáp án ở mức Tanimoto trung vị **0,435 (Class 1) / 0,489 (Class 2)**; chỉ
~17–18% là đồng phân gần (≥0,7). Khi trúng thì giống hệt (1,000). Tức pipeline chọn
hẳn một cấu trúc KHÁC ở nơi khác trong không gian hóa học. Kết quả này tái lập độc
lập chẩn đoán cục bộ trên kênh tương tự (20,7%) — hai thước đo, một kết luận.
…

_From Claude Code's memory of this repo, last updated Oct 16._
