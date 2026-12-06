---
title: "Số liệu đo trực tiếp trên dữ liệu CASMI 2026 (train, holdout hợp lệ, và các con số KHÔNG…"
author: Nguyenhuucong
date: 2026-11-23
id: l-c221b4f5
scope: repo
status: active
touches:
  - scripts/build_holdout.py
  - scripts/eval_library_similarity.py
---

## Decided
Đo trực tiếp (13/10/2026), sau khi loại bỏ các số liệu bị ô nhiễm bởi placeholder:

**Dùng được:**
- `train.parquet`: 2.539.608 dòng → giữ 1.970.474 sau lọc; 275.810 InChIKey14; Enveda-180 chiếm 45% (1.153.785 phổ, timsTOF); timsTOF tổng 823.134 phổ.
- Sai số precursor trên Enveda-180: trung vị 0,99 ppm, p90 2,74, 92,7% trong 3 ppm.
- Bể ứng viên theo khối lượng trên CSDL 268k cấu trúc: 3 ppm → trung vị 28; 5 ppm → 54.
- Holdout Class 1 (chia theo InChIKey14, xóa phổ của phân tử truy vấn khỏi tham chiếu): **MRR@25 = 0,734 @3 ppm và 0,843 @5 ppm**; độ phủ 87,25% → 100%.

**KHÔNG dùng được** (xem casmi-test-is-placeholder): mọi thống kê trên `test.parquet`, kể cả "29% khớp ≥0,99" và "26 phân tử bể rỗng".


**Bẫy của harness cục bộ — phát hiện 16/10/2026.** Bể ứng viên của harness chỉ
~58 cấu trúc lấy từ CSDL 268k của train, và **phần lớn trong đó CÓ phổ tham chiếu**.
Trong cuộc thi thật, bể là PubChem/COCONUT với hàng triệu cấu trúc mà **đại đa số
không có phổ nào** trong thư viện train. Hệ quả đo được:

| lớp | số ứng viên (trung vị) | số ứng viên KHÔNG có phổ tham chiếu |
|---|---|---|
| Class 1 | 51 | 0 |
| Class 2 | 58 | **1** (p90 = 1, max = 2) |

Nên chính sách ngây thơ "xếp ứng viên không có phổ tham chiếu lên trước" cho
**Class 2 = 0,9924** — gần như giải sẵn Class 2 mà không cần mô hình nào. Một ranker
LightGBM học ngoài mẫu đạt Class 2 = 0,9962 và MRR tổng 0,6292 so với 0,5433 của
kênh tương tự; nhưng **bỏ ba đặc trưng `cos`, `has_ref`, `rank_cos` thì cái lợi tụt
…

## Watch out
Cửa sổ khối lượng dùng **5 ppm**, đã kiểm chứng bằng thí nghiệm so sánh trực tiếp trên holdout. Mã ở `src/casmi/`, scripts ở `scripts/`, artifacts trong `artifacts/`.

**Nhóm PART của holdout đầu-cuối BỊ PHA TẠP — đo 29/10/2026.** `scripts/build_holdout.py`
lấy tới `min(9, số phổ trong miền)` phổ của mỗi phân tử làm truy vấn. Với PART, chỉ các
dòng truy vấn bị bỏ khỏi thư viện, phần còn lại giữ làm tham chiếu — nhưng holdout chọn
theo trọng số `num_peaks^0.25`, và trung vị chỉ có **4 phổ trong miền** với **3 bị lấy làm
truy vấn**. Hệ quả đo được:

| | số phân tử |
|---|---|
…

_From Claude Code's memory of this repo, last updated Oct 29._
