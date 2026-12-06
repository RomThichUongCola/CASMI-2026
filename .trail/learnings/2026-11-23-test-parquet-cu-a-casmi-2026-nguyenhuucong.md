---
title: Test.parquet của CASMI 2026 là bản sao từ train
author: Nguyenhuucong
date: 2026-11-23
id: l-5cb60270
scope: repo
status: active
touches:
  - scripts/placeholder_provenance.py
  - scripts/derive_query_domain.py
  - docs/casmi-problem.typ
  - "src/casmi/data.py#filter_mask"
---

## Decided
Kiểm chứng bằng băm mảng đỉnh (13/10/2026): **1213/1213 phổ trong `test.parquet` trùng khít từng byte với một phổ trong `train.parquet`**, và 400/400 phân tử đều có ít nhất một phổ như vậy.

Truy nguyên lại lần nữa bằng khóa ghép `precursor_mz + adduct + ionization_mode + base_peak_intensity + num_peaks` (16/10/2026, `scripts/placeholder_provenance.py`): khớp 1213/1213, tất cả 400 phân tử thuộc `enveda-180`/timsTOF, không phân tử nào khớp >1 `inchikey14`. Từ đó đo được **quy tắc chọn** của ban tổ chức:

- Với đúng 400 phân tử đó: train có 2.536 phổ, trong đó **1.818 phổ nằm trong miền**; placeholder giữ **1.213 (66,7% của phần trong miền)**. **0 phổ được giữ nằm ngoài miền** ⇒ truy vấn = đúng tập phổ timsTOF trong cửa sổ khối lượng.
- Việc lọc theo chất lượng phổ ở mức **nhẹ**: tính ĐÚNG trong miền, phổ được giữ có trung vị **230 đỉnh** so với **182** ở phổ bị bỏ, **KS = 0,098**.
  (Con số "70 đỉnh, KS = 0,335" trong bản ghi đầu là SAI: nó so với cả phổ ngoài miền — máy khác, ngoài cửa sổ khối lượng — mà nhóm đó rất thưa đỉnh và không bao giờ là truy vấn. Xem `scripts/derive_query_domain.py`.)
- **Độ phủ mỗi phân tử: trung vị 0,80** (p25 0,50 – p75 1,00); 183/400 phân tử giữ HẾT phổ trong miền; chỉ 1 phân tử chạm trần 9. Nghĩa là ban tổ chức giữ khoảng 2/3 số phổ trong miền, không phải chọn top-k theo chất lượng.
…

## Watch out
Dựng holdout cục bộ theo đúng quy tắc này thay vì rút ngẫu nhiên — xem casmi-query-domain-shape. Không suy luận gì về *danh tính* phân tử của tập ẩn từ `test.parquet`; muốn đánh giá phải dựng holdout từ train với tham chiếu bị xóa (xem casmi-data-facts). Lưu ý kèm theo: lần chạy smoke của notebook chỉ xử lý 12 phân tử lấy từ chính placeholder này, nên mọi ngưỡng tinh chỉnh trên đó cũng không đại diện.

_From Claude Code's memory of this repo, last updated Oct 16._
