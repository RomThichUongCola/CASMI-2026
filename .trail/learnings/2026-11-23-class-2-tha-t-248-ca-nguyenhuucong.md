---
title: "Class 2 thật (248 cấu trúc MassBank có trong PubChem): recall@25 0,726, top1 0,343, MRR…"
author: Nguyenhuucong
date: 2026-11-23
id: l-30a7dd5b
scope: repo
status: active
touches:
  - artifacts/c2proxy_diag.csv
---

## Decided
Đo ngày 30–31/10/2026, kernel `kaggle/ho-c2proxy` và `kaggle/c2-formula-ret`,
0 lượt nộp. Tập: **248 cấu trúc MassBank thật có trong PubChem, không có phổ trong train**
— Class 2 đúng nghĩa, không mô phỏng.

| | holdout (FULL) | **Class 2 thật** |
|---|---|---|
| recall@25 | 99,5% | **72,6%** (180/248) |
| top1 | 0,580 | **0,343** |
| top3 | — | 0,532 |
| MRR | 0,742 | **0,454** |

⇒ **Holdout lạc quan 1,63 lần ở Class 2.** Mọi kết luận đo trên holdout cho Class 2 phải
chia cho ~1,6; và các cơ chế bị holdout bác có thể không bị dữ liệu thật bác. Nhưng reranker
cùng công thức bị bác lại lần hai trên dữ liệu thật: MRR 0,454 → **0,293**, top1 0,343 →
0,169 (`scripts/rr_eval_c22_local.py`). Nên hướng đó đóng thật.

**Chẩn đoán 68 ca vắng đáp án** (`artifacts/c2proxy_diag.csv`): 11 ca kênh PubChem có mà
không thăng hạng; **55 ca không kênh nào có**. Cả 68 đều **không** nằm trong bể 710k. Tỉ lệ
mất rải đều 27% trên mọi adduct, cả hai chế độ ion, mọi khối lượng — không phải lỗi đường
ống, mà là độ chính xác của bộ xếp hạng PubChem (nó lọc bằng vân tay dự đoán rồi giữ top-25
trong cửa sổ ±10 ppm có **trung vị ~10.000 cấu trúc**).

**Kênh "lọc công thức trước" (kernel `c2-formula-ret`):** quét cửa sổ, giữ cấu trúc trùng
công thức với truy vấn (trung vị 203 đồng phân, 361 ở nhóm đang mất), xếp bằng `f_comb_max`.

| | tất cả | 68 ca mất | 180 ca đã có |
|---|---|---|---|
| tìm thấy đáp án | 194/248 (78%) | **44/68 (65%)** | 150 |
| vào top-25 | 0,608 | 0,455 | 0,653 |
…

## Watch out
Class 2 chỉ mở ra nếu có bộ chấm spectrum↔structure **tốt hơn hẳn** cho bài
toán xếp hạng ~100–360 đồng phân cùng công thức (kênh công thức cho recall 78% nên bài toán
xếp hạng là hợp lệ; hiện `f_comb_max` chỉ đúng top-1 0,068). Đừng thêm kênh, đừng trộn thêm,
đừng chèn thêm. Xem casmi-class3-real-ceiling và casmi-ranking-not-coverage.

_From Claude Code's memory of this repo, last updated Oct 31._
