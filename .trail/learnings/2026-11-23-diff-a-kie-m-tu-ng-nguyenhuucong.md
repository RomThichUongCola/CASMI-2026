---
title: "Diff ĐÃ KIỂM từng ô giữa notebook của ta (v7c, 0,441) và bản dẫn đầu công khai (v465,…"
author: Nguyenhuucong
date: 2026-11-23
id: l-9aa4f4ae
scope: repo
status: active
touches:
  - kaggle/casmi26-v7c-e006-fraggap.ipynb
  - artifacts/public_nb/guhongbin_casmi26-v465-v15-pop015/casmi26-v465-v15-pop015.ipynb
  - scripts/build_submission_notebook.py
---

## Decided
So `kaggle/casmi26-v7c-e006-fraggap.ipynb` (34 ô) với
`artifacts/public_nb/guhongbin_casmi26-v465-v15-pop015/casmi26-v465-v15-pop015.ipynb` (35 ô),
ngày 19/10/2026. **28/34 ô giống hệt từng ký tự.** Sáu ô khác:

| ô | thay đổi | loại |
|---|---|---|
| 0 | markdown tiêu đề | không tính |
| **7** | `POP_LAM, POP_UNION = 0.25, 200` → **`0.15, 200`** | một hằng số (kênh PubChem) |
| **12** | thêm khối nạp **PubChemLite CC0** (`pubchemlite_fp.npy`…) vào bể engine 2 | thêm nguồn ứng viên |
| **21** | **+1164 dòng** — N1A: GLACIER trên proxy [M+NH4]+ / [M-H2O+H]+ | mở rộng phạm vi mô hình |
| **23** | `or (rel > 250.0)` → **`or (rel > 150.0)`** | một hằng số (luật thăng hạng) |
| **34** | **ô mới** — E2R2: chèn ứng viên hạng 2 của engine 2 vào hạng 2 danh sách cuối | hậu xử lý tự chứa |

Ngoài mã: đổi dataset `prvsiyan/chebi-lipidmaps-casmi26` →
`sergiomalv/casmi-chebi-lmsd-structures`. Đã kiểm bằng `kaggle datasets files`: cùng tên tệp
`bio_fp.npy`/`bio_mass.npy`/`bio_meta.pkl`, cùng định dạng, chỉ khác cỡ — 54,4 MB (63k cấu
trúc) vs 85,3 MB (98k). Notebook tìm bằng `find("bio_fp.npy")` nên **không phải sửa mã**.

**THANG ĐO ĐÃ KIỂM CHỨNG BẰNG API KAGGLE** (`varshithakolupuri/casmi26-13-steps-to-0-456-what-each-one-added`
đọc điểm thật của từng notebook qua API, không phải số trong tên):

| bước | điểm | hiệu |
|---|---|---|
| v7c-e006-fraggap — **bản của ta** | 0,441 | |
| v11-e2rank2-rel150 (E2R2 **+** rel>150) | 0,446 | +0,005 |
…

## Watch out
Mỗi thay đổi một lượt nộp trên nền v7c để quy được công, theo thứ tự:
ô 23 → dataset → ô 34 → ô 7 → (ô 12, ô 21 đắt hơn, sau). Khi áp ô 34, dùng nguyên văn ô 34
của v465: nó có `try/except` khôi phục `submission.csv` nên hỏng thì thoái hoá thành no-op.
Đừng khớp biến theo tên — xem bài học trong casmi-null-sweep-scope-error.

_From Claude Code's memory of this repo, last updated Oct 21._
