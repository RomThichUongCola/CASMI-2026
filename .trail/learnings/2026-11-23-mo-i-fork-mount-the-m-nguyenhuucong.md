---
title: "Mọi fork mount thêm alexchilton/rdkit-2025-3-6-cp313 mất ~0,007–0,012 LB"
author: Nguyenhuucong
date: 2026-11-23
id: l-6dedd047
scope: repo
status: active
touches:
  - scripts/build_class2_union_variant.py
  - scripts/build_baseline_repro_notebook.py
---

## Decided
Đo trên LB ngày 2026-11-12 (nền 0,487 = notebook `casmi26-peaks-to-structures-v2`):

| biến thể | dataset RDKit thêm | overlay | điểm |
|---|---|---|---|
| `58280382` baseline_repro | không | không | **0,487** |
| `58279637` c2union_clean | có | union tail | 0,480 |
| `58265197` c2honest | có | union + honest | 0,475 |
| `58268746` c3dreams | có | kênh C3 | 0,475 |

Hai kết luận:
1. **Notebook gốc tái lập chính xác** khi copy byte-for-byte (chỉ đổi kernel id). Không có drift dữ liệu/phiên bản.
2. **Mount thêm `alexchilton/rdkit-2025-3-6-cp313` làm mất ~0,007–0,012 LB** (~1 phân tử) trên mọi fork. Nền đã có `metric/rdkit-2026-3-3-wheel`; hai wheel RDKit cùng mount làm lệch chuẩn hoá cấu trúc/InChIKey14. Đã gỡ khỏi `scripts/build_class2_union_variant.py`.

**Why:** cả một chuỗi A/B (union, honest mass prior, kênh C3) đều chạy trên nền bị trừ điểm, nên "âm 0,012" bị quy sai cho overlay. Bài học: phải kiểm nền trước khi đo overlay — 0,487 và 0,475 khác nhau đúng 1,5 phân tử, bằng độ lớn của mọi hiệu ứng ta đang tìm.

## Watch out
trước mọi A/B, kiểm `kernel-metadata.json` của bản build: `dataset_sources` phải **trùng khít** nền đã đo. Dùng `scripts/build_baseline_repro_notebook.py` làm mốc (nó assert cell text không đổi và `dataset_sources` không đổi). Không thêm wheel/dataset nào vào fork mà không đo riêng chi phí của nó. Xem casmi-lb-results-2026-11-12, casmi-lb-geometry-and-frontier.

_From Claude Code's memory of this repo, last updated Nov 12._
