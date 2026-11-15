---
title: "Kiem chung overlay: ba kieu no-op im lang da gap"
author: Nguyenhuucong
date: 2026-10-29
branch: main
cost: { minutes: 21, tokens: 185564 }
touches:
  - ".python-version"
  - CLAUDE.md
  - artifacts/adversarial_importance.csv
  - artifacts/adversarial_query_profile.csv
  - artifacts/adversarial_run.log
  - artifacts/adversarial_summary.csv
  - artifacts/aggregation_seed0.csv
  - artifacts/analog_bins.npz
  - artifacts/c3r1_out/__pycache__/frag_rescore._emit_components-81.py313.1.nbc
  - artifacts/c3r1_out/__pycache__/frag_rescore._emit_components-81.py313.2.nbc
---

## Watch out
Ba kiểu no-op im lặng đã gặp trong một ngày, cả ba đều "chạy xong không lỗi":
1. `pad `Chem.CalcMolFormula` không tồn tại trong RDKit (phải `rdMolDescriptors.CalcMolFormula`,
   hoặc `F.CalcMolFormula` khi import rr_features_runtime). Nằm trong `try/except` nên trả None
   cho MỌI ứng viên → 0 nhóm → `changed: 0` kèm thời gian chạy 5 giây cho 400 phân tử.
2. Overlay chạy trong chế độ commit smoke: pipeline chỉ xếp hạng 12 phân tử visible, phần còn lại
   là placeholder 1 ứng viên. Audit commit **không kiểm chứng được** overlay cần ≥2 ứng viên
   cùng công thức. `rows: 0` ở đó không phải lỗi overlay.
3. `try/except` quanh `CalcMolFormula`/`frag_info` biến lỗi lập trình thành "không có dữ liệu".

## Decided
Mọi kernel đo overlay phải in bộ đếm (`groups2`, `frag_none`, `scored`) và `assert scored > 0`
SAU khi ghi JSON. Thời gian chạy bất thường nhanh là dấu hiệu, không phải tin tốt.
