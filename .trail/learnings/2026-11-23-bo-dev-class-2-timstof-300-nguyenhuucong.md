---
title: Bộ dev Class-2 timsTOF 300 truy vấn (key-disjoint)
author: Nguyenhuucong
date: 2026-11-23
id: l-5f7caf20
scope: repo
status: active
touches:
  - scripts/build_c2_timstof_dev.py
  - docs/class2-timstof-dev.md
  - tests/test_build_c2_timstof_dev.py
  - scripts/eval_c2_rank1_margin.py
  - scripts/eval_c2_formula_gate.py
  - scripts/eval_c2_fp_on_massbank.py
  - CLAUDE.md
  - scripts/eval_c2_holdout_rank1.py
  - artifacts/c2_fpds/holdout_rank1.json
  - scripts/probe_c2_clip.py
---

## Decided
Dựng 2026-11-19 bằng `scripts/build_c2_timstof_dev.py`; artifact `artifacts/c2_timstof_dev500/`;
tài liệu `docs/class2-timstof-dev.md`; test `tests/test_build_c2_timstof_dev.py`.

**Bộ này là gì.** 300 cấu trúc timsTOF (mỗi cấu trúc một phổ), loại trừ 147.424 khóa
(Class-3 proxy, split timsTOF seed 0/1/2, 400 holdout), thứ tự chọn theo hash có seed chứ
không theo bảng chữ cái. Ứng viên = cửa sổ ±10 ppm trên bể 710k của pipeline. Mọi phổ của
**bất kỳ** khóa dev nào bị gỡ khỏi gallery, nên cosine của đáp án đúng bằng 0,0 — đúng định
nghĩa Class 2.

**Kết quả quyết định.** Nhánh trung thực đạt MRR@25 **0,1900** (công thức trước rồi khối
lượng, top-1 0,103); nhánh cố ý để lại phổ của chính truy vấn đạt **0,9917** (top-1 0,983),
đáp án hạng 1 ở **295/300 = 98,3%**. Khoảng cách rò rỉ **+0,956 MRR** (z-blend) và **+0,900**
(công thức trước). Con số 98,3% khớp với `prefusion` của holdout 400 (191/200 = 95,5%).

**Why:** Đây là lời giải thích định lượng cho việc mọi mức tăng Class-2 offline
(union +0,027, honest prior +0,010, LTR +0,060) đều về 0 trên LB. Instrument của chúng là
holdout có `prefusion`, và `prefusion` chứa đáp án ở hạng 1 vì pool/FPNet đã thấy cấu trúc
đánh giá. Không phải luật sai — là thước đo đang đo nhầm bài toán.

## Watch out
1. Bất kỳ phép đo Class-2 nào cũng phải chạy trên gallery đã gỡ phổ của chính truy vấn. Nếu
   không, con số là Class-1 và vô nghĩa.
2. Đừng bao giờ sắp ứng viên Class-2 theo cosine giảm dần: đáp án có cosine 0 nên mọi ứng
   viên chỉ cần *có* phổ là vượt mặt (MRR 0,125 → 0,036).
3. Cửa sổ ±10 ppm trên bể 710k có trung vị 100 ứng viên; trần 200 ứng viên làm mất 7/300 đáp
   án, trần 500 giữ 300/300. Đừng cap thấp.
4. Nửa còn thiếu là FPNet **khóa-disjoint**: `spectrum_fp_tanimoto250k_v1` đã thấy gần hết
   khóa timsTOF nên dùng nguyên trạng sẽ tái tạo đúng cái rò rỉ này.
…

_From Claude Code's memory of this repo, last updated Nov 20._
