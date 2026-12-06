---
title: GLACIER/ICEBERG trong notebook CHỈ xáo lại ứng viên trong nhóm cùng công thức
author: Nguyenhuucong
date: 2026-11-23
id: l-73ccf33d
scope: repo
status: active
touches:
  - scripts/sim_rerank3.py
  - kaggle/overlays/fwd_tiebreak_12.py
  - kaggle/overlays/global_fwd_rerank.py
  - scripts/test_tiebreak_local.py
  - scripts/test_overlay_local.py
---

## Decided
`gl_fuse.rerank_multi` (chép từ `ahmedberatozer/casmi26-glacier` → `gl_fuse.py`, và
`casmi26-iceberg` → `fuse.py`) làm đúng một việc:

> "For each **formula group** among the first top_n positions with >= 2 members of which
> >= min_covered are covered by at least ONE re-scorer, the members are re-sorted by
> z(score) + Σ lam_k·z(score_k) … and put back into the **SAME positions**. Everything
> else stays put."

Tức mô hình phổ dự đoán **chỉ phá hòa trong nhóm ứng viên có cùng công thức**; nó
**không bao giờ đổi thứ tự giữa hai công thức khác nhau**.

**Hệ quả quyết định.** Lỗi hạng 1 của pipeline là một cấu trúc **khác** (Tanimoto
trung vị 0,435–0,489 với đáp án) — gần như chắc chắn khác công thức. Nên GLACIER/ICEBERG
**về nguyên tắc không thể sửa** loại lỗi đó. Đây là lý do "bật mô hình phổ dự đoán" là
hướng sai nếu giữ nguyên cách áp dụng.

Sức phân biệt của GLACIER trên rig (400 phân tử, phủ 367): khi hạng 1 sai, GLACIER xếp
đáp án **cao hơn** ở 39/89 (FULL) và 11/31 (PART), nhưng **thấp hơn** ở 36/89 và 13/31 —
tín hiệu nhiễu, phải cân bằng với tín hiệu gốc chứ không thay thế nó.

**Why:** Không ai nói rõ điều này trong notebook; dễ tưởng "mô hình phổ dự đoán" là một
kênh xếp hạng độc lập, trong khi thực tế nó là một **tie-breaker trong cùng công thức**.

## Watch out
Muốn dùng mô hình phổ dự đoán để sửa lỗi hạng 1 thì phải áp nó
**toàn cục** (xếp lại mọi ứng viên theo z(rrf) + λ·z(gl)), không giới hạn trong nhóm
công thức.

**ĐÃ ĐO (21/10) và ĐÃ HIỆN THỰC — dạng tốt nhất là PHÁ HÒA HẠNG 1↔2, không phải xếp lại
toàn cục.** Bộ mô phỏng trung thành (`scripts/sim_rerank3.py`, tự kiểm chứng hạng 1 khớp
bài thật 394/400 = 98,5%):

| cơ chế | hiệu | 95% CI | P(>0) |
|---|---|---|---|
| xếp lại toàn cục, λ=2 | +0,0182 | [+0,0012; +0,0356] | 0,983 |
| **phá hòa 1↔2, D=2,0 G=0,25** | **+0,0338** | **[+0,0175; +0,0512]** | **1,000** |
…

_From Claude Code's memory of this repo, last updated Oct 22._
