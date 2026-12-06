---
title: "Đo rank-1 swap phải mô phỏng newlst thật — placeholder new=1.0 cho rw +0.03553 giả (real +0.00449, 2 bad)"
author: Nguyenhuucong
date: 2026-12-06
branch: main
id: l-no-gl-placeholder
scope: repo
status: active
src: agent
---

## Tried and ruled out
Đo Arm B-Pos không GL-gate bằng placeholder `new=1.0` khi gate pass: +0.03553 rw — FAKE. Mô phỏng rest-reorder thật: 19 swaps, rw +0.00449, bad=[c1_0179 −0.441, c1_0183 −1.0] — THẤP HƠN GL-gate (+0.00771, bad=[]). GL-gate giữ nguyên.
c1_0183: FI_leader=0.0 (không có signal) → FI không chặn; chỉ GL-gate chặn.

## Watch out
Mọi phép đo offline rank-1 swap phải mô phỏng danh sách cuối cùng đầy đủ (swap + tail-reorder + leader-recovery), không dùng placeholder — placeholder không thấy các ca bị LOẠT truth khỏi list (truth mới rank None khi swap loại leader=truth).
c1_0183 FI_leader=0.0 là dấu hiệu FIORA không score — thêm gate "FI_leader > 0" có thể chặn ca tương tự trên hidden test.

In the code:
- Real measurement: inline script với rest-reorder + leader-recovery đầy đủ
- GL-gate baseline: /tmp/k522/h19_plus_pos.py

**Bổ sung tick 10:15 (GL-gate variants REAL):**
- gl50_or_gap (cand_GL >= lead OR cand_GL > lead + 0.05): 14 swaps, rw +0.00714, bad=[c1_0179 -0.441] — tệ hơn GL>=.
- gl_any (cand_GL > 0): 19 swaps, rw +0.00449, bad=[c1_0179, c1_0183] — tệ hơn nữa.
- GL>= (cand_GL >= lead_GL) vẫn là tối ưu — giữ nguyên trong cell.
- Placeholder trap lại 1 lần: gl50_or_gap +0.02760 và gl_any +0.03553 đều FAKE từ new=1.0. Mọi phép đo phải REAL.
