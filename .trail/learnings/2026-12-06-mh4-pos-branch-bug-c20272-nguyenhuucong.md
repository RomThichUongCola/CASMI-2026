---
title: "ok_mh4 chỉ áp cho neg branch; pos branch không cần mh4; c2_0272 dFI=0.096 là bad trap vì truth ở leader"
author: Nguyenhuucong
date: 2026-12-06
branch: main
id: l-mh4-pos-bug
scope: repo
status: active
src: agent
---

## Decided
`ok_mh4` (đếm [M-H]- fragment peaks) chỉ áp cho Arm B/F3 (neg branch). Pos branch KHÔNG cần mh4 filter — vì mh4_of() chỉ đếm negative-adduct peaks nên mọi ca pure_pos có mh4=0; nếu áp nhầm thì toàn bộ 14 pos swaps biến mất (0 swaps thay vì 14).
ΔFIORA >= 0.10 là chốt an toàn: 0.08 thêm c2_0272 (dFI=0.096, truth đang ở rank 1) với bad -0.667 khi dùng pair-fix; ΔFI=0.08 với rest-reorder cho +0.02760 offline là ảo (đến từ khác biệt mh4 filter).
Rest-reorder (cell hiện tại) cho 19 swaps rw +0.01290 bad=[]; pair-fix (swap slot 0↔alt, leader cũ ở slot alt) cho 19 swaps rw +0.01102 bad=[] — rest-reorder vẫn tối ưu.

## Tried and ruled out
- mh4 filter trên pos branch: 0 swaps — loại 14 ca pos có thể giúp.
- ΔFI>=0.08: thêm c2_0272 bad -0.667 — reject.
- Pair-fix mode: rw thấp hơn rest-reorder (+0.01102 vs +0.01290) — reject.

## Watch out
- mh4_of() chỉ đếm peaks với adduct [M-H]-; mọi ca pure_pos trả 0 → dùng cho neg branch only.
- Swap có thể loại truth nếu truth đang ở leader slot — c2_0272 dFI=0.096 là gần-0.10 trap: gate ΔFI=0.10 chặn nó nhưng chỉ tia; nếu H20 FIORA-ft thay đổi ΔFI phân bố cần audit riêng các ca có truth ở leader.

In the code:
- Offline: /tmp/k522/h19_plus_pos.py (rest-reorder +0.01290), pair-fix inline script (+0.01102)
- Cell: /tmp/k522/cell_h19_final.py — pos branch không mh4, ΔFI>=0.10, rest-reorder theo zmap chung

**Bổ sung tick 08:35:**
- Cell H19 pos_ok thiếu `not is_pn` (redundant vì GL leader<0.70 + GL>0 loại pure_neg nhưng nên thêm cho chắc) — đã patch + sync notebook 08:35; push H19 v3 bị block 2-slot (sẽ push khi slot trống).
- Đo pair-fix mode chi tiết: 19 swaps rw +0.01102 bad=[] (dFI=0.10); dFI=0.08 → 20 swaps bad=[c2_0272 -0.667]. Rest-reorder cell vẫn tối ưu.

**Bổ sung tick 09:45 (c2_0272 đã bị chặn):**
- c2_0272 (truth ở leader, dFI=0.096) KHÔNG vào 14 pos swaps vì FI_leader=0.484 > 0.30 chặn — trap đã được phòng bởi chính gate FI_leader<0.30. Không cần gate thêm.
- H19 v3 (not is_pn + FI>0) vẫn chờ push — H19 v2 trên Kaggle thiếu 2 guards redundant; offline chênh 0 ca trong 14 swaps chính thức.
