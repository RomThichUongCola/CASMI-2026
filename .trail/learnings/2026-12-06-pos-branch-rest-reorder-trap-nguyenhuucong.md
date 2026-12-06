---
title: "Cell pos branch rest_order=sorted(zc) đẩy truth c1_0179 khỏi top-25 (bad −0.447); SWAP-ONLY rest theo index order là tối ưu"
author: Nguyenhuucong
date: 2026-12-06
branch: main
id: l-pos-rest-trap
scope: repo
status: active
src: agent
---

## Decided
Cell H19 pos branch phải SWAP-ONLY: rest_order = [p for p in movable if p != alt] (index order, KHÔNG sort theo zc). Offline cell-exact: sorted rest → 18 swaps +0.01278 bad=[c1_0179 −0.447]; swap-only → 18 swaps +0.01334 bad=[] — swap-only TỐT HƠN và không bad.
Arm B/F3 giữ rest_order theo zmap (đã đo an toàn offline). Chỉ pos branch cần swap-only.
Report +0.01290 bad=[] trước đó là của measurement script dùng rest_order KHÔNG sorted (giữ index) — offline đúng, cell dùng sorted — đ consequently c1_0179 bad trên kernel.

## Tried and ruled out
Rest-reorder theo zc trong pos branch: +0.01278 nhưng bad c1_0179 −0.447 — reject.
Pair-fix (swap slot 0↔alt, leader cũ ở slot alt): rw thấp hơn — reject.

## Watch out
Tail-reorder có thể đẩy truth khỏi top-25 nếu truth zc thấp trong nhóm cùng formula — luôn đo cell-exact với rest_order giống cell thật; measurement script phải giống hệt cell.
H19 v2 trên Kaggle (pushed 07:45) dùng rest-reorder sorted → c1_0179 risk bad trên LB slot 22h. Cần push v4 (swap-only) trước khi H19 v2 chạy.
Slot 22h nếu không kịp push v4: chấp nhận −0.44/400 = −0.0011 LB (vẫn net +0.0107 với 18 swaps) — không catastrophic.

In the code:
- Cell: /tmp/k522/cell_h19_final.py — pos branch "rest_order = [p for p in movable if p != alt]"
- Cell-exact measurements: /tmp/k522/h19_cell_exact2.py (sorted, bad) + h19_cell_exact3.py (swap-only, bad=[])
