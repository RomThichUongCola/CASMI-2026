---
title: "OR-consensus (GL OR ICE) thay AND trong Arm B-Pos mở c1_0179 bad -0.441; AND (GL+FIORA) là cấu trúc bắt buộc"
author: Nguyenhuucong
date: 2026-12-06
branch: main
id: l-or-consensus-reject
scope: repo
status: active
src: agent
---

## Decided
Arm B-Pos giữ AND (cand_GL >= leader_GL) + (ΔFIORA >= 0.10) — không dùng OR-consensus (GL OR ICE): 15 swaps rw +0.00714 bad=[c1_0179 -0.441]. ICE-consensus thay GL cho phép c1_0179 lọt vì lead_ICE=None nhường cand_ICE tự do.
Zmap chung (zi/8+zg/8+zn/4+zf/4) cho pos branch: cùng 19 swaps cùng rw +0.01290 so với pos zc riêng (zi/3+zg/3+zf/3) — cell dùng zmap chung đúng, không cần pos zmap riêng.

## Tried and ruled out
- OR-consensus pos: 15 swaps, bad=[c1_0179 -0.441] — reject.
- Dual + NG-consensus thêm vào pos branch: 0 swaps — quá chặt, reject.

## Watch out
- Zmap chung có zn zeros khi ngd empty (pure_pos) → zc ~ zi/8+zg/8+zf/4; không ảnh hưởng 19 swaps.
- 19 swaps = 5 F3 (4 pure_neg + 1 dual c3_0377) + 14 pos (13 pure_pos + 1 dual? kiểm tra lại).

In the code:
- OR-consensus measurement: inline script với gl_cons/ice_cons logic
- Zmap chung variant: /tmp/k522/h19_plus_pos4.py

**Bổ sung tick 09:05 (dual consensus reject):**
- Dual-only triple-consensus (ΔNG>=0.10 + ΔFI>=0.10 + GL consensus + ng0<0.70): 0 swaps — quá chặt.
- Nới thành dual dual-consensus (ΔFI>=0.08 + ΔNG>=0.08): vẫn 0 swaps.
- Chỉ c3_0377 pass F3 đơn giản (ΔNG>=0.08 + ΔFI>=0.05, dFI=0.059 dưới 0.08) — dual chờ FIORA-ft thay đổi phân bố.
- Brain-c2 RED-GREEN-YELLOW gate cho H20 5k: GREEN (RMSE giảm + Enveda top-1 ≥22-35%) mở 100k; RED (RMSE giảm nhưng MRR/C2/C3 tụt: C1<12%/C2<32%/C3<65%) dừng — sai chuẩn hóa hoặc LR quá cao; LR warmup 5e-5..1e-4.
