---
title: "GL-leader gate chặt hơn là no-op; FI_leader 0.45 là margin an toàn có 18 swaps cùng rw"
author: Nguyenhuucong
date: 2026-12-06
branch: main
id: l-gl50-fi45
scope: repo
status: active
src: agent
---

## Decided
Arm B-Pos giữ gate GL_leader < 0.70: thí nghiệm < 0.50 cho cùng đúng 14 swaps cùng reweighted +0.00771 — không ca nào trong dải GL_leader 0.50-0.70 đi qua gate còn lại (ΔFIORA>=0.10 là bộ lọc thực sự). Không cần chỉnh.
FI_leader=0.45 giữ làm margin an toàn cho H20 (FIORA-ft): 18 swaps, cùng rw +0.00771, bad=[] — khi FIORA fine-tuned có corr khác với zero-shot, nới lên 0.45 không thêm rủi ro offline; 0.60 thì sinh bad c1_0178.

## Tried and ruled out
GL_leader 0.50: no-op (cùng 14 swaps) — reject.
ICE-consensus thêm vào Arm B-Pos: 5 swaps cùng rw — quá chặt (đã ghi ở learning trước), reject.

## Watch out
NH4 audit sâu: 12/23 NH4 mols trên val có truth KHÔNG ranked (recall gap C2/C3) — NH4 là vấn đề recall trước rank; chỉ GL 1/23, ICE 0. FIORA-proxy NH4 chỉ đáng làm nếu nó nâng recall, không chỉ rank.
FIORA-proxy NH4/Na/K/formate script sẵn sàng trên vast `/workspace/fiora_train/fiora_nh4_proxy.py` (mode map NH4/Na/K→[M+H]+, formate→[M-H]-) — chờ GPU probe H20 xong.

In the code:
- Sweep: /tmp/k522/arm_b_pos_gl50.py (GL 0.50 variant), /tmp/k522/arm_b_pos_g2.py (FI 0.45/0.60)
- NH4 audit: đếm GL/ICE coverage + truth-ranked từ neggl_ens_scores.json + h17_gate/{ice,gl}_out.json
