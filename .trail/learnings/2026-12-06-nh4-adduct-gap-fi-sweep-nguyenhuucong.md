---
title: "Adduct gap NH4/Na/K: vùng no-evidence trên val; FI_leader sweep 0.30 optimum; kozykappa/ozertuu đều là parallax variants"
author: Nguyenhuucong
date: 2026-12-06
branch: main
id: l-nh4-gap
scope: repo
status: active
src: agent
---

## Decided
FI_leader sweep trên Arm B-Pos: 0.30 = 14 swaps rw +0.00771 bad=[] (optimum); 0.45 = 18 swaps cùng rw (an toàn, dùng khi cần dư địa); 0.60 = 19 swaps rw tụt +0.00507 (bad c1_0178 -1.0). Chốt 0.30.
Vùng adduct [M+NH4]+ (23/400 val, ~21% của LB công khai 124), [M+Na]+ (10), [M+K]+ (4): FIORA zero-shot gần như chấm không (1/23, 4/10, 0/4), NegGL ngd 1/23/0/10/0/4, ICE 0 — gần như toàn bộ chỉ có GL (10/10 Na, 1/23 NH4). Đây là vùng no-evidence, có thể là một phần chênh với teams 0.55+.

## Tried and ruled out
- FI_leader>0.45: tăng số swap nhưng không tăng rw, ≥0.60 sinh bad. Reject.
- Kozykappa "Beyond 0.524" và ozertuu "Dual-Neural & Physical Isomer": cả 2 đều là Spectral Parallax variants (parallax + V66AG + analog + ICE+GL fusion) — f524 của ta đã có cùng base, không có layer mới để fork.
- Notebook công khai 0.545+: không tồn tại — các teams đó private.

## Watch out
- Đo NH4→[M+H]+ proxy (FIORA mode map) là lỗ hổng đáng đo trước khi nộp cuối; formate proxy tương tự đã đo 2/18.
- LB cụm 0.54-0.575 đông đúc (19 teams ≥ 0.54); ta 0.522, cần nhiều bước nhỏ hơn 1 nhảy lớn.
- Kemaloban disclosure: FIORA-PosNeg 5-fold fine-tune + DreaMS-GINE; nếu host rule chặt về v4g/pubchem-tier, chuẩn bị Slot 2 clean-room là bắt buộc (brain-c2).

In the code:
- Offline sweep: /tmp/k522/arm_b_pos_g.py (mốc FI_leader), /tmp/k522/arm_b_pos_g2.py (0.45/0.60)
- Adduct coverage audit: dùng /tmp/k522/neggl_ens_scores.json + h17_gate/ice_out.json + gl_out.json + fiora_scores.json
- Kozykappa diff: /tmp/k522/kozy_src/casmi26-beyond-0-524-late-stage-rerank-tuning.ipynb cell 0 (Variant C share 1.0) + cell 16 (dual-mode mass sync — đã có trong f524)

**Bổ sung tick 08:15-08:20 UTC:**
- GL leader<0.50 gate: cùng 14 swaps cùng rw như 0.70 — không ca nào ở dải GL 0.50-0.70 được swap; gate GL 0.70 giữ nguyên.
- NH4 audit sâu: 12/23 NH4 mols có truth KHÔNG ranked (C2/C3 recall gap) — NH4 là vấn đề recall trước rank; GL chỉ 1/23, ICE 0. FIORA-proxy NH4 chỉ đáng làm nếu nó nâng recall (cần test mode [M]+ vì formate proxy đã cho 2/18).
- FIORA-proxy NH4/Na/K/formate script sẵn sàng trên vast `/workspace/fiora_train/fiora_nh4_proxy.py` — chờ GPU probe H20 xong.

**Bổ sung tick 09:15:**
- FIORA NH4/Na/K/formate proxy script chạy trên vast (55 mols × 25 cands); kết quả cho biết proxy có nâng recall NH4 không.
- Dual-only triple-consensus + dual dual-consensus: 0 swaps cả 2 — quá chặt (c3_0377 dFI=0.059 dưới 0.08). Dual chờ FIORA-ft thay đổi phân bố.
