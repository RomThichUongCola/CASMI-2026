---
title: "C1 pos gain chỉ từ 1 ca (c1_0164) với GL+FIORA đồng thuận; GL-gate giữ nguyên trong Arm B-Pos"
author: Nguyenhuucong
date: 2026-12-06
branch: main
id: l-c1-gain-source
scope: repo
status: active
src: agent
---

## Decided
Arm B-Pos: chỉ 1 ca C1 (c1_0164) mang gain +0.5 — cand_GL=0.571 > lead_GL=0.274 (GL+FIORA đồng thuận mạnh, truth rank 2→1); c1_0179 cand_GL=0.353 > lead_GL=0.313 (neutral, không bad). GL gate (cand_GL >= lead_GL) giữ nguyên trong pos branch là điều kiện AND bắt buộc — FIORA không lật đơn phương khi GL phản đối.
Ma trận LB tối nay (H18 17h vs H19 22h vs f524) định hướng kế hoạch H20: nếu H19 > H18 > f524 → push H20 blend 0.5/0.5 trên v230; nếu H19 < H18 → tách slot, pos branch thêm ICE-consensus thứ 3 (đã đo: 5 swaps cùng rw — low-variance config).

## Tried and ruled out
Không có gì mới tick này — cấu hình Arm B-Pos giữ nguyên.

## Watch out
H20 fine-tune FIORA đã fix 4 bug trên vast script (SMILES col, int_list list, matches return None, model.to(DEV)) — probe 500 rows đang build FragmentationTree ~0.4s/row; cần dedup theo canonical SMILES + ProcessPool trước khi nhân lên 100k+100k.

In the code:
- C1 source audit: /tmp/k522/h19_plus_pos.py + inline check 2 ca C1
- Ma trận LB: /tmp/k522/h19_plus_pos.py (rw +0.01290) vs h19_guards_ens.py (+0.00519) vs armf_f2replay.py (+0.0070)
- H20: vast /workspace/fiora_train/finetune_h20.py
