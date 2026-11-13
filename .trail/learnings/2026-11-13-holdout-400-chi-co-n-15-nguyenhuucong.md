---
title: Holdout 400 chỉ còn 15 phân tử đo được; phần còn lại là bể tĩnh nhớ sẵn đáp án
author: Nguyenhuucong
date: 2026-11-13
branch: main
cost: { minutes: 23, tokens: 139144 }
id: l-539d9d03
scope: repo
status: active
src: agent
---

## Decided
Chẩn đoán holdout 400 phân tử h0 được chốt là: toàn bộ phần mất là XẾP HẠNG (0/400 không phủ), nhưng thước đo chỉ còn dùng được cho Class 2 ở 1 phân tử, nên Class 2 phải đo trên miền 248 truy vấn MassBank thật.

Số đo: `prefusion` xếp đáp án hạng 1 cho 191/200 FULL, `base_tail` cho 199/200 FULL; kênh động duy nhất `engine2` chỉ phủ 1/200 FULL. Tập sạch (đáp án không ở hạng 1 trong hai bể tĩnh) chỉ còn n = 15, gồm 14 PART + 1 FULL; trên đó pipeline đạt MRR 0,7356.

Overlay đang làm đúng việc: trên 15 phân tử sạch nó nâng MRR 0,4611 -> 0,7356, trên 385 phân tử rò rỉ nó hạ 0,9753 -> 0,8079, và 126 trong 127 ca bị đẩy xuống là phân tử rò rỉ. Vì vậy con số "prefusion = 0,9560" và "oracle theo nguồn = 0,9879" KHÔNG phải headroom.

## Tried and ruled out
- Đọc 0,9560 / 0,9879 như cơ hội cải thiện: đó là phần thưởng học thuộc, cùng cơ chế đã cho base_tail 0,98 trên holdout nhưng 0,363 trên LB.
- Sửa bằng bộ chấm đồng phân: 124/133 ca sai là cùng công thức, nhưng Tanimoto trung vị chỉ 0,449 và chỉ 21 ca >= 0,7 — trần khoảng +0,05 holdout, đã bị LB bác.
- Kênh PubChem và fusion_overflow: chứa đáp án 0/400 (kiểm cả pc_keys thô lẫn InChIKey14 chuẩn hóa tautomer), không đóng góp gì trên holdout này.

## Watch out
Mọi holdout dựng mới phải loại cấu trúc đánh giá khỏi bể tĩnh và FPNet, rồi kiểm bằng chính script chẩn đoán: hai cột `prefusion@1` và `base_tail@1` phải về gần 0. Nếu không, MRR đo được là MRR của bể, không phải của pipeline.

In the code:
- scripts/diagnose_holdout_400.py --run-dir artifacts/holdout_runs/apexfull-ds-pub --results artifacts/holdout_e2e_ho_apexfull_ds_pub.csv --out artifacts/holdout_diag_400
- Script tự kiểm chứng chéo: tính lại hạng từ submission.csv, phải lệch 0 hàng và MRR tái lập 0,8052.
- artifacts/holdout_diag_400/per_molecule.csv, report.json
- docs/holdout-diagnosis-400.md
