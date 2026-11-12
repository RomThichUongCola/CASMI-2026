---
title: Cổng loại ứng viên theo mức giải thích mảnh không cứu được Class 1
author: Nguyenhuucong
date: 2026-11-12
branch: main
cost: { minutes: 6, tokens: 40163 }
id: l-544b3c69
scope: repo
status: active
src: agent
touches:
  - scripts/eval_class1_fragment_veto.py
---

## Decided
Class 1 đóng. Thay vì tune trọng số cho bộ chấm mảnh, đã thử một luật quyết định khác: loại/đẩy xuống ứng viên có phần cường độ được giải thích thấp hơn ngưỡng tau.

## Tried and ruled out
Veto theo `frag_rescore.score_molecule` trên 400 phân tử Class-1, chọn tau bằng cross-fitting (chọn trên nửa này, áp lên nửa kia) để không tự lừa bằng tune.
Kết quả: veto dMRR -0.0023 CI95 [-0.0070, 0.0000]; biến thể chỉ xét hạng 1 -0.0013 [-0.0037, 0.0000].
Trên toàn lưới tau, số hạng được cải thiện luôn ít hơn số hạng bị phá (tại tau 0.25-0.30: 1 lên, 10-14 xuống). Cross-fitting chọn tau nhỏ nhất ở cả hai nửa, tức ngoài mẫu luật tốt nhất là khi gần như không làm gì.
Lý do: điểm giải thích mảnh hào phóng với mọi ứng viên cùng công thức (0.2-0.5 cường độ), nên nó hạ cả đáp án đúng. Và chỉ 7/60 lỗi hạng 1 là đồng phân gần, nên hướng "sửa lỗi đồng phân" nhắm sai cơ chế.

## Watch out
Đừng mở lại Class 1 bằng reranker/học máy hay bằng cách thêm số hạng mảnh vào điểm số. Trần tuyệt đối của Class 1 là 0.151 (điểm probe thư viện-thuần), nên phần sửa đồng phân hoàn hảo chỉ đáng khoảng +0.003 LB, dưới ngưỡng nhiễu 0.008.
Một luật có hiệu lực thật (66-265 phân tử đổi thứ tự) vẫn có thể vô dụng - hãy báo cáo cả số ca đổi thứ tự để phân biệt "âm" với "không chạy".

In the code:
scripts/eval_class1_fragment_veto.py (luật + giao thức cross-fitted, bootstrap CI)
src/casmi/frag_rescore.py::score_molecule (điểm giải thích mảnh 0-1)
artifacts/class1_fragment_veto/report.json
artifacts/class1_400_max.csv (danh sách top-25 tái sử dụng, không chạy lại truy hồi)
