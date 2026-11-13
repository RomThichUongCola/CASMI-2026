---
title: "Sinh Class 3 đóng bằng bốn phép đo, không phải bằng cảm giác"
author: Nguyenhuucong
date: 2026-11-13
branch: main
cost: { minutes: 40, tokens: 404657 }
id: l-bb5a543d
scope: repo
status: active
src: agent
touches:
  - scripts/build_pool18m_variant.py
  - scripts/build_class2_union_variant.py
  - scripts/eval_c3_truth_explainability.py
  - scripts/eval_c3_fragment_decomposability.py
  - scripts/eval_c3_pool_score_ceiling.py
  - scripts/eval_c3_isomer_discriminator.py
  - scripts/eval_c3_formula_recombination.py
  - scripts/eval_c3_half_recombination.py
  - scripts/eval_c3_peak_recombination.py
---

## Decided
Đóng hướng sinh cấu trúc cho Class 3. Muốn mở lại phải là dự án nhiều ngày theo kiến trúc liệt kê + cắt tỉa bằng fingerprint dự đoán, không phải thêm một thí nghiệm sinh.

## Tried and ruled out
Bốn đường, tất cả về 0 trên 31 ca proxy:
- sinh tự do: transformer 8M và MARLIN, recall@25 = 0
- BRICS assembly: mảnh nguyên vẹn không xuất hiện trên phổ (chỉ 20% mảnh khớp đỉnh)
- tái tổ hợp nửa phân tử không ràng buộc (scripts/eval_c3_half_recombination.py): 23/31 ca sinh được sản phẩm đúng công thức, 0/31 trúng
- tái tổ hợp ràng buộc theo đỉnh phổ (scripts/eval_c3_peak_recombination.py): thư viện 256.709 nửa, chỉ 1/31 ca sinh nổi sản phẩm, 0/31 trúng

Cơ chế: ràng buộc cứng cắt không gian thì cắt luôn đáp án; điểm mềm giữ đáp án nhưng không tìm ra trong 10^9. Bộ chấm mảnh thì mạnh thật (đáp án hạng 1 ở 12/16 ca khi đã có mặt), nên thiếu đúng một prior định hướng để xếp hạng cặp mảnh.

## Watch out
Hai bug im lặng đã tốn thời gian, cùng loại: (1) RDKit sinh dummy đồng vị [14*], thay '*'->'[H]' tạo SMILES không hợp lệ nên mọi mảnh bị loại; (2) nối hai nguyên tử dummy rồi xoá chúng thì liên kết mới bị xoá theo, cho ra 0 sản phẩm. Luôn kiểm máy ghép bằng cách tái lập phân tử từ chính hai nửa của nó trước khi chạy cả tập.

In the code:
scripts/eval_c3_truth_explainability.py (đáp án giải thích 0.843 cường độ, decoy 0.009)
scripts/eval_c3_pool_score_ceiling.py
scripts/eval_c3_isomer_discriminator.py (bộ chấm mảnh: đáp án hạng 1 12/16, giữ cấu hình mặc định)
scripts/eval_c3_half_recombination.py
scripts/eval_c3_peak_recombination.py
