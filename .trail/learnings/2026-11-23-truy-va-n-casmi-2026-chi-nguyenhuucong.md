---
title: Truy vấn CASMI 2026 chỉ hơi giàu đỉnh hơn bể trong cửa sổ khối lượng
author: Nguyenhuucong
date: 2026-11-23
id: l-03485d4d
scope: repo
status: active
touches:
  - src/casmi/retrieval.py
  - scripts/build_index.py
  - scripts/predict_test.py
---

## Decided
Đo lại ngày 16/10/2026, sau khi phát hiện phép so đầu tiên dùng SAI NỀN.

Truy vấn của tập ẩn nằm gọn trong miền timsTOF + khối lượng trung hòa [246; 439,5].
Nền đúng để so là **bể timsTOF trong chính cửa sổ đó**, không phải toàn bộ timsTOF:

| | trung vị số đỉnh | tỉ lệ phổ > 200 đỉnh |
|---|---|---|
| truy vấn (placeholder) | 230 | 55,3% |
| nền ĐÚNG (timsTOF trong cửa sổ) | 214 | 52,4% |
| nền SAI đã dùng lần đầu (toàn bộ timsTOF) | 140 | 40,2% |

Bản ghi đầu tiên của tôi kết luận "trần `PEAK_CAP = 200` cắt lệch về phía truy
vấn" với chênh lệch 55,3% so với 40,2%. Chênh lệch thật chỉ **55,3% so với 52,4%**
— nhỏ. Nguyên nhân sai: bể timsTOF ngoài cửa sổ khối lượng chứa nhiều phổ rất thưa
đỉnh, kéo trung vị của "nền" xuống 140, trong khi không phổ nào trong số đó có thể
là truy vấn.

**Why:** Trần 200 đỉnh trong `src/casmi/retrieval.py:18` áp đối xứng cho cả chỉ mục
(`scripts/build_index.py:49`) lẫn truy vấn (`scripts/predict_test.py:52`). Vì mức
lệch chỉ ~3 điểm phần trăm, đây KHÔNG phải chỗ dư địa lớn — đừng ưu tiên nó.

## Watch out
Nếu vẫn muốn thử, nó là ablation rẻ và cô lập, nhưng kỳ vọng nhỏ.
Chỗ dư địa thật nằm ở tầng trộn kênh (xem casmi-class2-and-fusion và
casmi-test-is-placeholder).

_From Claude Code's memory of this repo, last updated Oct 16._
