---
title: "Đem GLACIER chấm ứng viên NGOÀI PubChem (nhóm đồng công thức lớn)"
author: Nguyenhuucong
date: 2026-11-23
id: l-6184e6dc
scope: repo
status: active
touches:
  - scripts/build_glf_variant.py
---

## Decided
Kênh công thức (`fch`) tìm đúng cấu trúc cho 44/68 ca Class-2 đang mất, nhưng chấm bằng
`f_comb_max` thì xếp đáp án ở **hạng trung vị 32,5/361** ⇒ chỉ +0,001 LB. Nút thắt là
**bộ chấm**, không phải độ phủ. GLACIER là bộ chấm đúng chỗ: nó chỉ có tác dụng trong
nhóm cùng công thức (casmi-glacier-only-within-formula) và mạnh nhất khi tín hiệu gốc
yếu — mà ở đây f_comb đúng hạng 1 chỉ 6,8%.

**Đo trên MassBank (44 ca)** — kernel `c2-glformula`:
f_comb top-5 0,205 / trung vị 32,5 → GLACIER **top-5 0,636 / trung vị 3,0**.

**Đo lại trên phổ timsTOF của chính cuộc thi (98 ca)** — kernel `c2-gltrain`, đây mới là
con số dùng được:

| | top-1 | top-5 | trung vị | MRR |
|---|---|---|---|---|
| f_comb | 0,010 | 0,061 | 55,0 | 0,057 |
| GLACIER | 0,071 | **0,378** | **8,0** | 0,226 |
| z-blend λ=2 | 0,122 | 0,357 | 9,0 | 0,250 |

⇒ **MassBank phóng đại 2,2×** (0,848 → 0,378): GLACIER nhớ một phần cặp phổ–cấu trúc
MassBank. Nhưng phần còn lại sau khi trừ vẫn cao gấp 6 lần f_comb. Đây là khác biệt so
với casmi-dreams-embedding-rank1-closed: DreaMS sụp hẳn khi hết ghi nhớ, GLACIER thì không.

**Chiếu lên 248 ca Class-2 có tính chi phí đẩy lùi** (chèn K=5): P=4 → +0,0021;
P=6 → +0,0103; **P=8 → +0,0135**. Với phân bố thật thì chèn SÂU tốt hơn — đáp án ở trung
vị 8, chèn nông chỉ đẩy lùi câu trả lời đúng của pipeline.

**Why:** đây là đòn duy nhất còn lại có cơ chế đo được, và nó khác mọi thứ đã đóng ở chỗ
dùng chính mô hình của pipeline nhưng trên tập ứng viên mà pipeline chưa từng thấy.

## Watch out
overlay `kaggle/fork-glf` (sinh bởi `scripts/build_glf_variant.py`).
Cổng `lib_max < 0,90` đọc từ `/kaggle/working/neural_candidate_features.parquet`.
Mọi phép đo "mô hình ngoài giỏi hơn" PHẢI chạy lại trên phổ timsTOF trước khi tin.
Xem casmi-class2-real-numbers, casmi-formula-reranker-findings.

_From Claude Code's memory of this repo, last updated Oct 31._
