---
title: "DreaMS embedding tái xếp hạng hạng 1 trên kênh thư viện: thắng cosine thô 22 điểm nhưng…"
author: Nguyenhuucong
date: 2026-11-23
id: l-24455c63
scope: repo
status: active
touches:
  - scripts/build_dreams_notebook.py
---

## Decided
Đo ngày 29/10/2026, kernel `kaggle/dreams-ret` v3 (`scripts/build_dreams_notebook.py`), trên
92 phân tử PART của holdout mà kernel kịp đo (giới hạn 2600 s), cùng tập truy vấn, cùng bể
ứng viên theo cửa sổ khối lượng ±30 ppm, chỉ đổi cách đo tương đồng:

| cách đo | top1 | MRR |
|---|---|---|
| **pipeline hiện tại** (`apexfull-ds-pub-tb5`) | **0,935** | **0,967** |
| DreaMS embedding 1024 chiều | 0,772 | 0,837 |
| cosine thô (đỉnh phổ, 10 ppm) | 0,533 | 0,641 |

DreaMS sửa 1 ca pipeline sai và phá 16 ca pipeline đang đúng. **1 đổi 16 ⇒ không dùng.**

**Bẫy đã mắc:** lần đầu tôi đọc 0,772 là "thắng lớn" vì so với **cosine thô**. Cosine thô
không phải đối thủ — pipeline là thư viện + analog + trộn consensus + phá hòa, và ở Class 1
nó đã đúng hạng 1 tới 93,5%. **Mọi kênh mới phải so với pipeline, không so với một kênh con.**

**Rò rỉ đã mắc và đã sửa (bản 2):** tra embedding bằng khoá `(InChIKey14, precursor_mz,
adduct)` — khoá này KHÔNG duy nhất, mọi phổ cùng phân tử cùng adduct trùng precursor_mz nên
gộp về một vector, cho top1 0,907 giả tạo. Bản 3 khoá theo `train_idx`, kèm phép tự kiểm so
`idx.inchikey14[train_idx]` với InChIKey14 của dòng đang xét: khớp 1695/1698, lệch 0.

**Why:** đây là lần thứ ba một mô hình học bị đưa lên hạng 1 và bị đo là kém hơn pipeline
(xem casmi-neural-consensus-frontier, casmi-tiebreak-lb-results: `w_top=1,0` rơi
0,472 → 0,359). Phạm vi chỉ Class 1 — Class 2/3 không có phổ tham chiếu để truy hồi.

## Watch out
đừng thử lại embedding/thư viện phổ ở rank 1 trên Class 1. Nếu còn dùng
DreaMS thì chỉ ở vai trò tín hiệu phụ cho ranks 2–25, nơi trần lợi ích ~0,05/phân tử và đã
đo là không cứu được ca nào ngoài ca hạng 1 đã sai.

_From Claude Code's memory of this repo, last updated Oct 29._
