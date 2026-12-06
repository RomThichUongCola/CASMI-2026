---
title: "Đo TRẦN THẬT của Class 3 trên 31 cấu trúc vắng cả bể lẫn PubChem: recall@25 = 0,161,…"
author: Nguyenhuucong
date: 2026-11-23
id: l-3689941e
scope: repo
status: active
touches:
  - scripts/build_c3proxy_notebook.py
---

## Decided
Đo ngày 30/10/2026, kernel `kaggle/ho-c3proxy`
(`scripts/build_c3proxy_notebook.py`), 0 lượt nộp.

**Tập đo là thật, không mô phỏng.** 31 cấu trúc MassBank vắng khỏi **cả** bể ứng viên
710k **lẫn** PubChem (10 ppm, cửa sổ 150–1250 Da), kèm phổ MS2 thật. Mọi thí nghiệm
Class-3 trước đây dùng phân tử train rồi xoá khỏi DB, nên đáp án là bản sao gần trùng của
hàng xóm — lạc quan ~10 lần. Xem casmi-class3-selector-is-the-bottleneck.

Dựng bằng cách thay `test.parquet` của pipeline thật (symlink `train.parquet`, không lọc).
ICE và GLACIER đều `status ok`, danh sách đầy 25 ứng viên mỗi phân tử.

| chỉ số | giá trị |
|---|---|
| recall@25 | **0,161** (5/31) |
| top1 | 0,032 (1/31) |
| top3 | 0,097 |
| MRR | 0,066 |
| phân bố hạng | 1×1, 2×3, 1×13, 1×19, **26 vắng hẳn** |

**84% phân tử Class-3 thật không có đáp án trong danh sách 25.** Không phải xếp hạng sai
— ứng viên đúng không tồn tại trong danh sách.

**Hệ quả số học:** bộ chọn HOÀN HẢO chỉ đưa MRR lớp này từ 0,066 lên 0,161 ⇒ trần
**+0,095** trên tập này, tức **+0,031 trên LB** (Class 3 ≈ 130/400), và chỉ đạt được nếu
không sai lần nào. Bộ chọn thực tế đúng 40–50% số ca có đáp án ⇒ thực tế ~+0,01.

⇒ **Đóng hướng "cải thiện bộ chọn".** Ba lượt nộp Class-3 (chèn hạng 1/2/5) đều dựa trên
giả định recall cao; số đo này giải thích tại sao chúng đều âm hoặc null.

**Giới hạn của phép đo:** 31 phân tử nên mỗi phân tử ≈ 0,032 MRR; phổ MassBank là
…

## Watch out
đừng xây bộ chọn, đừng chèn ứng viên sinh, đừng tiêu lượt nộp cho
Class 3 cho tới khi có cơ chế sinh ứng viên đạt recall ≥ 50% trên tập đo này. Ưu tiên
chuyển sang Class 2, nơi 76% phần mất điểm còn lại nằm và đáp án ĐÃ có trong danh sách
(hạng 2–3).

_From Claude Code's memory of this repo, last updated Oct 30._
