---
title: "Tren nen 0.479, GLACIER khong con gia tri o bat ky vi tri nao trong 25"
author: Nguyenhuucong
date: 2026-11-03
branch: main
cost: { minutes: 1, tokens: 1697 }
id: l-a1e8562f
scope: repo
status: active
src: agent
---

## Decided
Đóng hướng GLACIER/ICEBERG trên nền 0,479. Ba lượt nộp trong một ngày qua
`scripts/build_glrr_variant.py`, `scripts/build_glswap_variant.py` và `kaggle/overlays/fwd_tiebreak_12.py`:

| vị trí áp dụng | LB |
|---|---|
| hạng 1, xếp lại top-8 vô điều kiện | 0,448 |
| hạng 1, tiebreak 1↔2 có điều kiện | 0,459 |
| hạng 2–12, khoá hạng 1 | 0,478 |
| chỉ nhóm cùng công thức | 0,479 |

Cộng thêm base-only 0,363, hạng 1 đã bị chạm 4 lần trong 2 ngày và luôn âm.

## Tried and ruled out
Đo offline đầy đủ trước mỗi lượt bằng `scripts/score_glall_probe.py` trên 248 ca Class-2 thật:
xếp lại 2–12 cho +0,0118 MRR; tiebreak 1↔2 sửa 9 / phá 4 (p≈0,27); GLACIER toàn cục sửa
14/81 ca isobar. Không con số nào dịch được sang LB.

Chi tiết đáng nhớ: **chính cơ chế tiebreak trong `fwd_tiebreak_12.py` từng cho +0,004 trên nền
0,456**. Nền 0,479 đã hấp thụ hết phần cải thiện đó; giữ cơ chế và đổi nền thì nó thành −0,020.
Một cơ chế từng đo được dương không bảo đảm còn dương sau khi nền được cải thiện.

## Watch out
Commit run KHÔNG kiểm chứng được bất cứ overlay nào đụng vào cổng `lib_max<0.9`: cả 12 phân tử
visible đều có `library_max ≥ 0,9` nên cổng loại sạch, audit trả `changed 0` ở mọi lần. Đừng đọc
"changed 0" là "code sai" — nhưng cũng đừng nộp mà không có bằng chứng offline mạnh hơn.
