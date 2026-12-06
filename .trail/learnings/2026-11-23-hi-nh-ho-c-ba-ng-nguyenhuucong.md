---
title: "Hình học bảng xếp hạng: 400 phân tử, public ~124"
author: Nguyenhuucong
date: 2026-11-23
id: l-4e12395a
scope: repo
status: active
touches:
  - docs/lb-diagnosis-2026-11-18.md
---

## Decided
Đo trực tiếp từ Kaggle API ngày 25/10/2026.

**Cỡ và cách chia.** `sample_submission.csv` có **400 phân tử**. Ban tổ chức trả lời
trong thảo luận 748882: chia **public/private = 31% / 69%** ⇒ public ≈ **124 phân tử**,
private ≈ 276. Hệ quả số học: một phân tử được đưa lên hạng 1 đáng **1/124 ≈ 0,008**;
một phân tử từ hạng 2 lên hạng 1 đáng 0,004. Mọi "bước" 0,002–0,004 trong lịch sử
dòng dõi công khai là **0–1 phân tử** (khớp casmi-ladder-steps-are-noise).

**Bảng xếp hạng (25/10, 4.005 đội, hạn 14/12):**

| mốc | điểm |
|---|---|
| top 1 | 0,504 |
| top 5 | 0,493 |
| top 10 | 0,482 |
| hạng 21–40 | 0,471 – 0,468 |
| hạng ~100 | 0,466 |
| **ta** | **0,464** (nộp 25/10 12:05 UTC, ref 57629189) | = biên giới công khai |

⇒ Khoảng cách tới top 1 chỉ **~5 phân tử**. Khoảng cách tới hạng 100 là **0,75 phân tử**.
Bảng cực dày: hàng trăm đội nằm trong dải 0,460–0,470, gần như toàn bộ chạy cùng một
pipeline công khai.

**Cập nhật 28/10/2026 — bảng đã nhảy vọt, và khoảng cách KHÔNG còn là 5 phân tử:**

| mốc | điểm |
|---|---|
| top 1 (Savko) | **0,513** |
| top 2 (Oleksandr Parfionov) | 0,510 |
| pikachu / Shehab / CHU1PC | 0,499 / 0,495 / 0,495 |
| nhóm 0,484–0,490 | Paweł Biernat, JJ, deoxy, team051, democatXamer, MarvinTMB, Oliver Ford |
| **trần notebook công khai** | **0,477** (busyaprime, ghép fragment check trên thứ tự V2 + hạng 2–25 ở 0,75) |
| trần Code tab lúc 07:48 UTC 28/10 | 0,475 (Heliosli, **cần dataset riêng**, hai nguồn rỗng) |
…

## Watch out
1. Mọi chênh lệch < 0,008 là **không phân giải được** trên public. Đừng tiêu lượt nộp
   cho nó; coi 0,460 và 0,464 là bằng nhau về mặt thông tin.
2. Nền mới để phát triển là **v20 (0,464)**, không phải nhánh v465 của ta.
3. Khi chọn 2 bài cuối, nhớ private = 276 phân tử (69%) và sẽ xáo mạnh; đừng chọn theo
   max public (selection trên 124 phân tử).
4. Ghim `docker_image` của notebook nguồn: bản copy lệch môi trường từng mất >0,01
   (Aryan Awasthi, thảo luận 749908: 0,427 so với 0,441).


**Cập nhật 2026-11-15 — trần công khai 0,488, và bước 0,001 là THẬT**
…

_From Claude Code's memory of this repo, last updated Oct 29._
