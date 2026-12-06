---
title: "Reranker cùng công thức: mạnh ở Class 3 (+0,09..0,15 MRR) nhưng chỉ có đất ở 2,5% phân…"
author: Nguyenhuucong
date: 2026-11-23
id: l-f285b466
scope: repo
status: active
touches:
  - scripts/rr_build_eval.py
  - scripts/rr_build_c3_eval.py
  - scripts/rr_features.py
  - scripts/rr_train.py
  - scripts/rr_offline.py
  - scripts/build_rr_measure_notebook.py
---

## Decided
**Bộ đánh giá đã dựng (giữ lại để tái dùng):**
- `scripts/rr_build_eval.py` — 3.000 ca Class 1: ứng viên = đồng phân cùng công thức trong pool.
- `scripts/rr_build_c3_eval.py` — 400 ca **Class 3 thật**: đáp án là cấu trúc Enveda-180 KHÔNG có
  trong train (198/200 có công thức trùng pool ⇒ tình huống Class 3 đúng nghĩa).
- `scripts/rr_features.py` — 13 đặc trưng mảnh cấu trúc: giải thích phổ, **mảnh bù**, **mất trung tính**.
- `scripts/rr_train.py` — LightGBM lambdarank, chia valid **theo công thức**.
- `scripts/rr_offline.py` — chạy overlay offline trên submission.csv (10 giây thay vì 21 phút GPU).

**Số đo:**
| bối cảnh | GBM vs luật v0 |
|---|---|
| Class 1 (3.000 ca) | +0,081 MRR (0,366 vs 0,284) |
| Class 3 Enveda (400 ca, 5 seed) | **+0,147 MRR** (0,420 vs 0,273), sd 0,027 |
| Class 3 timsTOF (300 ca, đáp án ẩn khỏi bể) | **+0,092 MRR** (0,517 vs 0,425) |
| Class 1 visible 400 (khoá hạng 1) | −0,0005 → **không có lợi** |

**Phát hiện quyết định:** trong danh sách 25 ứng viên của pipeline, **trung vị chỉ 1 công thức phân
biệt** — mỗi danh sách gần như bị một công thức thống trị. Chỉ **10/400 (2,5%)** ca có nhóm ≥9
đồng phân. Giao của "lib_max < 0,9" với "có nhóm ≥9 đồng phân" gần như **rỗng** trên tập visible
(kernel `casmi26-fork-rr` cho `regroups=0` dù `weak=388`). Trần đóng góp ≈ 0,01 MRR ⇒ **dưới
ngưỡng nhìn thấy của public LB**, nên KHÔNG nộp.

**Cạm bẫy đã sập:** GBM train **chỉ trên Class 1** học `f_nmatch_max` và `f_log_nsp` — hai đặc trưng
…

## Watch out
đừng nộp overlay reranker khi chưa mở rộng danh sách đồng phân. Xem
casmi-neural-consensus-frontier (nền 0,472), casmi-class3-is-the-only-lever.

**ĐO TRỰC TIẾP TRÊN HOLDOUT — 30/10/2026, kernel `kaggle/rr-measure`
(`scripts/build_rr_measure_notebook.py`).** Chạy đúng thuật toán overlay trên danh sách 25
ứng viên thật của `apexfull-ds-pub-tb5`, không tốn lượt nộp:

| | MRR trước | MRR sau | top1 trước | top1 sau |
|---|---|---|---|---|
| cả 400 | 0,830 | **0,333** | 0,718 | 0,170 |
| FULL | 0,742 | **0,346** | 0,580 | 0,175 |
| PART | 0,919 | **0,321** | 0,855 | 0,165 |
…

_From Claude Code's memory of this repo, last updated Oct 30._
