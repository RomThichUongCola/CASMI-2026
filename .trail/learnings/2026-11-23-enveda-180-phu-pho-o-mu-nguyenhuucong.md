---
title: Enveda-180 phủ phổ ở mức nào và ngưỡng khớp đúng là bao nhiêu
author: Nguyenhuucong
date: 2026-11-23
id: l-1f74db1b
scope: repo
status: active
touches:
  - scripts/enveda_visible400.py
---

## Decided
Enveda‑180 (Zenodo 21346580, CC‑BY‑4.0, host cho phép) có 1.162.062 phổ / 184.057 cấu trúc.
**Về cấu trúc nó gần như là tập con của train**: 180.341/184.057 cấu trúc đã có phổ train
(`artifacts/datasets/id_folds/structures.parquet`), chỉ **3.716** là mới — nên đòn bẩy thật
chỉ nằm ở 2% đó, cộng với việc phổ Enveda là *phép đo khác* cho cùng cấu trúc.

**Vì sao khớp gần mà không tuyệt đối:** toàn bộ release là **Q‑TOF**, còn phổ cuộc thi là
**timsTOF** — 41/41 phổ của 12 phân tử smoke đều thuộc `ingest_lib = enveda-180` nhưng đo trên
máy khác. Cùng hợp chất, khác phép đo ⇒ entropy similarity thường 0,94–0,99 chứ không phải 1,0.
Đừng kỳ vọng khớp 1,0; và cũng đừng vì thế mà hạ ngưỡng xuống quá thấp.

**Đường cong ĐÚNG phải dùng** (`scripts/enveda_visible400.py`, 400 phân tử của chính tệp
test công khai, cấu trúc thật khôi phục 400/400 bằng khớp mảng phổ với train, lấy **max trên
cả 3 phổ/phân tử** đúng như overlay):

| ngưỡng | độ phủ | precision |
|---|---|---|
| 0,80 | 92,5% | 0,978 |
| 0,85 | 91,0% | 0,984 |
| 0,90 | 88,2% | 0,986 |
| 0,93 | 84,0% | 0,985 |
| 0,95 | 70,5% | 0,986 |
| 0,99 | 10,0% | 1,000 |

Bảng 120 phổ cũ (dưới đây) lấy **1 phổ/phân tử** nên **đánh giá thấp độ phủ** — đừng dùng
nó để chọn ngưỡng, chỉ dùng để biết hình dạng đường cong.

| ngưỡng | độ phủ | precision |
|---|---|---|
| 0,99 | 5,0% | 1,000 |
| 0,95 | 22,5% | 1,000 |
| 0,93 | 30,8% | 0,973 |
| 0,90 | 45,8% | 0,945 |
…

## Watch out
bất kỳ cổng khớp phổ ngoài nào cũng phải hiệu chuẩn offline bằng phổ train
có khoá thật TRƯỚC khi tiêu lượt nộp — bảng precision/coverage ở trên là bản đồ cho cổng đó.
Chèn hạng 2 không đáng: ca sai duy nhất của nền đã nằm sẵn ở hạng 2, nên giá trị nằm ở việc
đè hạng 1. Xem casmi-class3-is-the-only-lever, casmi-data-facts,
casmi-library-channel-coverage.

_From Claude Code's memory of this repo, last updated Oct 26._
