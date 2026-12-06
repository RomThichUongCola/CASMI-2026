---
title: "Luật truy hồi phổ train (thăng hạng 1 khi cosine ≥ 0,97) đã đóng"
author: Nguyenhuucong
date: 2026-11-23
id: l-2e4024d8
scope: repo
status: active
touches:
  - docs/trainret-calibration-2026-11-17.md
---

## Decided
Hướng "lấy phổ gần nhất từ `train.parquet` rồi đẩy cấu trúc của nó lên hạng 1" (ô 26 của
notebook công khai `gloriachen0816/casmi26-0510-trainret`) đã đo xong 2026-11-17 và phải coi
là ĐÓNG. Chi tiết: `docs/trainret-calibration-2026-11-17.md`.

Ba số chặn đường quay lại:
- Precision tại cosine ≥ 0,97 là **0,897** [0,890; 0,904] trên 20.000 truy vấn train; tại
  0,99 là 0,939. Không ngưỡng nào đạt cổng 0,95 đã đăng ký trước.
- Replay nguyên văn ô đó trên holdout 400 phân tử với hạng thật: **0 phân tử tốt lên, 65 xấu
  đi**, Δ MRR −0,077. Lọc bỏ truy vấn dimer (tập ẩn không có dimer) còn −0,005, vẫn 0 ca tốt.
- **Ô 26 đó là mã chết**: `def _insert(...)` nằm trong comment cùng dòng, thân của nó bị hút
  vào vòng thu thập truy vấn và đọc biến `new` chưa gán → NameError → `try/except` ngoài giữ
  nguyên `submission.csv`. Nên nó đóng góp 0 vào điểm 0,510, và khoảng 0,492 so với 0,510
  KHÔNG phải do thiếu tầng này.

**Why:** cosine cao không đồng nghĩa đúng — lớp sai (cấu trúc khác cùng tiền chất) sinh ra
chính các cosine cao nhất, còn hai lần đo thật của cùng chất tản ra ở 0,85-0,95 vì sai số đo
là thật. Vì thế tăng ngưỡng chỉ lọc vào đúng lớp sai; độ chính xác *giảm* khi cosine tăng
(0,900 → 0,692 → 0,633 theo ba dải). Trên holdout, 62,4% lần can thiệp là no-op vì cấu trúc
lấy về đã nằm sẵn trong danh sách ứng viên — pipeline đã có đáp án, luật chỉ đổi chỗ.

## Watch out
đừng xây overlay này và đừng chép nó từ notebook công khai. Đừng quét ngưỡng
cosine trên LB để tìm lại. Quay lại chỉ khi có bộ phân biệt *khác cosine* tách được "cùng
chất đo lại" khỏi "cấu trúc khác cùng tiền chất" — và chín họ đặc trưng chọn đã thất bại
(xem casmi-c3-edit-head-closed). Bẫy dụng cụ đi kèm: mọi holdout dựng từ train đều rò rỉ
cho luật này, phải loại đúng hàng phổ của truy vấn nhưng giữ các phổ khác của cùng chất.

_From Claude Code's memory of this repo, last updated Nov 17._
