---
title: "Mo hinh sinh pho thanh SMILES: recall@25 bang 0"
author: Nguyenhuucong
date: 2026-10-31
branch: main
cost: { minutes: 12, tokens: 48303 }
touches:
  - ".python-version"
  - ".serena/.gitignore"
  - ".serena/project.yml"
  - CLAUDE.md
  - artifacts/adversarial_importance.csv
  - artifacts/adversarial_query_profile.csv
  - artifacts/adversarial_run.log
  - artifacts/adversarial_summary.csv
  - artifacts/aggregation_seed0.csv
  - artifacts/analog_bins.npz
---

## Decided
Đóng hướng sinh SMILES từ phổ bằng transformer nhỏ. Đo trên 31 cấu trúc Class-3 thật
(vắng cả bể 710k lẫn PubChem): recall@25 = 0,000, top-1 = 0. Cổng đăng ký trước là 0,35;
pipeline hiện tại (gen + parent-rank) đạt 0,161.

## Tried and ruled out
- Dữ liệu: `train.parquet` có `normalized_smiles` + 2,54 triệu phổ timsTOF (đúng miền) →
  khử trùng theo inchikey14 còn 165.851 cấu trúc, train hết trong 40 giây đọc.
- Mô hình 8,0M tham số (4+4 lớp, d=256), phổ chia 2.000 bin, beam 25, tăng cường bỏ đỉnh
  ngẫu nhiên (giữ 25–100%) để mô phỏng phổ Q-TOF thưa.
- 12 epoch: loss 1,083 → 0,535. Mô hình HỌC được phân phối SMILES, nhưng không sinh được
  cấu trúc của phân tử cụ thể từ phổ của nó — 0/30 vào top-25, không phải "gần đúng".

## Watch out
Tập eval là sản phẩm tự nhiên lớn: SMILES trung vị 68 ký tự, 13/31 dài hơn 78, tối đa 287.
Đặt MAXLEN=80 sẽ cắt cụt 42% tập eval NGAY TỪ THIẾT KẾ — kiểm độ dài nhãn trước khi chọn
max_len. Và ước lượng chi phí: 8M tham số × 12 epoch chỉ mất 26 phút trên T4; thất bại ở đây
là thất bại của phương pháp, không phải thiếu compute, nên đừng "thử lại với nhiều epoch hơn"
mà không đổi kiến trúc.
