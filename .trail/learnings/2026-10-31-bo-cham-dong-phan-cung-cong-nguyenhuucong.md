---
title: "Bo cham dong phan cung cong thuc: da dong sau 3 phien ban"
author: Nguyenhuucong
date: 2026-10-31
branch: main
cost: { minutes: 113, tokens: 1122251 }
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
Đóng hướng "đặc trưng mảnh phổ + GBM" cho bài toán xếp hạng đồng phân cùng công thức.
Huấn luyện trên 84.959 phổ MassBank thật (parse từ artifacts/datasets/massbank/repo, đóng gói
thành dataset `cngnguynhuuz/casmi26-massbank-all`), kiểm định trên 248 cấu trúc Class-2 thật
với ứng viên lọc công thức từ PubChem.
Kết quả: top-1 0,191 (cổng đăng ký trước là 0,30), thua heuristic `f_comb_max` 0,263.
Trộn vào danh sách pipeline: +0,0040 MRR trên Class-2 ⇒ +0,0013 LB, dưới nhiễu.

## Tried and ruled out
- 4.000 truy vấn × 32 ứng viên = 62.600 cặp, 3.280 nhóm, 18 đặc trưng, LightGBM lambdarank.
- Đặc trưng `f_dm` (|khối lượng ứng viên − nm_q|) dùng `precursor_mz` ở train và `neutral_mass`
  ở eval → mô hình học đúng đặc trưng hỏng. Bỏ đi: top-1 0,170 → 0,191. Vẫn dưới cổng.

## Watch out
Baseline `f_comb_max` trên tập này **bị chi phối bởi hoà điểm**: phần lớn trong ~200 ứng viên
cùng bằng 0 vì không khớp mảnh phổ nào. Hai lần chạy với CÙNG tập ứng viên mỗi phân tử cho
hạng-1 là 16 ca và 51 ca (khác nhau 103/194). Mọi so sánh trên tập này phải **phá hoà xác
định** (sai khối lượng, rồi SMILES), nếu không con số chỉ phản ánh thứ tự danh sách.
Dấu hiệu nhận ra: số ứng viên mỗi phân tử giống nhau mà hạng lệch hàng loạt.
