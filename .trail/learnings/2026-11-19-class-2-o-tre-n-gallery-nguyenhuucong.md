---
title: "Class-2: đo trên gallery còn phổ của chính truy vấn là đo nhầm bài toán (0,19 -> 0,99 MRR)"
author: Nguyenhuucong
date: 2026-11-19
branch: main
cost: { minutes: 45, tokens: 183712 }
id: l-65e319c9
scope: repo
status: active
src: agent
touches:
  - artifacts/submitted.txt
  - kaggle/submit-tae495/PROVENANCE.md
  - kaggle/submit-tae495/casmi26-lb-0-495-network-fr-p5-tail.ipynb
  - kaggle/submit-tae495/kernel-metadata.json
  - scripts/build_tae495_variant.py
  - scripts/build_c2_timstof_dev.py
  - tests/test_build_c2_timstof_dev.py
  - docs/class2-timstof-dev.md
---

Đo Class-2 trên một gallery còn phổ của chính truy vấn thì đang đo Class-1: MRR 0,19 thành 0,99.
scripts/train_spectrum_fp_predictor.py: tập exclusion của repo đánh dấu cả gallery, nên dùng nó làm holdout xóa sạch tập train và tạo ra một model sụp trông y hệt "đặc trưng vô dụng".
scripts/eval_c2_holdout_rank1.py: trên danh sách thật của pipeline, không đặc trưng triển khai được nào thăng hạng 1 đúng.

## Decided
Mọi phép đo Class-2 từ nay phải chạy trên bộ dev timsTOF 300 truy vấn do scripts/build_c2_timstof_dev.py dựng, với mọi phổ của bất kỳ khóa dev nào bị gỡ khỏi gallery. Ngưỡng để coi một luật là đáng nộp: vượt 0,19 MRR@25 trên bộ này.
Khi train bằng scripts/train_spectrum_fp_predictor.py --holdout-query, chỉ loại đúng khóa của bộ đánh giá (300 dev + 31 proxy + truy vấn split cũ = 874 khóa), lưu ở artifacts/c2_fpds/dev_holdout.parquet.
Đóng Class-2 cho mọi cơ chế hiện có: ba instrument (dev 300 timsTOF, MassBank 248, holdout 400) cùng chỉ ra tín hiệu fingerprint không chuyển sang miền timsTOF. Chỉ còn một bộ chấm phổ→cấu trúc tốt hơn hẳn mới đáng mở lại.

## Tried and ruled out
Sắp ứng viên Class-2 theo cosine thư viện giảm dần: MRR 0,125 -> 0,036. Đáp án Class 2 không có phổ tham chiếu nên cosine đúng bằng 0, và mọi ứng viên chỉ cần có phổ là vượt mặt nó.
Trần 200 ứng viên trong cửa sổ +-10 ppm: mất 7/300 đáp án vì 246-520 cấu trúc có sai số khối lượng nhỏ hơn chen trước. Trần 500 giữ 300/300.
Dùng nguyên artifacts/external_training_exclude_keys.parquet làm --holdout-query. Cột timstof_holdout trong tệp đó đánh dấu 147.314 khóa (toàn gallery timsTOF), nên chỉ còn 352 dòng train. Model sinh ra FP gần như hằng số (13 FP khác nhau trên 300 truy vấn, Hamming trung bình 0,0006) và đọc y như "FPNet không có tín hiệu". Với 874 khóa đúng, cùng script cho 300 FP khác nhau và tín hiệu thật: blend_fp +0,062 MRR, CI [+0,029, +0,094] trên artifacts/c2_timstof_dev500/candidates.parquet.
Luật biên fingerprint trên 400 danh sách thật của holdout (133 ca đáp án ở hạng 2–8): τ=0 cho 331 lần thăng, 20 đúng (6%), CI vắt 0; τ=0,05 cho 25 lần thăng, 0 đúng. Hỗ trợ nguồn honest (engine2 + pubchem) không thăng lần nào. Khối lượng ≤3 ppm mất 0,209 MRR vì hạ 236 leader đúng.

## Watch out
Nhánh cố ý để phổ của chính truy vấn lại trong gallery cho MRR 0,9917 và top-1 0,983, đáp án hạng 1 ở 295/300. Con số này khớp với prefusion của holdout 400 (191/200), nên các mức tăng Class-2 offline cũ (union +0,027, honest +0,010, LTR +0,060) đều được đo trên một instrument đã trả lời sẵn.
FPNet hiện có (spectrum_fp_tanimoto250k_v1) đã thấy gần hết khóa timsTOF; dùng nguyên trạng sẽ tái tạo đúng cái rò rỉ này.

In the code: scripts/build_c2_timstof_dev.py, artifacts/c2_timstof_dev500/report.json, docs/class2-timstof-dev.md, tests/test_build_c2_timstof_dev.py
Lượt train 12 epoch xong trong 2,8 s là dấu hiệu tập train đã bị xóa, không phải model nhanh. Đọc dòng `rows=... holdout=... train=...` ở đầu log trước khi đọc val_tanimoto.

In the code: scripts/train_spectrum_fp_predictor.py, scripts/eval_c2_dev_policies.py, artifacts/c2_fpds/dev_holdout.parquet, docs/class2-timstof-dev.md
"Hạng nguồn tốt hơn" cho 116/127 đúng và +0,1562 MRR — đó là RÒ RỈ qua prefusion/base_tail/fusion_overflow, ba nguồn đã biết chứa cấu trúc đánh giá. Lọc về hai nguồn honest thì luật không kích hoạt lần nào.
Trên riêng 133 ca khó, luật khối lượng ≤3 ppm cho +0,25 với 66 tốt / 2 xấu; chạy toàn 400 thì mất 0,209. Luôn báo MRR toàn tập, không chỉ tập con nơi luật kích hoạt.

In the code: scripts/eval_c2_holdout_rank1.py, artifacts/c2_fpds/holdout400_pred_probs.npy, artifacts/holdout_runs/apexfull-ds-pub/, docs/class2-timstof-dev.md
