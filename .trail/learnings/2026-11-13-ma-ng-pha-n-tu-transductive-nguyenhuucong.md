---
title: "Mạng phân tử transductive N-1c không đổi được hạng 1 ở cấu hình an toàn, và có hại khi đủ mạnh để đổi"
author: Nguyenhuucong
date: 2026-11-13
branch: main
cost: { minutes: 9, tokens: 247956 }
id: l-7d0791c2
scope: repo
status: active
src: agent
touches:
  - docs/high-score-frontier-diff-2026-11-13.md
  - docs/holdout-diagnosis-400.md
  - scripts/build_dual_tier_overlay_variant.py
  - scripts/build_v80_ensemble_variant.py
  - scripts/diagnose_holdout_400.py
---

## Decided
Đóng cơ chế N-1c (mạng tương đồng phổ giữa các truy vấn test, xếp lại bằng điểm lân cận). Đo bắt cặp trên 400 phân tử holdout với danh sách ứng viên THẬT, KHÔNG tiêu lượt nộp.

Kết quả quét lambda (nền MRR 0,805211):
  lam=0,25 (bản gốc): +0,000174, CI [-0,000868, +0,001424], đổi hạng 1 = 0, tốt/xấu = 2/3
  lam=0,5           : -0,002210, đổi hạng 1 = 8,  tốt/xấu = 7/14
  lam=1,0           : -0,026907, đổi hạng 1 = 46, tốt/xấu = 13/44

Tức cấu hình an toàn của nó là cấu hình không làm gì (136 danh sách bị xáo, 0 lần đổi người đứng đầu); cấu hình đủ mạnh để chạm hạng 1 thì thua nặng.

## Tried and ruled out
- Tin con số +0,004 của notebook công khai (v589 0,484 -> analyticaobscura 0,488): đó là so sánh CHÉO hai notebook, dưới bước lượng tử LB 0,008. Phép đo bắt cặp cho thấy nó không chạm hạng 1.
- Tăng lambda để lấy thêm: làm tệ đi, 44 xấu / 13 tốt ở lambda=1,0.

## Watch out
Đừng đọc log công khai của notebook thi đấu như bằng chứng về overlay: log `kaggle kernels logs` là lượt FAST COMMIT, chạy trên SMILES giả, nên các dòng audit kiểu "Tier1=0/Tier2=0/Tier3=0" là vô nghĩa. Log của lượt chấm điểm ẩn không truy cập được, và `kernels list` không có trường điểm (kể cả --format json).

In the code:
- scripts/eval_n1c_holdout.py (extract phổ theo row group từ data/raw/train.parquet để không OOM; 2,5 triệu hàng)
- artifacts/n1c_holdout/report.json, per_molecule.csv
- docs/n1c-transductive-network.md
- Mạng dựng lại: 392 phân tử có phổ, 136 có hàng xóm, 120 cạnh (lần chạy thật: 391/114/109)
