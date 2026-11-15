---
title: "Hang 1 bat kha xam pham: ba bo cham ngoai deu am tren LB"
author: Nguyenhuucong
date: 2026-11-03
branch: main
cost: { minutes: 15, tokens: 49792 }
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
Đóng toàn bộ hướng "sửa hạng 1 bằng bộ chấm ngoài". Ba lượt nộp liên tiếp trên nền 0,479:
- thứ hạng thô của engine (base-only): 0,363
- GLACIER xếp lại top-8 RRF w=0,5, cổng lib_max<0,9: 0,448
- (mốc tham chiếu) neural ở rank 1: 0,359 — số của chính dòng notebook 0,480

## Tried and ruled out
GLACIER áp TOÀN CỤC (chấm đúng 25 ứng viên đang có, không ràng buộc công thức) là câu trả lời
cho điểm mù "GLACIER chỉ xáo trong nhóm cùng công thức". Offline nó đo được +0,0118 MRR và đưa
14/81 ca lỗi isobar lên hạng 1. LB: −0,031.

Đo offline đầy đủ trước khi nộp (248 ca Class-2 thật): 163 ca không hạng 1 = 82 lỗi ĐỒNG PHÂN
(rank 1 cùng công thức) + 81 lỗi ISOBAR (rank 1 khác công thức, |Δmass| ≤ 10 ppm, trung vị
3,3 ppm). Các cách sửa khác đã thử và đều không đáng: lọc khối lượng chặt ±3 ppm (loại 52%
isobar nhưng chỉ sửa 18/248 ca, mất 7,8% coverage — trên 800k dòng train chỉ 92,2% đáp án nằm
trong ±3 ppm); chèn ứng viên từ eng_lists/pc_lists vào đuôi (+0,0002 MRR).

## Watch out
Đây là lần thứ ba trong hai ngày benchmark nội bộ lạc quan CÙNG MỘT HƯỚNG về hạng 1: holdout
400 (base 0,980 vs 0,830), enveda-180 (0,853 vs 0,538), 248 ca Class-2 (+0,0118). Cả ba đều
"dễ" ở chỗ tín hiệu thư viện mạnh. Quy tắc rút ra: **benchmark nội bộ chỉ dùng được để đo độ
phủ (recall@25) và so các biến thể KHÔNG đụng hạng 1**; mọi tuyên bố về hạng 1 phải qua LB.

Bằng chứng độc lập cùng chiều, đáng đọc trước khi thử lại: `alexchilton/casmi26-lb-0-480-neural-ensemble`
cell 1 và 23 — w_top 0,50 → 0,448, 1,00 → 0,359; mô hình riêng thay thế → 0,460; reranker đồng
phân weight 2 → 0,414; 7 lần thay FPNet tự train (offline +26,5% Tanimoto) đều thua trên LB.
