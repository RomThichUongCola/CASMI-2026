---
title: "Duong cong vi tri chen Class-3 day du: moi vi tri deu am"
author: Nguyenhuucong
date: 2026-10-30
branch: main
cost: { minutes: 28, tokens: 550621 }
touches:
  - ".python-version"
  - CLAUDE.md
  - artifacts/adversarial_importance.csv
  - artifacts/adversarial_query_profile.csv
  - artifacts/adversarial_run.log
  - artifacts/adversarial_summary.csv
  - artifacts/aggregation_seed0.csv
  - artifacts/analog_bins.npz
  - artifacts/c3g2_out/c3_rank_channel.json
  - artifacts/c3g2_out/casmi26-fork-c3g2.log
---

## Decided
Đóng hẳn hướng chèn ứng viên SINH RA để sửa thứ hạng. Nền 0,477, ba điểm đo trên LB:
- chèn hạng 1, không cổng: 0,327 (−0,150)
- chèn hạng 2, cổng "phải cùng công thức với hạng-1": 0,469 (−0,008)
- chèn hạng 5, không cổng: 0,477 (0,000)

Cổng công thức thu hẹp thiệt hại 18 lần nhưng không bao giờ thành dương. Mô hình giải thích
được cả ba: generator hầu như không chọn đúng, nên chèn chỉ là dịch danh sách xuống.

## Tried and ruled out
Cùng ngày, bốn cơ chế khác bị đo là âm hoặc vô hiệu, tất cả bằng số chứ không bằng trực giác:
- DreaMS embedding ở hạng 1: 0,772 vs pipeline 0,935 (sửa 1 ca, phá 16).
- Lật hạng 1↔2 theo GLACIER: d_gl âm ở 97/116 ca pipeline ĐÚNG, chỉ 15/36 ca sai.
- Lật theo độ tin RRF: ca đúng có d[RRF] trung vị 0,48, ca sai 1,32 — tín hiệu ngược.
- Reranker cùng công thức trên danh sách 25 thật: MRR 0,830 → 0,333; thua ở mọi cỡ nhóm
  (nhóm ≥6: 0,131 vs 0,579).

## Watch out
Đừng so một kênh mới với **cosine thô** — cosine thô kém pipeline 40 điểm top1 ở Class 1,
nên mọi thứ đều "thắng" nó. Luôn so với pipeline đầy đủ trên holdout.
