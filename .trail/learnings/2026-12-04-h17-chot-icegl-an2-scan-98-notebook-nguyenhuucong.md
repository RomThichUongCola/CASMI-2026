---
title: "H17 chốt: ICEGL same-formula fusion + AN2 analog rank-2 insert; scan 98 notebook công khai (artifacts/public_notebook_scan_2026-12-04.json)"
author: Nguyenhuucong
date: 2026-12-04
branch: main
scope: repo
status: active
src: agent
touches:
  - artifacts/public_notebook_scan_2026-12-04.json
  - kaggle/overlays/fwd_tiebreak_ice.py
---

## Decided

Quyết định H17 (04/12): nền H13 v4 (0.516) + ICEBERG/GLACIER same-formula isomer fusion (rank-1-locked FUSE_KEEP1, AS355 input, lambdas 0.5/0.5, min_covered=2, top_n=25) + AN2 analog rank-2 insert (cos<0.80, ranker score >= -0.5, max 1 structure/list, never rank 1, chèn SAU consensus). Offline paired gate trên holdout trước, sau đó 1 lượt nộp. Salt tail không nộp riêng (+3/31 proxy ≈ 0 trên LB).

## Tried and ruled out

- Formula-consensus overlay (evidence_order): DROP — giá trị quy lẫn với ICE+GL trong bước 0.517→0.520 của public; ta đã có formula-partition machinery đo tốt hơn (+0.0418 proxy).
- AS355 như slot riêng: DROP — +0.001 dưới quantization 0.008; chỉ là sub-knob của ICEGL fusion.
- APRIOR/NPX rank-1 unlock, FPNet retrain, SDR/FACS/NN tail rerankers, N-1c transductive, Enveda rank-1 promotion: đều có bằng chứng âm từ public (7/7 FPNet lost; APRIOR unlock 0.459; alexchilton 42/78 arms fell) khớp các bài học của ta.

## Watch out

Công cụ workflow nhiều agent quét 98 notebook công khai đã cho bản tổng hợp có cấu trúc: trần của mọi one-knob arm là +0.006; rank 1 chiếm ~0.46 MRR còn ranks 3-25 chỉ ~0.01; hướng tăng trưởng duy nhất tương thích rank-1 protection là recall-at-rank-2 (AN2). Kết quả đầy đủ: artifacts/public_notebook_scan_2026-12-04.json.

In the code: artifacts/public_notebook_scan_2026-12-04.json (scan 98 notebooks); /tmp/k522/notebooks (98 nguồn); Antigravity agent herdr: `agy --model gemini-4-neon` (slug chữ thường, KHÔNG nhận 'Gemini 4 Neon' có khoảng trắng — sẽ fallback Hydrogen); codex herdr: `hc run codex -c 'features.plugins=false'` (proxy DeepSeek 400 khi tool name >64 ký tự).
