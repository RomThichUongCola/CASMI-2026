---
title: DreaMS embedding tai xep hang hang 1 tren kenh thu vien
author: Nguyenhuucong
date: 2026-10-29
branch: main
cost: { minutes: 644, tokens: 6763746 }
touches:
  - ".python-version"
  - CLAUDE.md
  - artifacts/adversarial_importance.csv
  - artifacts/adversarial_query_profile.csv
  - artifacts/adversarial_run.log
  - artifacts/adversarial_summary.csv
  - artifacts/aggregation_seed0.csv
  - artifacts/analog_bins.npz
  - artifacts/channel_scores_decoy0.pkl
  - artifacts/channel_scores_molf30.pkl
---

## Decided
Đóng hướng dùng DreaMS embedding để quyết định hạng 1 trên Class 1 (PART của holdout).
Đo trên 92 phân tử: pipeline hiện tại top1 0,935 / MRR 0,967; DreaMS top1 0,772 / MRR 0,837;
cosine thô 0,533 / 0,641. DreaMS sửa 1 ca pipeline sai nhưng phá 16 ca pipeline đang đúng.

## Tried and ruled out
- So kênh mới với **cosine thô** là so với đối thủ giả: cosine thô kém pipeline hơn 40 điểm
  top1 ở Class 1. Mọi kênh mới phải so với pipeline đầy đủ (`apexfull-ds-pub-tb5`).
- Khoá tra embedding `(InChIKey14, precursor_mz, adduct)` không duy nhất — mọi phổ cùng phân
  tử cùng adduct trùng precursor_mz, gộp về một vector, cho top1 0,907 rò rỉ. Phải khoá theo
  `train_idx` (chỉ số dòng thật của train.parquet, cộng dồn TRƯỚC khi lọc).

## Watch out
`kaggle kernels status` trả `KernelWorkerStatus.RUNNING` viết hoa — vòng chờ so khớp chữ
thường sẽ thoát ngay và tưởng kernel xong. Luôn `tr 'A-Z' 'a-z'` trước khi so.
Submission dùng dấu `;` phân tách 25 SMILES, không phải khoảng trắng.
