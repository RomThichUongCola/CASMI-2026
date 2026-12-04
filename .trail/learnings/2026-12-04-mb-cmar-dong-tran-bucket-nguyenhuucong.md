---
title: "MB-CMAR đóng: trần bucket 4/37 chặn trước việc sửa ranking (scripts/train_c3_crossmass_blind.py)"
author: Nguyenhuucong
date: 2026-12-04
branch: main
scope: repo
status: active
src: agent
touches:
  - scripts/train_c3_crossmass_blind.py
  - artifacts/c3_crossmass_bench/missed37.parquet
---

## Decided

Dừng toàn bộ nhánh MB-CMAR (mass-blind cross-mass analog retriever, `scripts/train_c3_crossmass_blind.py`) sau 3 run + 3 phép kiểm soát, vì trần bucket chặn trước việc sửa ranking: bucket ±0.5 Da quanh khối lượng thật của 37 query missed (`artifacts/c3_crossmass_bench/missed37.parquet`) chỉ chứa ứng viên Tanimoto trung bình 0.31 (median), chỉ 4/37 query có ứng viên ≥ 0.55 — dù ranking hoàn hảo, trần tuyệt đối của "retrieval narrowed theo khối lượng" là 4/37, không đủ điều kiện tích hợp.

## Tried and ruled out

- v4 (baseline): loss 5.5→2.6, 37-ca retrieval phẳng ~0.14-0.20, hits20=1/37.
- v2 (+256 negs, 25% đồng phân cùng khối lượng): loss 5.4→4.4, retrieval vẫn phẳng 0.16-0.18.
- v3 (`--tan-floor 0`, bỏ sàn Tanimoto 0.35 trong soft-target): loss 5.87, retrieval 0.187→0.189 (phẳng).
- Zero-check (phổ thật vs phổ zero trên checkpoint ep2): +0.062 ± 0.082, 0/37 giống nhau → encoder KHÔNG collapse, phổ thật được mã hoá.
- Spearman-check (cosine embedding vs Tanimoto thật, trong bucket cùng khối lượng): query train 0.507/0.534 (n=123) nhưng global gộp 0.086; trên 37 query test: mean 0.268, median 0.450.
- Bucket-oracle-mass eval trên 37 query: 0.196, hits20=0 — narrowing theo khối lượng không cứu.
- Bucket-diag: trần Tanimoto thật trong bucket chỉ median 0.308 (4/37 ≥ 0.55); rank cosine của ứng viên tốt nhất median 322/1292; Spearman test 0.27-0.45 vs train 0.53 (generalization gap thật).

## Watch out

Hai mode thất bại của contrastive spectrum-structure retrieval cần phân biệt trước khi can thiệp — phép thử rẻ (zero-check ~11s + spearman-check ~14s) tránh đốt GPU không cần thiết:
- "Collapse": embedding phổ-zero ≈ phổ-thật. Chữa: đổi hàm loss/input representation (pattern của encoder-decoder generator).
- "Overfit-to-train-modal-similarity": loss↓ đều, zero-check ≠ 0, Spearman train cao (~0.53) nhưng test thấp (~0.27-0.45) và retrieval phẳng. Đổi loss/negative sampling KHÔNG chữa được — nguyên nhân là trần ứng viên trong bucket, không phải lỗi ranking (pattern của v2/v3).

Trần 4/37 chỉ tính cho bucket ±0.5 Da quanh khối lượng GT. Bucket rộng hơn (±1 Da) trần cao hơn nhưng cosine test đã tệ (rank median 322). Nhánh chỉ đáng quay lại nếu có nguồn ứng viên mới (sinh cấu trúc từ công thức + fingerprint predictor) — tức quay về kênh retrieval-plus-edit hoặc formula-conditioned pretrained generator, không phải sửa MB-CMAR.

In the code: `scripts/train_c3_crossmass_blind.py` (flag `--tan-floor` mới); Vast /workspace/mb_cmar_v{1,2,3}, /workspace/{zero_check,spearman_check,bucket_eval,bucket_diag}.py; 37-ca benchmark `artifacts/c3_crossmass_bench/missed37.parquet`.
