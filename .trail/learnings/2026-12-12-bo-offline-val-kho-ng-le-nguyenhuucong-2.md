---
title: "Bộ offline val không-lệch: nguồn quyết định là key14 chỉ có phổ từ nguồn nhập KHÔNG-mount (riken/pluskal/spectraverse), không phải mask train.parquet"
author: Nguyenhuucong
date: 2026-12-12
branch: main
cost: { minutes: 32, tokens: 225202 }
id: l-4288584b
scope: repo
status: active
replaces: l-6e263872
src: agent
---

## Decided
Thiết kế bộ val "đủ tổng quát" cho CASMI26 không thể tới từ masking `train.parquet`
(kit valkit của mohammedhasanabdulla chấm 0.887 trên pipeline thật 0.514 — bẫy external
libraries/priors). Số đo ngày 12/12/2026 trên data/raw/train.parquet (2.54M phổ /
275,810 key14 / 11 nguồn ingest_lib):

- Ngưỡng chống-lệch: query key14 phải có ít nhất 1 phổ từ nguồn nhập KHÔNG nằm trong
  bất kỳ mount công khai nào (extlib-gnps-full + massbankharmonized = gnps/massbank/mona)
  và KHÔNG phải enveda-180. Mount là nguyên nhân val cũ chấm C3 0.233 giả.
- Ngân sách val theo class, có lọc adduct-khớp-test (7 giá trị test thật:
  [M+H]+ 79.1% / [M-H]- 15.9% / [M+CH2O2-H]- 2.6% / [M+Na]+ 1.8% / [M+NH4]+ 0.3%):
  C1 = 2,499 keys (phổ timsTOF khớp-test của 2,538 cặp timsTOF×nguồn-khác;
  66% [M+H]+, 26% [M-H]-).
  C2 = 22,656 keys (nguồn riken/pluskal/spectraverse/msdial, key trong COCONUT
  466,617 ∪ PubChemLite 385,760 = pool 839,082).
  C3 = 40,147 keys (vắng cả hai bể; nguồn phổ: pluskal 31.5k, spectraverse 6k,
  riken 2.1k, msdial 724).
- Adduct profile lệch nguồn — phải lọc khi chọn query:
  riken 36% [M+Na]+ (test chỉ 1.8%), spectraverse 36% [M+NH4]+ (test 0.3%),
  msdial 40% [M-H]- (test 16%). pluskal sau lọc khớp nhất test (57% [M+H]+ / 26% [M-H]- /
  10% formate / 4.5% Cl), 46,415 keys có adduct khớp.
- Domain phổ: test thật median 230 đỉnh, mass window [280; 379] precursor_mz (median 329);
  timsTOF median 138 đỉnh; riken 9 đỉnh; pluskal 21; msdial 11; spectraverse 47.

## Watch out
- Không nguồn nào đạt cả hai: instrument domain của test (timsTOF) và key-leak-free
  (nghịch lý: timsTOF chỉ tồn tại trong enveda-180, và enveda-180 CHÍNH là nguồn mount
  được dùng nhiều nhất). C1 là ca ngoại lệ duy nhất: 2,538 key có cả timsTOF VÀ phổ
  nguồn-không-mount — dùng đúng phổ timsTOF của chúng làm query, gỡ mọi phổ của key
  khỏi gallery trước khi chấm.
- C2/C3 query sẽ là QTOF/Orbitrap thay vì timsTOF — chấp nhận domain-shift, bù bằng
  canary: tắt bộ sinh, hit C3 phải về 0.
- pluskal provenance chưa audit từng dòng (NIST-risk); ưu tiên riken cho quyết định nộp.
- Cách tính nhanh: filter parquet theo ingest_lib + isin vector hóa; groupby-frozenset
  chậm quá 120 s timeout.
