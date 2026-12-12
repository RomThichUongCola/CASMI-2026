---
title: "Bộ offline val không-lệch: nguồn quyết định là key14 chỉ có phổ từ nguồn nhập KHÔNG-mount (riken/pluskal/spectraverse), không phải mask train.parquet"
author: Nguyenhuucong
date: 2026-12-12
branch: main
cost: { minutes: 37, tokens: 173332 }
id: l-6e263872
scope: repo
status: active
src: agent
---

## Decided
Thiết kế bộ val "đủ tổng quát" cho CASMI26 không thể tới từ masking `train.parquet`
(kit valkit của mohammedhasanabdulla chấm 0.887 trên pipeline thật 0.514 — bẫy external
libraries/priors). Kết quả dò đĩa ngày 12/12/2026:

- 275,810 key14 trong train, 11 nguồn ingest_lib. Bảng ánh xạ nguồn → độc lập với mount:
  mount công khai mà mọi notebook mạnh đều gắn = extlib-gnps-full + massbankharmonized
  (ingest_lib gnps/massbank/mona) + COCONUT/PubChemLite (bể ứng viên).
- Sources KHÔNG có trong bất kỳ mount nào: riken (1,487 excl-key, QTOF/Orbitrap/qTof,
  median 51 phổ/key), pluskal_ms2 (28,7k excl-key, Orbitrap), msdial (566), spectraverse
  (9,631), masaryk (12).
- timsTOF domain của test thật = 183,191 keys có phổ timsTOF; 180,653 chỉ từ enveda-180,
  2,538 có thêm phổ nguồn khác.
- Ngân sách val theo class nếu lấy key14 có phổ nguồn-không-mount làm query:
  Class 1 (query timsTOF, đáp án có ref timsTOF trong gallery) = 2,538 keys / 16,050 phổ.
  Class 2 (query nguồn-khác, đáp án trong COCONUT 466k hoặc PubChemLite 385k) = 35,842 keys.
  Class 3 (query nguồn-khác, đáp án vắng cả COCONUT lẫn PubChemLite) = 54,881 keys
  (39,540 nếu chỉ đếm key có ít nhất 1 phổ từ nguồn không-mount; nguồn phổ của nhóm này
  là pluskal 31.5k / spectraverse 6k / riken 2.1k / msdial 724).

## Watch out
- 31-key class3_proxy CŨ nằm hoàn toàn ngoài train (0/31 có phổ trong train) — bộ mới này
  khác đó: query LẤY TỪ train nên phải gỡ phổ của query khỏi mọi gallery/ưu tiên truy vấn
  trước khi chấm (đây chính là chỗ val 400-mol cũ chấm C3 0.233 giả — hit đã có sẵn ở
  stage reference vì key nằm trong MassBank mount).
- pluskal_ms2 là nguồn Orbitrap; chưa xác minh provenance từng dòng (NIST-risk);
  dùng phổ RIKEN/RIKEN-converted cho QTOF domain an toàn hơn provenance.
- Đừng học NHẬN ĐỊNH class từ COCONUT/PubChemLite rồi dùng chính chúng làm bể ứng viên
  mà không gỡ key query — vét cạn bằng InChIKey14 trước khi chấm MRR.

## In the code
- Đo bằng: pandas đọc data/raw/train.parquet groupby inchikey14 × ingest_lib;
  COCONUT official_key14 (466,617 unique), PubChemLite ik14 (385,760 unique).
- Kết quả số trong .trail learning này; script dựng bộ val chưa viết.
