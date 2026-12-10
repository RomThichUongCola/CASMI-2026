# Bài toán CASMI-2026

Cuộc thi Kaggle **`enveda-CASMI26-molecule-id-mass-spectra`** — Code Competition, deadline
**2026-12-14**. Metric **MRR@25**: cho phổ MS/MS của một phân tử chưa biết, trả về danh sách
tối đa 25 SMILES ứng viên; điểm của một phân tử là nghịch đảo hạng của ứng viên đầu tiên
whose InChIKey14 tautomer-standardised trùng đáp án.

## Cấu trúc dữ liệu

- `data/raw/train.parquet` — phổ train: `molecule_id`, `key` (InChIKey14), `smiles`,
  `precursor_mz`, `adduct`, `instrument`, MS/MS (dạng m/z + intensity arrays).
- `data/raw/test.parquet` — 1213 visible rows (placeholder copy từ train); khi chấm,
  Kaggle thay bằng tập ẩn 400 phân tử. Bảy adduct, tất cả đơn phân (79% [M+H]+,
  16% [M-H]-), không dimer — khác phân phối train timsTOF (28,7% dimer).
- 400 phân tử ẩn chia ba Class: 1 (có phổ tham chiếu trong train), 2 (cấu trúc trong
  bể ứng viên cuộc thi), 3 (cấu trúc vắng cả bể lẫn thư viện công khai).
- Public LB ~124/400 phân tử; 1 phân tử ≈ 0.008 điểm; nhiễu ±0.002.

## Ba Class và số liệu đã đo

| Class | Bản chất | Số liệu |
|---|---|---|
| 1 | có phổ tham chiếu trong train | đóng — veto mảnh, trần +0.003 LB |
| 2 | cấu trúc trong bể ứng viên | MRR 0.454 trên 248 case thật; ≤ +0.001 LB |
| 3 | vắng bể + thư viện | recall@25 0.161 trên 31-case proxy; nút thắt là SINH ứng viên |

## Luật cuộc thi

- **Code competition**: test bị thay khi chấm; mọi kênh keyed theo `molecule_id` visible
  là no-op trên tập ẩn.
- 5 nộp/ngày, reset 17:00 UTC, không cộng dồn; hàng đợi chấm 3–6 h/lượt.
- Dữ liệu ngoài: NIST và mô hình/dataset dẫn xuất từ NIST bị loại; danh sách nguồn
  được phép xem `docs/research/external-ms-data-search.md`.
- Weights MARLIN CC BY-NC 4.0 — không phân phối lại; MIST (MIT) host cho phép
  (discussion 757307) nhưng không transfer.

## Kênh pipeline hiện tại (nền 0.531)

1. Engine v3.6/v1 candidate build từ phổ + bể ứng viên (materialise từ base64 blob + pin SHA-256).
2. Fusion + ICEBERG/GLACIER channels + parent-spectrum reranking.
3. Neural rank-1 swap (base `sanpier/casmi26-lb-0-531-neural-rank-1-swap`).
4. H20d OOF stacker (6 features, LogisticRegression(C=0.05)) + ConsSwap.

Điểm LB nền: **0.531** (base sanpier + H20d: tổng +0.0305 reweighted offline).
