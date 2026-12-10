# Dữ liệu MS/MS ngoài cuộc thi cho Class 3

Ngày kiểm tra: 2026-11-10.

Mục tiêu là tìm thêm cặp phổ MS/MS thực nghiệm - cấu trúc cho generator
Class 3, ưu tiên timsTOF/QTOF, nhưng không làm rò rỉ Class-3 proxy hoặc các
split timsTOF dùng để đánh giá. Tài liệu này ghi lại nguồn, giấy phép, phạm vi
và quyết định sử dụng; chưa có kết luận nào dựa trên việc train thêm.

## Kết luận ngắn

1. **Enveda-180 public là nguồn ưu tiên số một cho mass conditioning, không
   phải để tạo exact hit.** Public có thêm 3.717 InChIKey14 / 14.341 phổ so
   với train, nhưng thí nghiệm marginal đã chạy không tạo được Recall@25 trên
   holdout. Đây vẫn là phần gần domain timsTOF nhất trong các nguồn đã kiểm
   tra.
2. **FragHub March 2026 POS/NEG là nguồn thực nghiệm bổ sung tốt.** POS mới có
   thêm 20.033 key so với snapshot FragHub cũ; NEG đóng góp 84.380 key hợp lệ
   chưa có trong train.
3. **SpectraVerse và MSnLib gần như đã nằm trong train.** Chỉ còn 496 và 56
   key ngoài train, nên giá trị biên thấp.
4. **GeMS/MassIVE chưa phải nguồn supervision trực tiếp.** Chúng quá lớn,
   thiếu nhãn cấu trúc hoặc cần lọc provenance rất mạnh.
5. **Không dùng `Wilhelmlab/timsTOF-ms2`.** Đó là dữ liệu peptide/proteomics
   timsTOF, không phải small molecule như bài toán CASMI.
6. **Open MS/MS và MassBank mới không tạo transfer cho timsTOF.** Open MS/MS
   đã được train matched và bị loại vì giảm MRR trên cả hai split timsTOF;
   MassBank exact-match chỉ là upper bound có leakage trên proxy. Audit
   Kaggle đầy đủ ở `docs/kaggle-external-data-research.md`.

## Quy tắc chống rò rỉ

- `artifacts/class3_proxy.parquet` chỉ dùng để đánh giá, không bao giờ train.
- Tập loại trừ chung là
  `artifacts/external_training_exclude_keys.parquet`, gồm 147.345 key:
  - 31 key Class-3 proxy;
  - union query + gallery của timsTOF seed 0 và seed 1, tổng 147.314 key.
- Khi tạo tập "novel only", loại thêm toàn bộ 275.810 key đã có trong
  `data/raw/train.parquet`.
- `test.parquet` công khai là placeholder dựng từ train, không phải nhãn của
  hidden test. Không được suy luận rằng key trong nguồn public là đáp án test.
- Các bảng bên dưới phân biệt rõ **raw**, **đã chuẩn hóa** và **novel so với
  train**; không cộng các con số này như cùng một tập.

## Nguồn đã tải và kiểm chứng

| Nguồn | File local | Dung lượng | Checksum | Giấy phép | Quyết định |
|---|---|---:|---|---|---|
| FragHub March 2026 POS CSV | `data/external/fraghub/POS_LC_Mars2026_csv.zip` | 744.030.488 | MD5 `98f99ecbbae6805254720b17dd4cdc4e`; SHA-256 `7453a445fa5fb0750e3f55a390fea93e41f3a1bca5c4ea6261209b26578e46c9` | CC BY 4.0 | dùng làm external supervision |
| FragHub March 2026 NEG CSV | `data/external/fraghub/NEG_LC_Mars2026_csv.zip` | 178.962.247 | MD5 `27c8feeac6d361f8b76ec1eb717ffbe6`; SHA-256 `456593b928ca9278dfef11ebcfa5c241c60dbebe376f72400cb884f9208ede07` | CC BY 4.0 | dùng làm external supervision |
| Enveda-180 filtered | `artifacts/datasets/enveda180/enveda-180-filtered.parquet.gz` | 366.300.248 | MD5 `8a802a360735c9c330c5a1fbf75f00f2`; SHA-256 `f75d97dd6c946fd5b641337d018408839f2a00fe62c0cc0c92aa7e88a0bb8182` | CC BY 4.0 | ưu tiên audit, dùng phần novel |
| SpectraVerse 1.0.1 | `data/external/spectraverse/spectraverse-1.0.1.csv.gz` | 24.918.125 | MD5 `74d0fe6ba36d09684a157cc180b23c50`; SHA-256 `6cb7d311642bd9c22577a8cbe5514fbb3068cb5b3428fed090234d7f6c46bdbb` | CC BY 4.0 | giá trị biên thấp |
| MSnLib MS2 filtered | `data/external/msnlib/msnlib_ms2.parquet` | 134.616.523 | MD5 `58a9aa63d2ef395ca8fb9745cf3a43e3`; SHA-256 `52332fc203bca4eb3e003f0cf9fd763c81fc2509ebaac29b3656bd4e6e04e4e6` | CC BY 4.0 | giá trị biên thấp |
| GNPS cleaned library snapshot 2026-07-17 | `data/external/gnps/ALL_GNPS_cleaned_2026-07-17.csv` | 471.257.140 | MD5 `3f8e8b93d2d96e84a5a127640904d12e`; SHA-256 `1bde980c38f3821763842cd9109d004442440aa5617771cac24c3c3a46a6974f` | GNPS attribution/provenance | nguồn phụ, cần khử trùng lặp |

Nguồn chính thức:

- FragHub: <https://zenodo.org/records/18888110>
- Enveda-180: <https://zenodo.org/records/21346580>
- SpectraVerse: <https://zenodo.org/records/17870921>
- MSnLib filtered: <https://zenodo.org/records/23494858>
- GNPS library: <https://gnps2.org/>
- MassSpecGym: <https://huggingface.co/datasets/roman-bushuiev/MassSpecGym>

## Enveda-180 public

Public parquet có 1.175.202 phổ, 184.088 InChIKey14 và 184.944 full
InChIKey/SMILES. Train có 1.154.969 dòng Enveda, 183.191 key.

Phần public chưa có trong train:

| Chỉ số | Giá trị |
|---|---:|
| InChIKey14 mới | 3.717 |
| Full InChIKey/SMILES mới | 3.720 |
| Phổ | 14.341 |
| Phổ có >= 5 đỉnh | 14.002 |
| Phổ có >= 10 đỉnh | 11.793 |
| Formula | 1.846 |
| Precursor median | 319,17 Da |
| Precursor trong 200-500 Da | 13.947 phổ |
| Multi-component SMILES | 0 |
| Có PubChem CID | 3.561 phổ; 10.780 phổ không có |
| Trùng candidate pool hiện tại | 0 key |
| Trùng COCONUT | 0 key |
| Trùng Class-3 proxy | 0 key |
| Trùng timsTOF evaluator union | 0 key |

Điểm quan trọng: phần novel này **không nằm trong candidate pool hiện tại**,
không phải chỉ là cấu trúc PubChem/COCONUT đã biết. Vì vậy nó vừa có thể làm
supervision cho generator, vừa là bài kiểm tra candidate coverage cần đo riêng.

Metadata upstream mô tả instrument theo họ Q-TOF; trong cuộc thi, các dòng
`ingest_lib` thuộc Enveda được ánh xạ sang timsTOF. Khi chuyển sang schema
generator phải ghi rõ policy instrument, không trộn lẫn hai nhãn trong cùng
một thí nghiệm.

Output audit:

- `artifacts/external_ms_data_audit.json`
- `artifacts/enveda_public_external_audit.json`
- `artifacts/enveda_public_leakage_audit.json`
- `artifacts/enveda_public_missing_rows.parquet`

### Chuyển sang generator và thí nghiệm marginal

`scripts/prepare_enveda_train.py` đã chuyển phần public novel sang schema
generator: 14.001 phổ / 3.705 key, instrument policy `timsTOF`. Hai key còn
lại bị loại do peak list/SMILES không đạt điều kiện chuẩn hóa.

Thí nghiệm paired trên 400 key Enveda giữ riêng cho thấy external data:

- không tăng Recall@25 hoặc MRR: cả baseline và external đều `0`;
- giảm median min mass error từ `383,30 Da` xuống `3,00 Da`;
- tăng số query có candidate trong 0,1 Da từ `0/400` lên `61/400`;
- không chuyển được sang Class-3 proxy MassBank; mass error proxy xấu hơn.

Chi tiết và cấu hình:
`docs/enveda-external-experiment.md`.

## FragHub March 2026

### POS

CSV có 1.480.786 dòng. Sau khi giữ MS2 experimental, loại PREDICTED, kiểm tra
SMILES/peak và loại proxy + timsTOF evaluator union:

| Tập | Phổ | Key |
|---|---:|---:|
| POS đã chuẩn hóa | 1.223.082 | 192.026 |
| POS novel so với train | 182.727 | 121.116 |
| Trong đó novel QTOF | 85.132 phổ | - |
| Novel QTOF, neutral mass 200-500 Da | 2.266 phổ | - |

So với snapshot cũ `artifacts/gen_train_fraghub_all.parquet` (1.209.520 phổ,
172.112 key), bản March 2026 có thêm 20.033 key; chỉ 119 key cũ không còn
trong bản mới.

### NEG

CSV có 610.800 dòng: 610.715 MS2 và 85 MS3. Raw có 140.427 InChIKey14 và
146.697 SMILES; 532.136 phổ có ít nhất 5 đỉnh.

| Tập | Phổ | Key |
|---|---:|---:|
| NEG đã chuẩn hóa | 505.419 | 115.154 |
| NEG novel so với train | 132.719 | 84.380 |
| Trong đó novel QTOF | 111.078 phổ | - |
| Novel QTOF, neutral mass 200-500 Da | 1.859 phổ | - |

Ba key NEG trùng Class-3 proxy đã bị loại. Không có dòng novel nào trùng
timsTOF evaluator union.

Output đã chuẩn hóa:

- `artifacts/gen_train_fraghub_pos_mars2026.parquet`
- `artifacts/gen_train_fraghub_pos_novel.parquet`
- `artifacts/gen_train_fraghub_neg_mars2026.parquet`
- `artifacts/gen_train_fraghub_neg_novel.parquet`

## Nguồn giá trị biên thấp

| Nguồn | Quy mô | Key ngoài train | Lý do |
|---|---:|---:|---|
| SpectraVerse 1.0.1 | 488.797 MS2 / 44.237 key | 496 | gần như trùng hoàn toàn train |
| MSnLib filtered | 560.017 MS2 / 46.907 key | 56 | gần như trùng hoàn toàn train; chủ yếu Orbitrap |
| MassSpecGym | mixed | chưa đếm | phần lớn nguồn đã có trong train, ưu tiên thấp |
| GeMS | hàng chục triệu phổ | không có nhãn cấu trúc trực tiếp | dùng cho encoder pretraining, không phải generator supervision |
| MassIVE raw | rất lớn, heterogeneous | không có nhãn tin cậy | chi phí provenance/lọc quá cao cho lợi ích hiện tại |

## Kaggle audit 2026-11-11

- Open MS/MS: 421.671 phổ nguồn MassBank/GNPS2/MultiMS2, sau khi loại train,
  MassBank cũ và evaluation còn 3.353 dòng / 1.663 key; 0 dòng timsTOF.
  Matched BF16 control/external bị loại vì MRR timsTOF seed 0 và seed 1 đều
  giảm; xem `docs/kaggle-external-data-research.md`.
- MassBank harmonized: 139.744 phổ nhưng chỉ còn 24 dòng / 8 key sau exclusion.
  Retrieval insertion tăng mạnh trên proxy do proxy chứa chính record MassBank;
  trên timsTOF seed 0 không có match cosine >= 0.5.
- MassBank Open November: 68.700 phổ CC0/CC BY, marginal rất thấp sau khi loại
  train và evaluation.
- Enveda references: 730.252 dòng, nhưng 584.969 dòng / 133.505 key trùng
  evaluation union; không được dùng thô.
- Candidate-only COCONUT/PubChemLite/LOTUS/ChEBI-LMSD: union có 5/31 exact key
  của Class-3 proxy trong 10 ppm, nhưng median candidate/query tăng từ 63 lên
  81; 3 identity đã có trong frozen list, 2 identity mới không nằm trong top-5
  msbuddy formula. Rerank bằng checkpoint fingerprint hiện có làm coverage
  giảm còn 3-4/31. Đây là coverage signal, không phải training data.
- `np_knowledge`: 1.384 phổ ngoài train, 114 key/165 dòng sau exclusion, 0
  identity hit trên proxy; quá nhỏ để train generator.

## Chưa chốt

- NPLIB1 (`https://zenodo.org/records/11237532`, `data_dict.pkl`,
  117.212.575 byte, CC BY 4.0) có thể đáng thử sau một audit provenance và
  overlap nhỏ. Chưa tải vì chưa chứng minh được giá trị biên.
- GNPS snapshot đã tải nhưng chưa đưa vào train. Cần khử trùng lặp theo
  InChIKey14 + precursor/peaks và kiểm tra provenance trước khi dùng.
- Đã train matched control/external trên Open MS/MS; kết quả âm trên timsTOF
  nên checkpoint external không được chọn. Bước tiếp theo chỉ nên thử dữ liệu
  paired timsTOF/QTOF có generator code và validation identity-disjoint.
