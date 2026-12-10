# Thí nghiệm Enveda external cho Class 3

Ngày: 2026-11-10.

## Câu hỏi

Thêm các cặp phổ-structure Enveda public chưa có trong competition train có
cải thiện khả năng sinh đúng cấu trúc trên một tập key giữ riêng không?

Đây là phép đo marginal value, không phải một lần chạy để tối ưu LB. Mọi kết
luận phải dựa trên MRR/Recall@25 trên key chưa train; validation loss chỉ là
chỉ số chẩn đoán.

## Dữ liệu và split

Public Enveda filtered có 1.175.202 phổ / 184.088 InChIKey14. Sau khi trừ toàn
bộ competition train, Class-3 proxy và timsTOF evaluator union:

| Tập | Phổ | Key |
|---|---:|---:|
| Enveda novel sau chuẩn hóa generator | 14.001 | 3.705 |
| External train | 11.230 | 2.964 |
| External holdout | 741 | 741 |
| Enveda holdout dùng chấm | 400 | 400 |
| Baseline timsTOF | 30.000 | 30.000 |
| Baseline + external | 41.230 | 32.964 |

Split external dùng hash seed `20261110`, holdout fraction `0.2`. Kiểm tra
trên instance cho thấy holdout không overlap baseline, external train, proxy
hay timsTOF union.

Converter loại thêm 2 key / 340 phổ vì peak list/SMILES không đạt điều kiện
chuẩn hóa; 14.001 phổ còn lại là tập dùng trong thí nghiệm.

## Cấu hình train

Hai nhánh dùng cùng code, seed, kiến trúc và tham số:

- RTX 3060 12 GB, giới hạn allocator `6 GiB`; VRAM đỉnh khoảng `1.37 GiB`;
- Transformer encoder-decoder `d_model=256`, `layers=4`, `maxlen=160`;
- batch `128`, BF16, 10 epoch, decoder conditioning;
- train baseline 29.788 dòng, train external 41.006 dòng sau khi lọc SMILES dài;
- checkpoint chọn cố định theo epoch 10, không chọn theo validation loss.

Thời gian train: baseline `443,5 s`; external `582,3 s`.

## Kết quả

### Enveda key holdout

| Chỉ số | Baseline | Baseline + Enveda |
|---|---:|---:|
| Valid candidates | 400/400 | 400/400 |
| Recall@25 | 0 | 0 |
| Top-1 | 0 | 0 |
| MRR@25 | 0 | 0 |
| Median min mass error | 383,30 Da | **3,00 Da** |
| Candidate trong 0,1 Da | 0/400 | **61/400** |
| Candidate trong 1 Da | 0/400 | **102/400** |

Paired theo từng query: external tốt hơn ở `400/400` ca, không ca nào xấu hơn;
median delta `-380,22 Da`.

Điều này có nghĩa là dữ liệu Enveda dạy được tín hiệu khối lượng/candidate
trong domain của nó rất mạnh, nhưng **không đủ để sinh đúng InChIKey14** trong
25 candidate.

### Class-3 proxy

| Chỉ số | Baseline | Baseline + Enveda |
|---|---:|---:|
| Recall@25 | 0 | 0 |
| Top-1 | 0 | 0 |
| MRR@25 | 0 | 0 |
| Median min mass error | 281,28 Da | 317,33 Da |
| Candidate trong 0,1 Da | 1/31 | 0/31 |

External không giúp và có dấu hiệu làm mass calibration xấu hơn trên proxy
MassBank. Đây là domain gap, không phải bằng chứng external vô dụng.

### Validation loss

`val_loss` cuối cùng là `0,7781` cho baseline và `0,7005` cho external. Con số
này chỉ phản ánh teacher-forced likelihood; không dùng để tuyên bố cải thiện
generator vì Recall@25 vẫn bằng 0 ở cả hai nhánh.

## Kết luận

1. Enveda external có giá trị rõ ràng cho conditioning khối lượng và candidate
   mass trong domain Enveda/timsTOF.
2. Trong cấu hình hiện tại, nó chưa tạo ra exact structure hit và chưa chuyển
   được sang Class-3 proxy MassBank.
3. Không tích hợp checkpoint external vào submission generator chỉ vì
   `val_loss` thấp hơn.
4. Hướng đúng tiếp theo là dùng external cho candidate mass ranking/encoder
   conditioning, hoặc thay objective/kiến trúc generation; không chỉ tăng
   số epoch của decoder hiện tại.

## Artifact

- Converter: `scripts/prepare_enveda_train.py`
- Split builder: `scripts/build_marginal_experiment.py`
- Prepared generator rows: `artifacts/datasets/enveda180/gen_train_enveda_novel.parquet`
- Split manifest: `artifacts/enveda_marginal_exp/manifest.json`
- Paired summary: `artifacts/enveda_marginal_exp/results/comparison_summary.json`
- Remote baseline checkpoint SHA-256:
  `40f2e7c664754c6d8af49b65485d408442b4ff12f4bddb446292d8cc90140c69`
- Remote external checkpoint SHA-256:
  `630e43b1860dd610e4b856b29f43a3d9fcad029cf674380c99e04e4477a98b3d`

Checkpoint lớn nằm trên instance, không copy về local; metric JSON và log đã
được lưu trong `artifacts/enveda_marginal_exp/results/`.
