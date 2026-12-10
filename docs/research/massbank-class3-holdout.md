# Class-3 MassBank key-disjoint holdout

## Mục tiêu

Đo generator analog + fragment replacement ngoài 31 ca Class-3 proxy, với split
được dựng độc lập và vocabulary không nhìn thấy cấu trúc query.

Đây là kiểm tra domain MassBank. Nó không thay thế holdout timsTOF và không phải
bằng chứng trực tiếp cho hidden test.

## Dựng split

`scripts/build_massbank_class3_split.py` thực hiện:

1. Chuẩn hóa InChIKey14 bằng tautomer standardization của evaluator.
2. Loại mọi key thuộc 31 ca Class-3 proxy, external evaluation holdout,
   competition train, COCONUT hiện tại và PubChem candidate snapshot.
3. Chọn key bằng BLAKE2b của `(seed, key)`, không dựa vào độ dễ hay kết quả.
4. Giữ một phổ đại diện cho mỗi key, ưu tiên phổ có nhiều peak nhất.
5. Ghi gallery riêng và coverage file; vocabulary chỉ mine từ gallery.

Split A:

```bash
.venv/bin/python scripts/build_massbank_class3_split.py \
  --count 64 --seed 20261110
```

Split B:

```bash
.venv/bin/python scripts/build_massbank_class3_split.py \
  --count 64 --seed 20261111 \
  --out-query artifacts/massbank_class3_holdout2.parquet \
  --out-gallery artifacts/massbank_class3_holdout2_gallery.parquet \
  --out-coverage artifacts/massbank_class3_holdout2_exclusion.json
```

Mỗi split có 64 query và 8.646 gallery structure. Source-key overlap giữa hai
split là 23; vì vậy split B có thêm báo cáo riêng trên 42 query chưa xuất hiện
ở split A.

## Vocabulary

Vocabulary được mine lại cho từng split bằng:

```bash
.venv/bin/python scripts/mine_fragment_vocabulary.py \
  --train artifacts/massbank_class3_holdout_gallery.parquet \
  --coverage artifacts/massbank_class3_holdout_exclusion.json \
  --out artifacts/massbank_class3_holdout_vocabulary.json \
  --min-support 2 --top-k-per-context 100
```

Split A tạo 18 context và 737 substituent. Split B tạo 18 context và 736
substituent. Mọi query key bị loại khỏi gallery trước khi mine và
`parent_key_leaks = 0` trong mọi lần đánh giá.

## Kết quả

| Split | Rule | Exact / Recall@25 | Generated MRR@25 | Mixed MRR@25 |
|---|---|---:|---:|---:|
| A, 64 query | 16 parents, không vocabulary | 6/64 (`9,38%`) | 0,0453 | 0,0349 |
| A, 64 query | 16 parents + vocabulary | 15/64 (`23,44%`) | 0,1112 | 0,1025 |
| B, 64 query | 16 parents, không vocabulary | 4/64 (`6,25%`) | 0,0391 | 0,0234 |
| B, 64 query | 16 parents + vocabulary | 13/64 (`20,31%`) | 0,1030 | 0,0904 |
| B, 42 query mới | Baseline | 2/42 | 0,0238 | - |
| B, 42 query mới | Vocabulary | 8/42 | 0,1111 | - |

Paired molecule bootstrap:

- Split A: delta MRR `+0,06590`, 95% CI `[+0,00286, +0,13713]`,
  `P(better) = 0,9807`; 10 query tốt hơn, 4 query xấu hơn, 50 hòa.
- Split B, toàn bộ 64: delta `+0,06395`, 95% CI
  `[-0,00272, +0,13557]`, `P(better) = 0,9707`.
- Split B, 42 query mới: delta `+0,08730`, 95% CI
  `[+0,01587, +0,17460]`, `P(better) = 0,992`.

Gộp 64 query split A với các metric key mới của split B tạo 105 query duy nhất:
baseline `8/105`, vocabulary `23/105`; MRR `0,03714 -> 0,11223`, paired delta
`+0,07509`, 95% CI `[+0,02476, +0,13048]`, `P(better) = 0,99895`.

Vocabulary không làm mất hit nào của split A: cả 6 hit baseline đều được giữ,
9 hit mới được thêm. Trong 15 hit của split A, 11 là fragment replacement và
4 là manual edit.

Tăng parent count từ 16 lên 32 trên split A cho cùng `6/64` baseline và cùng
generated MRR `0,0453`; mixed MRR giảm nhẹ. Vì vậy 16 parent vẫn là cấu hình
được giữ.

## Kiểm tra cross-domain trên timsTOF

Đã chạy vocabulary MassBank trên timsTOF holdout bằng embedding có sẵn trên RTX
3060:

| Seed | Vocabulary timsTOF | Chỉ MassBank | Hợp nhất timsTOF + MassBank |
|---|---:|---:|---:|
| 0 | `17/192`, MRR `0,04885` | `14/192`, MRR `0,03126` | `17/192`, MRR `0,04563` |
| 1 | `9/192`, MRR `0,03212` | `6/192`, MRR `0,01516` | `10/192`, MRR `0,03156` |

Vocabulary MassBank đơn lẻ làm mất hit ở cả hai seed. Hợp nhất giữ nguyên hit
set của seed 0 nhưng MRR giảm có ý nghĩa paired (`-0,00322`, 95% CI
`[-0,00889, -0,00015]`). Seed 1 thêm một hit nhưng MRR vẫn giảm nhẹ và khoảng
tin cậy chứa 0.

Kết luận: dùng vocabulary MassBank cho domain MassBank. Không trộn vocabulary
này vào channel timsTOF hiện tại.

## Giới hạn

- Query và gallery đều thuộc MassBank; hidden test là timsTOF.
- Split B không hoàn toàn độc lập với split A, nên subset 42 query mới là kiểm
  tra sạch hơn.
- Kết quả này chứng minh domain-matched vocabulary có ích, chưa chứng minh tích
  hợp vào submission sẽ tăng public score.
- Bước tiếp theo hợp lý là kiểm tra cùng rule trên timsTOF holdout hoặc dựng
  một kernel chạy end-to-end có giới hạn thời gian.

`artifacts/class3_proxy_massbank_vocab_p8.json` và
`artifacts/class3_proxy_massbank_vocab_p16.json` được tạo trước khi evaluator
được sửa parent-selection/metric-key. Không dùng hai file đó làm bằng chứng.
File hiện hành cho p16 là
`artifacts/class3_proxy_massbank_vocab_p16_current.json`; cả p16 hiện hành và
p32 đều `0/31` trên proxy.

## Artifact

- `artifacts/massbank_class3_holdout.parquet`
- `artifacts/massbank_class3_holdout_gallery.parquet`
- `artifacts/massbank_class3_holdout_exclusion.json`
- `artifacts/massbank_class3_holdout_vocabulary.json`
- `artifacts/massbank_class3_holdout_p16.json`
- `artifacts/massbank_class3_holdout_vocab_p16.json`
- `artifacts/massbank_class3_holdout_p32.json`
- `artifacts/massbank_class3_holdout2.parquet`
- `artifacts/massbank_class3_holdout2_gallery.parquet`
- `artifacts/massbank_class3_holdout2_exclusion.json`
- `artifacts/massbank_class3_holdout2_vocabulary.json`
- `artifacts/massbank_class3_holdout2_p16.json`
- `artifacts/massbank_class3_holdout2_vocab_p16.json`
- `artifacts/timstof_massbank_vocab_seed0.json`
- `artifacts/timstof_massbank_vocab_seed1.json`
- `artifacts/timstof_plus_massbank_vocab_seed0.json`
- `artifacts/timstof_plus_massbank_vocab_seed1.json`

Code:

- `scripts/build_massbank_class3_split.py`
- `scripts/mine_fragment_vocabulary.py`
- `scripts/eval_massbank_spectral_editing.py`
- `src/casmi/fragment_edit.py`
