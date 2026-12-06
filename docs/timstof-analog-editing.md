# TimsTOF analog editing — Phase 2

## Phạm vi

Phase 2 đo analog editing có kiểm soát trên timsTOF key holdout. Mục tiêu không
phải tối ưu loss mà là trả lời ba câu:

1. Edit hóa học từ parent phổ có tái tạo được đúng InChIKey14 không?
2. Candidate sinh ra có vào top 25 khi xếp hạng không?
3. Formula oracle có thay đổi kết luận hay không?

Input là `/workspace/gen_train_combined_50k_v5.parquet` và embedding DreaMS
tương ứng. Split theo key giống Phase 1: 140.319 gallery molecule và 192 query
timsTOF. Query và gallery không trùng key.

## Cách chạy

```bash
cd /workspace
PYTHONPATH=/workspace:/workspace/src \
  /root/ntl/repo/finetune/.pixi/envs/default/bin/python3.11 \
  eval_timstof_analog_editing.py \
  --train /workspace/gen_train_combined_50k_v5.parquet \
  --embeddings /workspace/gen_train_combined_50k_v5_dreams.npy \
  --out /workspace/timstof_analog_editing_mass.json \
  --max-queries 192 --parents 8 --max-steps 2 \
  --max-per-parent 60 --ppm 10 --chunk-size 8192
```

Thêm `--oracle-formula` cho nhánh dùng formula đúng của query. Đây là chẩn
đoán oracle, không phải đường suy luận end-to-end.

## Kết quả chính

| Run | Exact generated | Recall@25 | MRR@25 generated | MRR@25 mixed | Median generated | Median mixed | Median parent Tanimoto |
|---|---:|---:|---:|---:|---:|---:|---:|
| seed 0, 8 parents, mass-only | `5/192` (`2,60%`) | `2,60%` | `0,0128` | `0,00470` | `5,5` | `70,5` | `0,358` |
| seed 0, 8 parents, formula oracle | `5/192` (`2,60%`) | `2,60%` | `0,0128` | `0,00470` | `3,5` | `37,0` | `0,358` |
| seed 0, 16 parents, mass-only | `7/192` (`3,65%`) | `3,65%` | `0,0164` | `0,00652` | `11,0` | `79,0` | `0,424` |
| seed 0, 25 parents, mass-only | `7/192` (`3,65%`) | `3,65%` | `0,0154` | `0,00593` | `20,0` | `84,0` | `0,446` |
| seed 1, 8 parents, mass-only | `2/192` (`1,04%`) | `1,04%` | `0,00781` | `0,00625` | `2,0` | `57,0` | `0,324` |
| seed 1, 16 parents, mass-only | `2/192` (`1,04%`) | `1,04%` | `0,00608` | `0,00573` | `9,0` | `65,0` | `0,387` |

`generated` chỉ xếp hạng ứng viên do analog edit sinh ra. `mixed` trộn thêm
các gallery molecule trong cùng cửa sổ mass/formula, nên sát danh sách top 25
cuối cùng hơn.

## Năm hit của cấu hình mặc định

| Query key | Generated rank | Mixed rank | Steps | Transform |
|---|---:|---:|---:|---|
| `ABENSIWCBBCHIQ` | 8 | 9 | 2 | `methyl_N`, `demethyl_O` |
| `AFMAIBCWQNFOAV` | 1 | 3 | 1 | `methyl_O` |
| `AHAWVYXONQZCIN` | 1 | 4 | 2 | `hydroxyl_arom`, `dehydroxyl_arom` |
| `AHNHEYIBDMOFDI` | 12 | 12 | 1 | `methyl_N` |
| `AIOKRSWKYOOUQZ` | 4 | 8 | 1 | `methyl_c` |

Phần lớn hit là methyl hóa; hai hit cần hai bước. Một chuỗi
`hydroxyl_arom -> dehydroxyl_arom` thực chất là isomer hóa vị trí nhóm OH chứ
không đổi công thức.

## Diễn giải

- Edit hiện tại có tín hiệu thật nhưng rất thưa: `2,60%` trên seed 0 và
  `1,04%` trên seed 1 với 8 parent.
- Formula oracle không tăng số hit: cả năm hit đã khớp trong chế độ mass-only.
  Oracle chỉ giảm số candidate trung vị từ `5,5` xuống `3,5`, tức formula chưa
  phải nút thắt của các hit hiện có.
- Tăng từ 8 lên 16 parent giúp seed 0 (`5 -> 7`) nhưng không giúp seed 1
  (`2 -> 2`) và làm MRR seed 1 giảm. Không nên mặc định 16 parent từ một split.
- Tăng lên 25 parent không thêm hit so với 16 và làm loãng thứ hạng. Trần
  retrieval vẫn là giới hạn lớn: median max parent Tanimoto chỉ `0,358` ở cấu
  hình mặc định.
- Mixed MRR thấp hơn generated MRR vì gallery trong cùng cửa sổ mass chen vào
  top 25. Cần một cơ chế giữ chỗ cho generated candidate đã được kiểm chứng,
  nhưng chưa có thí nghiệm nào chứng minh tỷ lệ giữ chỗ tối ưu.

## Kiểm chứng

- `0` query key xuất hiện trong gallery hoặc parent list.
- Mọi generated mass error nằm trong `10 ppm`; median min error của cấu hình
  mặc định là `0,0247 ppm`.
- `target_generated` khớp với `generated_rank is not None`.
- Mọi rank nằm trong số candidate tương ứng.
- SHA-256 của JSON local khớp remote:
  - mass-only: `368ea651c1a75ece1ab356968a222a5943c88d28e570d6bb36196528ce8255cf`
  - formula oracle: `9df53dce73337c99b68a34d93c70c0954e29da4bde38e0a850ef99326823bf3b`

## Giới hạn

- Đây là 192 query của một key split nội bộ, không phải hidden test.
- Formula oracle chưa có model dự đoán formula từ phổ.
- Candidate chỉ đến từ train structures và edit của parent DreaMS top-k; chưa
  trộn COCONUT/FragHub/MassBank.
- Rule set là thủ công. Nó chưa học các biến đổi scaffold phổ biến từ cặp
  structure trong train.
- Kết quả chưa đủ mạnh để tích hợp vào submission.

## Quyết định

Giữ 8 parent làm mặc định cho thí nghiệm tiếp theo. Không dùng 16/25 parent
như một cải tiến đã xác nhận. Hướng tiếp theo nên đo hai nhánh riêng:

1. học edit/fragment transform từ các cặp structure gần nhau trong train;
2. cải thiện parent retrieval hoặc tăng số parent theo một split phát triển
   độc lập với split báo cáo.

## Output

- `artifacts/timstof_analog_editing_mass.json`
- `artifacts/timstof_analog_editing_formula_oracle.json`
- `artifacts/timstof_analog_editing_mass_p16.json`
- `artifacts/timstof_analog_editing_mass_p25.json`
- `artifacts/timstof_analog_editing_mass_seed1_p8.json`
- `artifacts/timstof_analog_editing_mass_seed1_p16.json`

## Phase 3: fragment vocabulary

Phase 3 thay thế substituent theo attachment context học từ gallery-only.
Trên timsTOF key holdout, Recall@25 tăng từ `5/192` lên `17/192` ở seed 0 và
từ `2/192` lên `9/192` ở seed 1. Proxy MassBank ngoài domain vẫn `0/31`.

Phase 4 rerank parent bằng cosine phổ gốc, trộn `25%` peak cosine với `75%`
DreaMS score trước khi edit. Recall@25 đạt `26/192` ở seed 0 và `9/192` ở
seed 1; generated MRR@25 là `0,0762` và `0,0333`. Proxy vẫn `0/31`.

Chi tiết và giới hạn: `docs/timstof-fragment-vocabulary.md`.
