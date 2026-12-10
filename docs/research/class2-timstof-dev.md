# Bộ dev Class-2 timsTOF: lỗ hổng đo lường lớn nhất là "đường tắt Class-1"

Ngày 2026-11-19. Sinh bằng `scripts/build_c2_timstof_dev.py`.
Artifact: `artifacts/c2_timstof_dev500/` (300 truy vấn, trần 500 ứng viên).

## Vì sao dựng

`docs/class2-ltr-ranker.md` ghi rõ thứ còn thiếu: *một bộ phát triển riêng cho timsTOF,
khóa đánh giá đã bị loại khỏi bể, và FPNet an toàn theo fold*. Đây là nửa đầu — truy vấn
và danh sách ứng viên trung thực — để mọi luật Class-2 có một thước đo không tự lừa mình.

## Cách dựng

- **Truy vấn**: 300 cấu trúc timsTOF lấy từ `train.parquet`, mỗi cấu trúc một phổ (phổ nhiều
  đỉnh nhất). Thứ tự chọn theo **hash có seed**, không theo bảng chữ cái — bộ split cũ chọn
  `pd.unique(...)[:192]` trên parquet đã sắp theo khóa nên cả 192 truy vấn đều là khóa `AAA…`,
  một lỗi split đã ghi trong CLAUDE.md.
- **Loại trừ** 147.424 khóa: Class-3 proxy, các split timsTOF cũ (seed 0/1/2), và 400 phân tử
  holdout đầu-cuối.
- **Bể**: `artifacts/poolprobe/pool_meta.parquet`, 710.701 cấu trúc — chính bể pipeline dùng.
  Cửa sổ ±10 ppm quanh khối lượng trung hòa suy từ `precursor_mz + adduct`.
- **Đường tắt Class-1 bị chặn**: mọi phổ có InChIKey14 trùng **bất kỳ** khóa dev nào đều bị
  gỡ khỏi gallery. Vì vậy cosine của đáp án đúng bằng **0,0** by construction — đúng định
  nghĩa Class 2 ("không có phổ tham chiếu, nhưng cấu trúc nằm trong bể").
- **Nhánh `leak_audit`** cố ý đưa phổ của chính truy vấn trở lại gallery. Chênh lệch giữa hai
  nhánh là độ lạc quan mà instrument cũ mang theo, và nó được báo cáo chứ không bị giấu.

## Kết quả (300 truy vấn, ±10 ppm, trần 500)

Độ phủ cửa sổ: **300/300** đáp án nằm trong cửa sổ; trung vị 100,5 ứng viên/truy vấn
(trung bình 137). Với trần 200 thì chỉ 293/300 = 97,7% — 7 ca trượt vì bị 246–520 cấu trúc
có sai số khối lượng nhỏ hơn chen trước, không phải vì ngoài cửa sổ.

| chính sách | MRR@25 (trung thực) | top-1 | phủ top-25 |
|---|---:|---:|---:|
| sắp theo sai số khối lượng | 0,1253 | 0,053 | 0,527 |
| z-blend khối lượng + cosine thư viện | **0,0358** | 0,007 | 0,257 |
| công thức trước, rồi khối lượng | **0,1900** | **0,103** | 0,600 |
| công thức trước, rồi z-blend | 0,0998 | 0,040 | 0,437 |

Cùng bốn chính sách, nhánh `leak_audit`:

| chính sách | MRR@25 (rò rỉ) | top-1 |
|---|---:|---:|
| sắp theo sai số khối lượng | 0,1253 | 0,053 |
| z-blend khối lượng + cosine thư viện | **0,9917** | **0,983** |
| công thức trước, rồi khối lượng | 0,1900 | 0,103 |
| công thức trước, rồi z-blend | **1,0000** | **1,000** |

**Khoảng cách rò rỉ: +0,956 MRR** (z-blend) và **+0,900** (công thức trước). Đáp án lên
hạng 1 ở **295/300 = 98,3%** truy vấn — gần đúng con số đã ghi cho holdout 400 phân tử
(`prefusion` có đáp án hạng 1 ở 191/200 = 95,5%).

## Đọc kết quả

1. **Mọi phép đo Class-2 mà gallery còn phổ của chính truy vấn đều đang đo hành vi Class-1.**
   Đây là lời giải thích định lượng cho việc các mức tăng offline lặp lại nhiều lần
   (union +0,027; honest prior +0,010; LTR +0,060) đều về 0 trên LB: instrument của chúng
   là holdout có `prefusion`, và `prefusion` chứa đáp án ở hạng 1.
2. **Nửa còn lại của bài toán là bộ chấm.** Trung thực mà nói, chỉ với sai số khối lượng +
   công thức + cosine thư viện, trần đạt được là 0,19 MRR; trần lý thuyết là 1,0 vì độ phủ
   cửa sổ đã 100%. Khoảng 0,19 → 1,0 là công việc của một bộ chấm phổ→cấu trúc **không rò rỉ**.
3. **Không được sắp theo cosine giảm dần cho Class 2.** Đáp án có cosine đúng bằng 0, nên mọi
   ứng viên chỉ cần *có* phổ tham chiếu là vượt mặt nó. Đây là bẫy đã làm MRR tụt từ 0,125
   xuống 0,036.

## Giới hạn

- Danh sách ứng viên là **cửa sổ khối lượng trên bể 710k**, không phải danh sách ứng viên của
  pipeline. Bộ này đo được *chất lượng một luật xếp hạng*, không đo được *mức lợi biên trên
  LB* — muốn thế còn cần danh sách nền thật của pipeline.
- Chính sách `formula_*` dùng **công thức thật của truy vấn**. Bản triển khai được thay bằng
  msbuddy top-5 (recall 100% trên hai split timsTOF 192 truy vấn, top-1 72,9–78,1%).
- FPNet chưa có trong bộ này. Bản `spectrum_fp_tanimoto250k_v1` đã thấy gần như toàn bộ khóa
  timsTOF, nên dùng nó nguyên trạng sẽ tái tạo đúng cái rò rỉ vừa đo ở trên. Cần train lại
  **loại trừ 300 khóa dev** trước khi thêm đặc trưng fingerprint.

## Lệnh tái lập

```bash
.venv/bin/python scripts/build_c2_timstof_dev.py --max-queries 300 --out artifacts/c2_timstof_dev500
.venv/bin/python -m unittest tests.test_build_c2_timstof_dev
```

## Bước tiếp theo (nửa còn thiếu)

Train một FPNet **khóa-disjoint** với 300 khóa dev (+ toàn bộ khóa đánh giá), thêm
`max Tanimoto(FP dự đoán, FP ứng viên)` làm đặc trưng, rồi đo lại bốn chính sách ở trên.
Chỉ khi một luật vượt 0,19 MRR **trên bộ này** mới đáng một lượt nộp.

## 2026-11-19 (tiếp): FPNet khóa-disjoint — tín hiệu Class-2 dương đầu tiên không rò rỉ

Train `scripts/train_spectrum_fp_predictor.py` trên Vast (RTX 3060):
`artifacts/c2_fpds/gen_train_timstof_big.parquet` = 149.828 phổ timsTOF (150k rows của
`gen_train_150k` ghép metadata từ `train.parquet`), loại trừ **874 khóa** (300 khóa dev +
31 proxy + khóa truy vấn của các split cũ). Sau khi loại trừ: 109.083 train / 12.120 val.
Peak-only, 15 epoch, 2048 bit Morgan r2; **val soft Tanimoto 0,1764**, checkpoint tốt nhất
epoch 13. Probe `scripts/probe_c2_fp_dev.py`: 300/300 FP dự đoán phân biệt được, Hamming
trung bình 0,0147 — model không sụp thành hằng số.

Đặc trưng thêm vào: `fp_tanimoto` = soft Tanimoto giữa xác suất bit dự đoán và Morgan của
ứng viên. Đánh giá bằng `scripts/eval_c2_dev_policies.py`, 300 truy vấn, paired bootstrap
4.000 lần.

**So với baseline triển khai được hoàn toàn (không cần công thức):**

| chính sách | MRR@25 | top-1 | phủ | Δ so với `ppm` |
|---|---:|---:|---:|---|
| `ppm` (nền) | 0,1253 | 0,053 | 0,527 | — |
| `fp_tan` một mình | 0,1339 | 0,067 | 0,557 | +0,009 CI [−0,025, +0,043] |
| **`blend_fp`** (z khối lượng + z FP) | **0,1870** | 0,103 | 0,657 | **+0,062 CI [+0,029, +0,094]**, 137 tốt / 75 xấu |

**So với baseline mạnh nhất dùng công thức thật:**

| chính sách | MRR@25 | top-1 | phủ | Δ so với `formula_ppm` |
|---|---:|---:|---:|---|
| `formula_ppm` (nền) | 0,1900 | 0,103 | 0,600 | — |
| **`formula_fp`** | **0,2469** | **0,157** | 0,690 | **+0,057 CI [+0,026, +0,088]**, 128 tốt / 73 xấu |

Sức phân biệt thô của FP: Tanimoto(đáp án) 0,1676 so với Tanimoto(decoy) 0,1503 —
**0,46 sd**; xếp hạng chỉ bằng FP cho hạng trung vị 22,5, top-25 55,7%, top-1 20/300.

### Đọc kết quả

1. **FP không đủ một mình** (+0,009, CI vắt qua 0) nhưng **cộng với khối lượng thì đủ**:
   `blend_fp` lấy lại gần hết mức lợi của công thức oracle (+0,062 so với +0,065) mà
   **không cần công thức nào**. Đây là biến thể triển khai được.
2. **Công thức và FP bổ sung nhau**: `formula_fp` = +0,057 trên `formula_ppm`, tức hai
   tín hiệu không trùng nhau. Với msbuddy top-5 (recall 100% trên split timsTOF), đường
   triển khai là `formula_fp` chứ không phải blend thuần.
3. Đây là tín hiệu Class-2 **đầu tiên** của dòng này đo trên một instrument không rò rỉ.
   Nó **không** nói LB sẽ nhích: instrument là cửa sổ khối lượng trên bể 710k, không phải
   danh sách ứng viên của pipeline.

### Bẫy đã vấp (ghi để không lặp)

`artifacts/external_training_exclude_keys.parquet` có cột `timstof_holdout` đánh dấu
**toàn bộ gallery timsTOF** (147.314 khóa), không phải chỉ truy vấn của split. Dùng nguyên
tệp đó làm `--holdout-query` đã xóa sạch tập train: log ghi `rows=30,000 holdout=147,800
train=352`. Model 352 dòng cho ra FP gần như hằng số (13 FP khác nhau/300, Hamming
0,0006) và **trông đúng như "FPNet không có tín hiệu"**. Bước sửa: chỉ loại 874 khóa thật
sự cần loại. Bài học kèm theo: một lượt train 12 epoch xong trong 2,8 s là bug, không phải
thành tích.

Lệnh tái lập:

```bash
.venv/bin/python scripts/eval_c2_dev_policies.py \
  --candidates artifacts/c2_timstof_dev500/candidates.parquet \
  --pred-probs artifacts/c2_fpds/pred_probs_big.npy --reference ppm
```

## 2026-11-19 (tiếp): luật biên cho hạng 1 — ÂM, đóng trước khi tiêu lượt nộp

`scripts/eval_c2_rank1_margin.py`: giữ danh sách nền, lấy ứng viên có `fp_tanimoto` cao
nhất trong 5 vị trí đầu làm thách thức, và chỉ đẩy lên hạng 1 khi nó vượt leader quá `tau`.
Quét 11 giá trị `tau`, paired bootstrap 4.000 lần.

| nền `ppm` (top-1 16/300) | | | | | |
|---|---:|---:|---:|---:|---:|
| `tau` | 0,01 | 0,02 | 0,03 | 0,05 | 0,08 |
| số lần đổi hạng 1 | 225 | 189 | 145 | 77 | 28 |
| đổi ĐÚNG | 18 | 15 | 11 | 8 | **0** |
| đổi SAI | 207 | 174 | 134 | 69 | **28** |
| Δ MRR | +0,0273 | +0,0223 | +0,0180 | +0,0137 | −0,0006 |

| nền `formula_ppm` (top-1 31/300) | | | | | |
|---|---:|---:|---:|---:|---:|
| `tau` | 0,01 | 0,02 | 0,03 | 0,05 | 0,06 |
| số lần đổi hạng 1 | 197 | 148 | 106 | 41 | 22 |
| đổi ĐÚNG | 14 | 12 | 9 | 3 | **1** |
| đổi SAI | 183 | 136 | 97 | 38 | **21** |
| Δ MRR | +0,0102 | +0,0104 | +0,0085 | +0,0008 | −0,0025 |

**Kết luận: đừng nộp luật này.** Ở ngưỡng đủ rộng để có lãi gộp (τ ≤ 0,05), precision
của việc đổi hạng 1 là **8–10%**, và cái "lãi" là churn: 92% lần đổi là sai, chỉ là trên
mẫu này chúng trung hoà thành số dương. Ở ngưỡng đủ chặt để chỉ chạm 10–20 phân tử
(τ ≥ 0,08), số lần đổi đúng bằng **0**. Tức là biên `fp_tanimoto` **không nhận diện được
lần thăng hạng đúng** — đúng thất bại mà bảy lần train lại FPNet của `flexonafft` và
ranker hạng 1 của dòng này (−0,020) đã gặp.

Biến thể còn lại, giữ nguyên hạng 1 và chỉ xếp lại hạng 2–25, thì dương trên cả hai nền:

| nền → tail-safe | MRR | Δ | CI |
|---|---:|---:|---|
| `ppm` → `blend_fp` | 0,1590 | +0,0338 | [+0,020, +0,048] |
| `formula_ppm` → `formula_blend_fp` | 0,2168 | +0,0268 | [+0,012, +0,042] |

Nhưng trần lý thuyết của một đòn chỉ chạm hạng 2–25 trên nền 0,492 vẫn là ~+0,003, dưới
ngưỡng phân giải 0,004 — nên nó là bản nộp duy nhất còn hợp lý, không phải bản nộp hứa hẹn.

## 2026-11-19 (tiếp): cổng công thức msbuddy top-5 — gần như vô giá trị trên cửa sổ khối lượng

Câu hỏi: mọi chính sách `formula_*` ở trên dùng **công thức thật** của truy vấn. Bản triển
khai được là msbuddy. Vậy cổng công thức suy ra được còn giữ bao nhiêu?

Chạy `scripts/eval_msbuddy_formula.py` trên đúng 300 truy vấn dev (`--instrument qtof
--halogen --candidate-ppm 5 --ms2-ppm 10`, data dir `/home/nguyenhuucong/ExtendStorage/msbuddy-data`),
rồi `scripts/eval_c2_formula_gate.py`.

**msbuddy trên bộ dev:** phủ 300/300, top-1 **78,0%**, top-3 95,7%, **top-5 97,7%**,
top-25 100%, hạng trung vị 1 (khớp 72,9–78,1% đã ghi). 59 truy vấn có công thức thật ở
hạng 2–5, 7 truy vấn ngoài top-5.

| chính sách | MRR | top-1 | Δ so với `none.ppm` | Δ so với `oracle.ppm` |
|---|---:|---:|---|---|
| `none.ppm` (chỉ khối lượng) | 0,1253 | 16 | — | −0,0647 |
| `top1.ppm` | 0,1304 | 19 | +0,005 CI [−0,016, +0,026] | −0,0596 |
| `top5.ppm` | 0,1275 | 16 | +0,002 CI [−0,007, +0,010] | −0,0625 |
| `oracle.ppm` (công thức thật) | 0,1900 | 31 | +0,065 CI [+0,046, +0,087] | — |
| `none.blend` (khối lượng + FP) | 0,1870 | 31 | +0,062 CI [+0,029, +0,094] | −0,003 |
| `top5.blend` | **0,1910** | 33 | +0,066 CI [+0,034, +0,098] | +0,001 |
| `top1.blend` | 0,1734 | 28 | +0,048 CI [+0,016, +0,081] | −0,017 |
| `oracle.fp` | 0,2469 | 47 | +0,122 CI [+0,089, +0,155] | +0,057 |

### Đọc kết quả

1. **Toàn bộ giá trị của "cổng công thức" trước đây là công thức oracle.** Cổng msbuddy
   top-5 chỉ đáng **+0,002** (CI vắt qua 0); top-1 đáng +0,005, cũng không phân giải được.
   Mức +0,065 của `oracle.ppm` không tái lập được bằng công thức suy ra.
2. **Vì sao: trong cửa sổ ±10 ppm, công thức đã gần như bị khối lượng quyết định sẵn.**
   Trung bình **85,1%** ứng viên khớp một trong top-5 công thức, và **60,7%** khớp đúng
   công thức thật — 100 ứng viên trung vị thì ~61 là đồng phân. Cổng không lọc được gì.
   Đây là cùng một sự thật với ghi chú *"Do not hard-filter existing candidates by formula"*:
   độ phủ ứng viên không phải độ phủ đáp án.
3. **Cổng top-1 còn hại hơn top-5** khi ghép với FP (0,1734 so với 0,1910): 22% truy vấn
   có công thức top-1 sai, và khi sai thì đáp án bị đẩy ra khỏi nhóm được ưu tiên. Lọc cứng
   bằng top-1 là bẫy; top-5 mới an toàn — nhưng top-5 thì gần như không đổi thứ tự.
4. **Tín hiệu thật vẫn là FP**: `none.blend` 0,1870 so với `none.ppm` 0,1253. Thêm cổng
   top-5 chỉ nhích +0,004 (CI vắt 0). Nói cách khác, bộ chấm phổ→cấu trúc làm được việc mà
   công thức không làm được: phân biệt **đồng phân**.

### Hệ quả cho kế hoạch

- Đừng dành thêm công sức cho kênh công thức ở Class 2. Nó đã đo no: oracle +0,065,
  triển khai được +0,002.
- Bản nộp duy nhất còn hợp lý vẫn là tail-safe dùng `fp_tanimoto` (xem mục trước), với trần
  LB ~+0,003.
- Nếu muốn vượt ngưỡng phân giải, phải là một bộ chấm tốt hơn hẳn — không phải thêm tín
  hiệu rời rạc vào cùng bộ ứng viên.

Lệnh tái lập:

```bash
/home/nguyenhuucong/ExtendStorage/.msbuddy-env/bin/python scripts/eval_msbuddy_formula.py \
  --dataset timstof_seed0 --queries artifacts/c2_fpds/dev_queries_msbuddy.parquet \
  --data-dir /home/nguyenhuucong/ExtendStorage/msbuddy-data \
  --instrument qtof --halogen --candidate-ppm 5 --ms2-ppm 10 \
  --out artifacts/msbuddy_formula/c2dev_5ppm_halogen
.venv/bin/python scripts/eval_c2_formula_gate.py \
  --candidates artifacts/c2_timstof_dev500/candidates.parquet \
  --msbuddy artifacts/msbuddy_formula/c2dev_5ppm_halogen/per_query.csv \
  --pred-probs artifacts/c2_fpds/pred_probs_big.npy
```

## 2026-11-19 (tiếp): FP trong miền MassBank thì mạnh — và đó chính là vấn đề

Câu hỏi ngược lại câu hỏi trên: trên bộ dev timsTOF, FP chỉ thắng một baseline yếu
(`ppm`, top-1 5%). Pipeline thật có baseline mạnh (0,45 MRR, top-1 34%). Vậy FP có cộng
được trên một danh sách mạnh không?

Đo trên miền Class-2 cố định 248 truy vấn MassBank, dùng chính danh sách thật của pipeline
(`artifacts/c2_ltr_ranker/candidate_rows.parquet`). Train FPNet peak-only trên MassBank
(`artifacts/c2_fpds/massbank_fp_train.parquet`, 83.530 phổ / 8.713 cấu trúc) **loại 248
khóa đáp án + 31 proxy**: 57.666 train / 6.391 val, **val soft Tanimoto 0,2169**. Kiểm
rò rỉ: cả 248 khóa có trong danh sách loại trừ, 0 khóa còn lại trong tập train hiệu dụng.

| chính sách | MRR@25 | top-1 | Δ (bắt cặp) |
|---|---:|---:|---|
| `base_rrf` | 0,4342 | 77 | — |
| `tail_safe_glacier` (luật đang chọn) | 0,4595 | 77 | +0,0252 so với base |
| **`glacier+fp_full_w0.25`** | **0,5040** | **92** | **+0,0445 [+0,0202, +0,0679]** |
| `glacier+fp_full_w0.5` | 0,4972 | 90 | +0,0377 [+0,0117, +0,0631] |
| `glacier+fp_full_w1.0` | 0,4814 | 88 | +0,0220 [−0,0076, +0,0514] |
| `glacier+fp_tailsafe_w0.25` | 0,4657 | 77 | +0,0063 [+0,0012, +0,0118] |

Chi tiết lần lật hạng 1 (w=0,25, so với `tail_safe_glacier`): **24 lần lật sang đáp án,
9 lần hạ bệ leader đúng** — precision 73%. Ở bộ dev timsTOF, cùng cơ chế có precision
8–10% ở ngưỡng rộng và 0% ở ngưỡng chặt.

### Hai kết quả này không mâu thuẫn — chúng chỉ ra đúng nút thắt

- **Trong miền MassBank, bộ chấm FP mạnh**: val 0,2169, lật hạng 1 chính xác 73%, và cộng
  được +0,044 trên một danh sách đã tốt.
- **Ngoài miền timsTOF, cùng cơ chế vô dụng**: model timsTOF (val 0,1764) lật hạng 1 sai
  gần như toàn bộ.
- Đây đúng là điều `docs/class3-solution-research.md` đã ghi cho kênh fingerprint:
  checkpoint MassBank nâng MRR MassBank nhưng **hạ** MRR timsTOF 0,0807 → 0,0587. Kết quả
  hôm nay tái lập nó bằng một instrument sạch hơn, và thêm một con số: mức lợi trong miền
  là +0,044 MRR, +15 phân tử lên hạng 1.

### Giới hạn (đọc trước khi nộp)

- Baseline dựng lại từ `rrf_score` cho 0,4342 / 0,4595, không khớp tuyệt đối với sổ ghi
  (0,4509 / 0,4775). Delta là bắt cặp trên cùng danh sách nên hợp lệ; số tuyệt đối **không**
  so được với sổ.
- `w = 0,25` được chọn sau khi thấy ba trọng số, nhưng cả ba đều dương và hai ngưỡng thấp
  có CI trên 0.
- Toàn bộ bằng chứng dương nằm ở **đúng miền đã train**. Tập ẩn là timsTOF/Enveda-like,
  nơi cùng cơ chế đã đo là 0% precision. Chưa có gì để nộp.

## 2026-11-20: thử trên danh sách THẬT của pipeline (400 holdout) — không đặc trưng nào thăng hạng 1 đúng

Bộ dev 300 truy vấn có dạng danh sách khó (cửa sổ khối lượng, đáp án ở hạng trung vị 21
trong ~136 ứng viên), nên nó có thể đánh giá thấp mọi cơ chế. Để kiểm, dùng **danh sách
thật của pipeline** trên 400 phân tử holdout (`artifacts/holdout_runs/apexfull-ds-pub/`):
đáp án có mặt 400/400, **ở hạng 1 với 267** và **hạng 2–8 với 133** — đúng 133 ca mà một
luật hạng 1 có thể cứu. Train lại FPNet timsTOF loại trừ thêm cả 400 khóa này (1.519 khóa
loại trừ), val soft Tanimoto 0,1800.

**Luật biên FP trên danh sách thật** (`scripts/eval_c2_holdout_rank1.py`):

| `tau` | số lần thăng hạng | đúng | precision | MRR toàn bộ 400 | Δ trên 133 ca khó |
|---|---:|---:|---:|---:|---|
| 0,00 | 331 | 20 | 0,06 | 0,5355 | +0,012 CI [−0,030, +0,059] |
| 0,02 | 168 | 8 | 0,05 | 0,6546 | +0,006 CI [−0,022, +0,039] |
| 0,05 | 25 | **0** | 0,00 | 0,7810 | −0,005 |
| ≥0,08 | ≤2 | 0 | 0,00 | 0,8052 | 0 |

Nền không đổi: MRR 0,8052, 133 ca khó có MRR 0,4142.

**Quét đặc trưng khác** (cùng 400 danh sách, `e004_candidate_inputs.json`):

| luật | số lần thăng | đúng | precision | MRR toàn bộ 400 | Δ |
|---|---:|---:|---:|---:|---|
| hỗ trợ nguồn honest (engine2+pubchem) | 0 | 0 | — | 0,8052 | 0,0000 |
| hỗ trợ nguồn đầy đủ (5 nguồn) | 7 | 2 | 0,29 | 0,8085 | +0,0033 |
| **hạng nguồn tốt hơn (RÒ RỈ)** | 127 | 116 | **0,91** | **0,9614** | **+0,1562** |
| khối lượng ≤3 ppm | 349 | 66 | 0,19 | 0,5964 | **−0,2088** |
| khối lượng ≤3 ppm và gần leader hơn | 137 | 12 | 0,09 | 0,6958 | −0,1094 |

### Đọc kết quả

1. **Con số 0,91 precision là LEAK, không phải phát hiện.** Luật "hạng nguồn tốt hơn" đọc
   `prefusion`/`base_tail`/`fusion_overflow`, đúng ba nguồn mà CLAUDE.md đã ghi là chứa
   cấu trúc đánh giá. Lọc về hai nguồn honest (`engine2` + `pubchem`) thì luật **không
   thăng hạng lần nào** — hai nguồn honest không bao giờ bất đồng với leader.
2. **Không đặc trưng triển khai được nào thăng hạng 1 đúng.** FP: 0–6% precision. Khối
   lượng: −0,209 (hạ bệ 236 leader đúng). Hỗ trợ nguồn honest: 0 lần.
3. **Cái bẫy đã suýt lừa tôi:** trên *riêng 133 ca khó*, luật khối lượng ≤3 ppm cho
   +0,25 MRR và 66 ca tốt / 2 ca xấu. Nhưng nó chỉ "tốt" vì thăng một ứng viên vốn đã nằm
   TRÊN đáp án, nên hạng đáp án không đổi; chạy trên toàn 400 thì nó hạ 236 leader đúng và
   mất 0,209. **Luôn báo cáo MRR toàn tập, không chỉ tập con nơi luật kích hoạt.**

### Kết luận Class-2 (ba instrument, cùng một câu trả lời)

| instrument | dạng danh sách | kết quả của tín hiệu FP |
|---|---|---|
| 300 dev timsTOF | cửa sổ khối lượng, ~136 ứng viên | +0,062 MRR khi trộn toàn cục; 0% precision khi đụng hạng 1 |
| 248 MassBank (miền của model) | danh sách thật, 25 ứng viên | +0,044 MRR, 73% precision |
| **400 holdout (miền timsTOF, danh sách thật)** | **danh sách thật, 25 ứng viên** | **0–6% precision, CI vắt 0** |

Dòng thứ ba là dòng quyết định: đúng miền, đúng dạng danh sách, model khóa-disjoint. Nó
nói rằng **fingerprint dự đoán không chuyển được sang miền timsTOF**, khớp với ghi chép cũ
(MassBank nâng MassBank, hạ timsTOF 0,0807 → 0,0587).

⇒ Không nộp gì cho Class 2. Muốn vượt phải là một bộ chấm phổ→cấu trúc tốt hơn hẳn — dự án
nghiên cứu, không phải một overlay.

### Cổng phát hiện "leader sai" — cũng không có

Ý tưởng cuối: nếu phát hiện được ca mà leader sai (133/400), thì chỉ cần một luật yếu cũng
đủ thắng. Đo trên cùng 400 danh sách:

| cổng | số ca lọt | trong đó leader sai | precision của cổng |
|---|---:|---:|---:|
| leader cách khối lượng > 3 ppm | 60 | 25 | 0,42 |
| leader > 5 ppm | 5 | 5 | 1,00 |
| leader > 10 ppm | 0 | 0 | — |
| leader không có hỗ trợ honest | 400 | 133 | 0,33 |

Áp luật khối lượng bên trong cổng: `>3 ppm` → −0,0043 MRR (1 tốt / 6 xấu); `>5 ppm` → +0,0012
trên **5 ca** (nhiễu); cổng honest → −0,1094.

⇒ Không có tín hiệu nào vừa phát hiện được leader sai, vừa thăng hạng đúng. Class-2 đóng.

## 2026-11-20: bậc 0 (DreaMS embedding) và NGƯỠNG CHẤT LƯỢNG cần có

Train lại FPNet timsTOF có DreaMS 1024-d (150k phổ, loại 1.519 khóa): **val soft
Tanimoto 0,1981** (peak-only: 0,1764). Trên 400 holdout: τ=0 → 312 lần thăng, 23 đúng
(**7%**); τ=0,02 → 115 lần, 11 đúng (**10%**), Δ trên 133 ca khó +0,024 CI vắt 0;
τ≥0,05 → 0 lần đúng.

Cổng đăng ký trước (soft Tanimoto ≥0,25 **và** precision ≥10%) **trượt cả hai vế**
(0,198 và 10% ở ngưỡng rộng, 0% ở ngưỡng chặt).

### Vì sao — và đây là con số đáng nhớ

Đo độ gần cấu trúc trung bình giữa đáp án và các ứng viên còn lại trong từng loại danh sách:

| danh sách | Tanimoto đáp án–decoy | soft Tanimoto của model | precision thăng hạng 1 |
|---|---:|---:|---:|
| MassBank 248 (miền của model) | **0,174** | 0,217 | **73%** |
| 400 holdout (danh sách thật của pipeline) | **0,240** | 0,198 | 7–10% |
| dev timsTOF (cửa sổ khối lượng, ~136 ứng viên) | 0,153 | 0,176 | 0–10% |

**Quy luật: bộ chấm chỉ phân biệt được khi chất lượng của nó VƯỢT mức nhiễu cấu trúc của
danh sách.** MassBank: 0,217 > 0,174 ⇒ hiệu quả. Holdout: 0,198 < 0,240 ⇒ vô dụng. Danh sách
của pipeline có decoy sát hơn hẳn (0,240), nên ngưỡng cần cho miền timsTOF là **soft Tanimoto
≳ 0,30** — cao hơn cả model DreaMS+250k đã công bố (0,214).

Đây là thanh chắn định lượng cho mọi nỗ lực tiếp theo: không phải "train thêm", mà phải vượt
0,30. Nó cũng giải thích vì sao 7/7 lần train lại FPNet của `flexonafft` đều thua trên LB —
họ cải thiện offline trong một miền có mức nhiễu thấp hơn miền thi.

## 2026-11-20: bậc 1 (300k phổ + DreaMS + model rộng 1024) — vẫn dưới mức nhiễu cấu trúc

Train trên `fp_train_timstof_300k.parquet` (217.475 train / 23.789 val, loại cùng 1.519 khóa),
DreaMS 1024-d, `--hidden-dim 1024 --dropout 0.2`, 10 epoch: **val soft Tanimoto 0,2076**
(bậc 0: 0,1981; peak-only 150k: 0,1764).

Trên 400 holdout (danh sách thật của pipeline, decoy ở mức cấu trúc 0,240):

| `tau` | thăng hạng 1 | đúng | precision | MRR toàn 400 | Δ trên 133 ca khó |
|---|---:|---:|---:|---:|---|
| 0,00 | 297 | 30 | 0,10 | 0,5897 | +0,070 CI [+0,021, +0,122] |
| 0,02 | 124 | 13 | 0,10 | 0,7174 | +0,041 CI [+0,007, +0,079] |
| 0,05 | 11 | 3 | 0,27 | 0,8015 | +0,011 CI [−0,002, +0,029] |

**MRR toàn tập luôn thấp hơn nền 0,8052 ở mọi ngưỡng** — lợi trên 133 ca khó không bù được
việc hạ 267 leader đúng. Biến thể tail-safe (giữ hạng 1, xếp lại 2–25 bằng fp) cũng **âm
−0,0697** (11 tốt / 108 xấu): thứ tự fp tệ hơn thứ tự của chính pipeline ngay cả ở đuôi.

### Trạng thái hai bậc

| bậc | cấu hình | val soft Tanimoto | precision hạng 1 | kết luận |
|---|---|---:|---:|---|
| 0 | 150k + DreaMS, hidden 512 | 0,1981 | 7–10% | trượt cổng (0,25 / 10%) |
| 1 | 300k + DreaMS, hidden 1024 | 0,2076 | 10% (27% ở 11 lần) | vẫn dưới sàn 0,240 |

Xu hướng là đúng chiều (0,176 → 0,198 → 0,208 và precision 6% → 10% → 27% ở ngưỡng chặt),
nhưng **khoảng cách tới sàn cấu trúc 0,240 còn 0,03 và tới ngưỡng hữu dụng ~0,30 còn 0,09**.
Model DreaMS+250k đã công bố là 0,214 — tức kiến trúc + dữ liệu hiện có chững ở ~0,21.

**Không nộp gì.** Bậc 2 (CLIP spectrum↔structure, 1,15M timsTOF + 4,5M phổ công khai) chỉ
đáng làm nếu có lý do tin nó vượt 0,30; dữ liệu hiện có không cho lý do đó.

## 2026-11-20: probe CLIP 1 epoch — CỬA MỞ, encoder bám được bảng cấu trúc

Trước khi chi tiền cho pretrain contrastive, chạy đúng phép thử đã dùng hồi 15/11: loss
InfoNCE có xuống dưới `log(batch)` không. Script `scripts/probe_c2_clip.py`, cấu trúc lấy
nguyên từ `struct_contrast_loss` trong `scripts/train_gen_bf16.py` — phổ đi qua CNN + metadata
+ DreaMS, chiếu sang 256-d; cấu trúc là **bảng học được riêng** (`nn.Embedding`, 47.498 hàng),
temperature 0,07; mỗi batch lấy một phổ cho mỗi cấu trúc để âm trong batch là âm thật.

300k phổ timsTOF, batch 128 (`log 128 = 4,85`):

| epoch | loss cuối epoch | gap so với chance | accuracy truy hồi trong batch |
|---|---:|---:|---:|
| 1 | 5,38 | +0,53 | 0,008 (= chance 1/128) |
| 4 | 2,79 | −2,06 | 0,38 |
| 5 | **2,15** | **−2,70** | **0,50** |

**Hai điều đo được:**

1. **Cửa mở.** Bộ mã hoá phổ bám được bảng cấu trúc: loss xuống 2,15 so với chance 4,85, và
   truy hồi trong batch đạt 50% so với 0,8% ngẫu nhiên. Ở miền timsTOF, tín hiệu cấu trúc
   **có** học được bằng contrastive — khác với những gì nhánh sinh SMILES gặp.
2. **Learning rate là biến quyết định.** Lượt đầu với `lr=3e-4, table_lr=3e-3` **đứng yên**
   (5,27 → 5,17 → 5,31, accuracy 0,8–2,3% trong cả epoch) và trông đúng như "collapse". Nâng
   lên `lr=1e-3, table_lr=3e-3` thì loss rơi từ epoch 2. Một epoch ở lr thấp **không** đủ để
   kết luận cơ chế hỏng.

Bước tiếp: warm start `peak_encoder` + `metadata_encoder` từ checkpoint CLIP rồi fine-tune
đầu dự đoán fingerprint, so với mốc 0,1981 của cùng cấu hình không warm start.

## 2026-11-20: warm start từ CLIP — pretrain học được cấu trúc nhưng KHÔNG nâng fingerprint

Lấy checkpoint CLIP 5 epoch (loss 2,15 so với chance 4,85, truy hồi trong batch 49%), nạp
`peak_encoder` + `metadata_encoder` vào FPNet rồi fine-tune đúng cấu hình của bậc 0
(150k phổ + DreaMS, 108.842 train / 12.093 val, 8 epoch). Cờ mới: `--init-encoder`
(cảnh báo "loaded 10 tensors, 6 missing" là bình thường — chỉ nạp hai encoder).

| cấu hình | val soft Tanimoto | precision hạng 1 tốt nhất | MRR toàn 400 |
|---|---:|---|---|
| bậc 0 (không warm start) | 0,1981 | 10% (115 lần thăng, τ=0,02) | ≤0,8052 |
| **bậc 0 + warm start CLIP** | **0,1983** | 14% (35 lần, τ=0,02) | 0,7860 |
| bậc 1 (300k, hidden 1024) | 0,2076 | 27% (11 lần, τ=0,05) | 0,8015 |

**Warm start đổi 0,0002 soft Tanimoto.** Bộ mã hoá học được *danh tính* cấu trúc (truy hồi
49% so với 0,8% ngẫu nhiên), nhưng khi gắn đầu dự đoán Morgan bit thì chất lượng y hệt train
từ đầu. Nói cách khác: trần 0,20 **không phải** do bộ mã hoá khởi tạo kém — nó nằm ở ánh xạ
phổ → bit.

### Quyết định về bậc 2

Bậc 2 giả định "biểu diễn tốt hơn ⇒ fingerprint tốt hơn ⇒ tín hiệu hạng 1 dùng được". Phép
đo duy nhất tách riêng giả định đó vừa cho kết quả bằng 0. Pretrain contrastive ở quy mô lớn
hơn có thể nâng *truy hồi cấu trúc*, nhưng không có bằng chứng nào cho thấy nó nâng chất
lượng Morgan bit — và đó mới là thứ cần để vượt sàn 0,240.

⇒ **Không chi 50 $ cho bậc 2.** Nếu vẫn muốn mở lại, hướng đúng là **đổi mục tiêu**, không
phải đổi quy mô: dự đoán trực tiếp *thứ hạng ứng viên* (pairwise/listwise trên các danh sách
thật của pipeline) thay vì dự đoán bit rồi so Tanimoto. Nhưng đó chính là họ LTR đã đo là
chuyển miền âm (0,8052 → 0,7866).
