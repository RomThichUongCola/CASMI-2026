# Class 3: nghiên cứu phương pháp và kết quả đo

Ngày khóa sổ: 2026-11-11.

Mục tiêu của tài liệu này là chọn hướng tiếp theo cho Class 3 từ hai nguồn:
nguồn chính của các phương pháp mới, và thí nghiệm chạy trên dữ liệu của repo.
Không có kết quả nào dưới đây được gọi là gain hidden test.

## 1. Kết luận ngắn

1. **Nút thắt đầu tiên không còn là suy luận molecular formula trên timsTOF.**
   msbuddy full MS/MS scoring đạt top-1 formula `72,9%` và `78,1%` trên hai
   split 192 query; top-25 phủ `100%` ở cả hai split. Kết quả này chỉ dùng
   `precursor_mz`, adduct và các peak MS/MS, không dùng `neutral_mass`.

2. **Thư viện cấu trúc công khai không giải được Class 3.**
   Trên 31 ca Class-3 proxy, lọc PubChem bằng top-25 formula vẫn chỉ tìm thấy
   đúng cấu trúc cho `2/31` ca. Với top-1 formula, candidate coverage là
   `30/31` nhưng truth coverage vẫn `2/31`. Có ứng viên cùng công thức không
   có nghĩa là có đáp án.

3. **Hard-filter ứng viên hiện có bằng formula là không an toàn.**
   Trên proxy, hard filter top-3 tăng MRR từ `0,0579` lên `0,1158`, nhưng trên
   MassBank split B nó làm Recall@25 giảm từ `13/64` xuống `12/64`. Không được
   xóa ứng viên chỉ vì formula không nằm trong danh sách dự đoán.

4. **Stable formula-match partition là rule đầu tiên vừa có gain vừa không mất
   recall trong các phép đo hiện có.**
   Rule giữ toàn bộ candidate, chỉ đưa các candidate khớp top-5 formula lên
   trước và giữ thứ tự cũ trong từng nhóm. Trên proxy, MRR tăng
   `0,0579 -> 0,0997`, paired delta `+0,0418`, bootstrap 95% CI
   `[+0,0012, +0,0984]`. Trên MassBank split A/B và hai timsTOF split, Recall
   và MRR không giảm.

5. **Hướng tạo cấu trúc mới nên dùng decoder đã pretrain, có điều kiện
   formula, không nên train một spectrum-to-SMILES decoder mới từ đầu trên
   RTX 3060.**
   FRIGID và MS-GPT là hai public checkpoint mạnh nhất có code công khai, nhưng
   cả hai cần formula và MIST peak-formula features. Bước thử hợp lý là dùng
   oracle formula để đo upper bound trên proxy, sau đó mới thay bằng top-k
   formula của msbuddy.

6. **Fingerprint rerank có tín hiệu downstream trong MassBank nhưng không
   transfer sang timsTOF.**
   Trên 41 query split B sạch, rerank tăng top-1 generated
   `7,32% -> 9,76%` và MRR `0,1138 -> 0,1224`, nhưng bootstrap CI vẫn chứa 0.
   Cùng checkpoint làm MRR timsTOF generated giảm `0,0807 -> 0,0587` và mixed
   giảm `0,0685 -> 0,0254`; giữ leader cũng không cứu được. Không nối rule này
   vào submission timsTOF.

## 2. Nguồn chính

### FRIGID

- Repo: https://github.com/coleygroup/FRIGID
- Paper: https://arxiv.org/abs/2604.16648
- Checkpoints: https://zenodo.org/records/23543494
- License code: Apache 2.0.
- Decoder được công bố: BERT 12 layer, hidden `896`, 14 head, khoảng `247M`
  tham số, SAFE tokenizer.
- Điều kiện đầu vào: spectrum-derived fingerprint từ MIST và molecular formula.
- Kết quả official sau khi sửa leakage:
  - MassSpecGym: FRIGID-base top-1/top-10 `8,21%/9,82%`; FRIGID có ICEBERG
    refinement `9,05%/12,23%`.
  - NPLIB1: FRIGID-base `13,31%/20,15%`; FRIGID `14,16%/25,27%`.
- Repo ghi rõ direct inference cần formula và peak-subformula annotations.

Hệ quả: FRIGID không thể chạy trực tiếp từ `m/z + intensity` của competition.
Phải có formula inference và MIST featurization trước.

### MS-GPT

- Repo: https://github.com/VIKI623/MS-GPT
- Paper: https://arxiv.org/abs/2607.23607
- License: Apache 2.0.
- Cùng giả định known formula, dùng MIST posterior và một molecule-language
  model `150,1M` tham số cùng LoRA adaptation.
- Kết quả official:
  - MassSpecGym top-1/top-10 `10,22%/13,21%`.
  - NPLIB1 `17,09%/27,59%`.
- Ablation cho thấy posterior-band query và adaptation có ích, nhưng toàn bộ
  protocol vẫn đứng trên known formula và MIST annotations.

### MARLIN

- Paper: https://arxiv.org/abs/2607.04774
- Repo: https://github.com/du-lab-data-science/MARLIN
- Weights: https://doi.org/10.5281/zenodo.23632849
- Code Apache-2.0; weights/data CC BY-NC 4.0.
- Đây là phương pháp gần bài toán competition nhất về mặt formulation:
  formula-free, dùng DreaMS fingerprint, precursor mass, mass-shell constrained
  block diffusion, không có oracle formula.
- NPLIB1: top-1 `16,94%`, top-10 `23,54%`.
- Trong thí nghiệm của paper, MARLIN còn cao hơn FRIGID nhận top-1 formula dự
  đoán trên cùng split.
- Code và checkpoint đã public. Môi trường chạy phải pin
  `transformers==4.38.2` và `tokenizers==0.15.2`; Transformers 5.x làm hỏng cả
  cross-attention no-KV lẫn API `transpose_for_scores` của KV cache.

Đã chạy DreaMS fine-tuned path của MARLIN trên proxy Class 3 bằng precursor mass
và adduct thật, không dùng `neutral_mass` evaluator:

| Decodes/query | Accepted | Query có candidate | Exact coverage | Top-1 | MRR@25 | Peak VRAM |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 3 | 1/29 processed | `0/31` | `0/31` | `0` | `2,20 GiB` |
| 32 | 10 | 3/29 processed | `0/31` | `0/31` | `0` | `2,75 GiB` |
| 64 | 19 | 5/29 processed | `0/31` | `0/31` | `0` | `3,49 GiB` |

Hai query acetate âm bị skip vì code chỉ hỗ trợ bảy adduct dương và vẫn được
tính là miss trên mẫu số 31. Trên 31 spectrum timsTOF seed-0 đầu tiên ở budget
32, tám query có adduct ngoài hỗ trợ, 23 query còn lại xử lý được, chỉ một
candidate hợp lệ và không candidate nào trùng truth. Trên 16 query timsTOF mà
baseline đã có truth nhưng chưa ở rank 1, MARLIN chỉ tạo một candidate và
candidate đó cũng sai connectivity.

Đã thử domain-adapt fingerprint conditioning thay vì kết luận chỉ từ decoder.
Head gốc chỉ đạt binary Tanimoto `0,218` trên timsTOF seed 0. Head 4096-bit mới
được train bằng `scripts/train_marlin_fp_head.py` trên `29.629` row timsTOF
native, sau khi loại toàn bộ key seed 0, seed 1, Class-3 proxy và hai MassBank
holdout. Head mới đạt:

| Split | Head gốc | Head timsTOF v1 |
|---|---:|---:|
| timsTOF seed 0, 192 query | `0,218` | `0,304` |
| timsTOF seed 1, 192 query | chưa đo | `0,302` |

Đây là cải thiện domain thật, nhưng chưa chuyển thành answer coverage. Ở
threshold `0,5`, MARLIN tạo 3 candidate và vẫn `0/31` exact hit. Hạ threshold
conditioning xuống `0,3` chỉ tăng lên 4 candidate, vẫn `0/31`. Candidate
generation/decoder là nút thắt còn lại, không phải fingerprint head.

Hệ quả: formulation đúng nhưng transfer thực tế không đủ để hợp nhất với
candidate list hiện tại. Không tăng lên 384 decode chỉ để tìm false positives;
một checkpoint được adapt trên timsTOF hoặc một generator khác mới đáng thử.
Artifact: `artifacts/marlin_c3proxy_n32`,
`artifacts/marlin_c3proxy_n64`, và
`artifacts/marlin_timstof_seed0_first31_n32`,
`artifacts/marlin_timstof_baseline_hits16_n32`,
`artifacts/marlin_timstof_fp_head_v1`,
`artifacts/marlin_c3proxy_timstofhead_n32`, và
`artifacts/marlin_c3proxy_timstofhead_t030_n32`.
`artifacts/marlin_timstof_baseline_hits16_n32`.

### Bằng chứng độc lập về generator

- Paper: https://arxiv.org/abs/2611.03308
- Benchmark này chia MassSpecGym theo textual footprint và giữ model/harness cố
  định. Không có tool, LLM chỉ đạt `2%` top-1 trên nhánh out-of-distribution.
- Khi thêm de novo generator, OOD top-1 tăng lên `12%` với FRIGID và `26%` với
  MS-GPT. Phần lớn lỗi còn lại là cấu trúc đúng chưa từng được generator đề
  xuất, không phải reranker chọn sai.
- Task của benchmark này cũng cấp neutral molecular formula cho mọi phương pháp.

Hệ quả: candidate generation coverage là nút thắt thực sự của Class 3. Reranker
không thể tạo điểm nếu ứng viên đúng không tồn tại.

### Formula inference

- msbuddy: https://github.com/Philipbear/msbuddy
- Docs: https://msbuddy.readthedocs.io/en/latest/
- Paper BUDDY: https://doi.org/10.1038/s41592-023-01850-x
- msbuddy 1.0.0, Apache 2.0, chạy pure Python, hỗ trợ positive/negative mode,
  MS1 có hoặc không có, và full MS/MS formula annotation.
- FACET: https://arxiv.org/abs/2611.01352
  - Complete feasible formula enumeration + neural formula ranker.
  - NPLIB1 top-1 `0,859` khi biết adduct và `0,729` khi không biết adduct.
  - CASMI 2022 formula recall `1,000`.
  - Chưa thấy code công khai đến ngày khóa sổ.

FACET cho thấy formula vẫn còn dư địa cải thiện, nhưng msbuddy hiện đã đủ tốt
để làm conditioning/gate cho Class 3 trên timsTOF.

## 3. Thí nghiệm msbuddy

### Protocol

- Input: `precursor_mz`, adduct, MS/MS `(m/z, intensity)`.
- Không đọc `neutral_mass`; script có trường audit `uses_neutral_mass=false`.
- Candidate mass window: `5 ppm`.
- MS/MS annotation tolerance: `10 ppm`.
- `halogen=True`.
- timsTOF dùng instrument profile `qtof`.
- Ranking là full msbuddy annotation, không phải `mz_to_formula` mass-only.

Code:

```text
scripts/eval_msbuddy_formula.py
```

Artifact:

```text
artifacts/msbuddy_formula/proxy_5ppm_halogen/
artifacts/msbuddy_formula/timstof_seed0_5ppm_halogen/
artifacts/msbuddy_formula/timstof_seed1_5ppm_halogen/
artifacts/msbuddy_formula/massbank_split_a_5ppm_halogen/
artifacts/msbuddy_formula/massbank_split_b_5ppm_halogen/
```

### Kết quả

| Tập | Query | Formula coverage | Top-1 | Top-3 | Top-5 | Top-25 | MRR@25 | Median candidate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Class-3 proxy, 5 ppm, no halogen | 31 | `61,3%` | `61,3%` | `61,3%` | `61,3%` | `61,3%` | `0,6129` | 11 |
| Class-3 proxy, 5 ppm, halogen | 31 | `71,0%` | `64,5%` | `71,0%` | `71,0%` | `71,0%` | `0,6774` | 58 |
| timsTOF seed 0 | 192 | `100%` | `72,9%` | `91,1%` | `95,8%` | `100%` | `0,8283` | 44 |
| timsTOF seed 1 | 192 | `100%` | `78,1%` | `95,8%` | `97,9%` | `100%` | `0,8719` | 42 |
| MassBank split A | 64 | `96,9%` | `78,1%` | `87,5%` | `95,3%` | `96,9%` | `0,8460` | 36,5 |
| MassBank split B | 64 | `95,3%` | `73,4%` | `78,1%` | `85,9%` | `92,2%` | `0,7834` | 26,5 |

Trên proxy, khác biệt giữa có và không bật halogen là có nguyên nhân rõ ràng:

- `21/21` phân tử đơn có formula trong candidate list; `19/21` ở hạng 1,
  `2/21` ở hạng 2.
- Chỉ `1/10` ca multi-component/salt có formula trong candidate list.
- Ba ca chứa F bị bỏ khi `halogen=False`; bật halogen khôi phục cả ba.

Trên timsTOF seed 0, chạy `10 ppm` cho ranking và số candidate trung vị giống
hệt `5 ppm`; vì vậy `5 ppm` là cấu hình tiết kiệm hơn cho domain này.

## 4. Formula + structure library

Code:

```text
scripts/eval_formula_library_coverage.py
```

### Class-3 proxy

| Library | Formula depth | Có ít nhất một candidate | Có đúng truth structure | Median candidate/query |
|---|---:|---:|---:|---:|
| Pool nội bộ 710k | 25 | `96,8%` | `0/31` | 14 |
| COCONUT 435k snapshot | 25 | `87,1%` | `0/31` | 10 |
| PubChem 17,6M | 25 | `100%` | `2/31` (`6,45%`) | 395 |

Đây là kết quả quyết định: candidate coverage gần đầy đủ nhưng exact truth
coverage gần bằng 0. Mở rộng thêm library chỉ làm bể ranking lớn hơn, không
tạo ra phân tử mới.

Lưu ý: `0/31` ở đây là sau khi lọc bằng top-25 formula của snapshot COCONUT
435k hiện có. Con số này không phủ định claim identity-overlap `4/31` của bản
COCONUT tháng 11 khác đã ghi trong `CLAUDE.md`; hai phép đo dùng artifact khác
nhau. Điểm cần đọc là kênh formula + COCONUT hiện tại không tạo ra exact hit.

### Candidate-only Kaggle pools

COCONUT (`494.774`), PubChemLite (`347.250`), LOTUS (`149.983`) và
ChEBI/LMSD (`98.433`) được phép làm candidate pool. Audit 10 ppm trong
`docs/kaggle-external-data-research.md` cho thấy union external có `5/31`
exact identity trên proxy, nhưng 3 identity đã có trong frozen candidate list
và 2 identity mới không nằm trong top-5 msbuddy formula. Median candidate
tăng từ `63` lên `81` mỗi query khi ghép với pool hiện tại. Đây là coverage
signal, không phải training data và cũng không phải MRR gain; rerank bằng
checkpoint fingerprint hiện có còn làm coverage giảm còn `3-4/31`.

### timsTOF seed 0

| Library | Formula depth | Có đúng truth structure | Median candidate/query |
|---|---:|---:|---:|
| Pool nội bộ 710k | 25 | `191/192` (`99,5%`) | 126 |
| PubChem 17,6M | 25 | `0/192` | 1.654,5 |

Pool nội bộ chứa cấu trúc của split này vì split chỉ loại query khỏi gallery
140k, không loại khỏi toàn bộ contest pool. Vì vậy `99,5%` không phải bằng
chứng Class 3 và không được dùng để ước lượng hidden gain.

## 5. Formula rerank trên candidate hiện có

### Hard filter

Code:

```text
scripts/eval_formula_filtered_candidates.py
scripts/eval_formula_filtered_rig.py
```

Trên Class-3 proxy, hard filter top-3:

| Rule | Recall@25 | Top-1 | MRR@25 |
|---|---:|---:|---:|
| Baseline | `5/31` | `1/31` | `0,0579` |
| Hard filter top-3 formula | `5/31` | `3/31` | `0,1158` |

Paired MRR delta `+0,05789`, 95% CI `[+0,00123, +0,13772]`,
`P(better)=0,9867`; 4 query tốt hơn và 0 query xấu hơn.

Nhưng hard filter top-25 trên MassBank split B làm Recall@25 giảm
`13/64 -> 12/64`. Truth formula của một ca không nằm trong candidate list, nên
hard filter xóa mất candidate đúng. Kết luận: **không dùng hard filter**.

### Stable formula-match partition

Rule giữ nguyên toàn bộ candidate. Các candidate khớp top-k formula được đưa
lên trước; các candidate còn lại giữ nguyên thứ tự cũ phía sau.

Top-5 được chọn làm cấu hình thận trọng vì:

- Proxy: Recall giữ `5/31`; MRR `0,0579 -> 0,0997`; paired delta `+0,0418`,
  95% CI `[+0,0012, +0,0984]`.
- MassBank split A: MRR giữ `0,1112`.
- MassBank split B: MRR giữ `0,1030`.
- timsTOF seed 0 generated: MRR giữ `0,07737`.
- timsTOF seed 1 generated: MRR giữ `0,04059`.
- Mixed candidate lists trên cả hai timsTOF seed cũng không giảm MRR.

Top-3 partition có MRR proxy cao hơn (`0,1158`) nhưng MassBank split B giảm nhẹ
`0,1030 -> 0,1009`. Vì proxy không được dùng để tune, top-3 chỉ là biến thể
thí nghiệm; top-5 là mặc định an toàn hơn.

Artifact:

```text
artifacts/formula_filtered_rig/proxy_partition/summary.json
artifacts/formula_filtered_candidates/massbank_split_a_generated_partition/summary.json
artifacts/formula_filtered_candidates/massbank_split_b_generated_partition/summary.json
artifacts/formula_filtered_candidates/timstof_seed0_generated_partition/summary.json
artifacts/formula_filtered_candidates/timstof_seed1_generated_partition/summary.json
```

## 6. Đánh giá FRIGID/MS-GPT cho RTX 3060

Chưa có phép đo VRAM trực tiếp trong repo này, nên không được ghi “đã chạy được
trên 3060”. Các dữ kiện hiện có:

- FRIGID decoder khoảng `247M` tham số. BF16 chỉ phần weight xấp xỉ `0,5 GB`;
  activation, KV/cross-attention và batch mới là phần quyết định VRAM.
- README dùng batch 16 cho benchmark. Với giới hạn `<8 GiB`, batch 4-16 và
  BF16 là cấu hình thử đầu tiên hợp lý.
- Không nên full-finetune decoder `247M` trên một 3060. Chỉ nên inference,
  adapter nhỏ hoặc fine-tune phần conditioning.
- FRIGID cần MIST peak-formula inputs. Ta có formula candidate từ msbuddy,
  nhưng vẫn phải dựng đúng featurization contract và kiểm tra bằng một case
  trước khi chạy 31/64/192 query.

## 7. Thứ tự thí nghiệm đề xuất

### P0. Giữ formula partition như một feature an toàn

- Dùng top-5 msbuddy formula.
- Không xóa candidate.
- Chỉ reorder candidate list.
- Giữ rank-1 protection cho đến khi có smoke end-to-end.
- Không tích hợp submission trước khi kiểm tra trên một notebook thật.

### P1. Đo upper bound của generator có điều kiện formula

- Chọn một trong FRIGID-base hoặc MS-GPT.
- Chạy trên 31 Class-3 proxy với **oracle formula**.
- Báo Recall@25, top-1, MRR và unique valid candidates.
- Đây là oracle, không phải kết quả end-to-end.

### P2. Thay oracle formula bằng msbuddy top-k

- Bắt đầu với top-1, top-3, top-5 formula.
- Với mỗi formula sinh một budget nhỏ, dùng chung tổng budget khoảng 100-400
  candidate/query.
- Rerank bằng fragment scorer hiện có, fingerprint Tanimoto và mass error.
- Gate: phải vượt baseline analog proxy `Recall@25=0,161`, `MRR=0,0579`
  trước khi bàn tới submission.

### P3. Xử lý salt/multi-component

- Thử thêm giả thuyết `[M]+`, `[M+H]+` và các adduct gần neutral mass.
- Tách formula theo component và tái lắp salt.
- Không dùng `neutral_mass` của evaluator làm input model.

### P4. MARLIN

- Đã chạy và loại khỏi integration path: `0/31` proxy ở budget 64, `0/23`
  timsTOF xử lý được ở budget 32, và candidate duy nhất trên targeted timsTOF
  subset sai connectivity.
- Đã thử head timsTOF mới: Tanimoto tăng `0,218 -> 0,304` nhưng exact coverage
  vẫn `0/31`; không còn lý do tăng decode budget trên head cũ.
- Chỉ mở lại nếu có checkpoint MARLIN được fine-tune trên timsTOF theo split
  key-disjoint, hoặc có bằng chứng transfer dương trên ít nhất hai split ngoài
  proxy.

## 8. Gate trước khi tích hợp

Một hướng Class 3 chỉ được đưa vào submission khi đạt tất cả:

1. Không dùng query key hoặc `neutral_mass` trong train/inference.
2. Có kết quả trên ít nhất một split key-disjoint ngoài proxy.
3. Recall@25 không giảm so với baseline hiện tại.
4. MRR tăng paired và bootstrap CI không nằm hoàn toàn dưới 0.
5. Chạy được dưới `8 GiB` VRAM với BF16.
6. Có smoke test end-to-end trên notebook trước khi nộp.

## 9. Fingerprint rerank: oracle headroom nhưng predictor chưa transfer

Đã chạy tiếp upper bound của decoder formula-conditioned trên đúng 31 ca
Class-3 proxy, dùng `fp_decoder_mixed120k_v2` với oracle formula và oracle
Morgan fingerprint. Kết quả:

| Metric | Giá trị |
|---|---:|
| Query sinh được ít nhất một candidate đúng formula | `2/31` |
| Recall@25 | `1/31` (`3,23%`) |
| Top-1 | `1/31` (`3,23%`) |
| MRR@25 | `0,0323` |

Beam 32 sinh `987` chuỗi thô, trong đó `439` chuỗi là SMILES hợp lệ nhưng
**không có candidate nào khớp formula oracle**. Như vậy formula condition hiện
tại chưa đủ mạnh để ép composition của chuỗi sinh, và bài toán còn bị giới hạn
bởi 6/31 proxy query dài hơn `maxlen=160` cùng 10/31 query multi-component.

Rerank chính candidate list hiện có bằng fingerprint oracle lại cho tín hiệu
dương rõ:

| Rule | Recall@25 | Top-1 | MRR@25 |
|---|---:|---:|---:|
| Baseline candidate order | `5/31` | `1/31` | `0,0579` |
| Oracle Morgan Tanimoto rerank | `5/31` | `4/31` | `0,1326` |

Coverage không đổi, tức gain thuần xếp hạng: candidate đúng vốn có trong list
được đưa lên đầu. Đây là upper bound của phép rerank, không phải kết quả
end-to-end.

Đã thay oracle bằng predictor `spectrum_fp_tanimoto250k_v1`; rerank thực tế
không tăng top-1 và làm MRR giảm còn `0,0507` ở threshold `0,4`. Train thêm
predictor peak-only trên MassBank đã loại 31 key proxy cũng chỉ đạt validation
soft Tanimoto `0,1963`; rerank proxy vẫn `top-1 = 1/31`, MRR `0,0443`.

Thêm DreaMS embedding vào cùng predictor MassBank (82.792 spectrum, train
`80.000` row, 8 epoch, BF16, VRAM đỉnh `0,084 GiB`) nâng validation soft
Tanimoto lên `0,2840`, nhưng kết quả downstream còn tệ hơn: coverage vẫn
`5/31`, còn top-1 giảm về `0/31` ở mọi threshold `0,2-0,5`; MRR tốt nhất chỉ
`0,0397` tại threshold `0,2`, thấp hơn baseline `0,0579`. Vì vậy Tanimoto
validation cao hơn không chuyển thành năng lực xếp hạng trên domain proxy.

Artifact và code:

```text
scripts/eval_c3_fingerprint_rerank.py
artifacts/c3_fingerprint_rerank/proxy_oracle.json
artifacts/c3_fingerprint_rerank/proxy_predicted_timstof.json
artifacts/c3_fingerprint_rerank/proxy_predicted_massbank_v2.json
artifacts/c3_fingerprint_rerank/proxy_predicted_massbank_dreams.json
artifacts/spectrum_fp_massbank_dreams_v1/{metrics.json,config.json,best.pt}
artifacts/fp_decoder_mixed120k_v2/proxy_oracle_fp_formula_128.json
artifacts/fp_decoder_mixed120k_v2/proxy_oracle_fp_formula_32_raw_diag.json
```

Kết luận: hướng fingerprint rerank có headroom top-1 thật, nhưng nút thắt là
độ chính xác của fingerprint dự đoán ngoài domain. Không nối rule oracle vào
submission; ưu tiên tiếp theo là một predictor fingerprint có validation
key-disjoint trên domain LC-ESI/MassBank hoặc một formula-conditioned decoder
có ràng buộc composition mạnh hơn.

## 10. Downstream key-disjoint: MassBank dương, timsTOF âm

Đã train `spectrum_fp_massbank_splitAB_v1` trên `80.000` row MassBank, loại
union key đánh giá hiện có cùng toàn bộ query key của hai split MassBank
(`holdout_total = 1.773`). Split train/validation là key-disjoint:
`57.476 / 5.965` row. Train 10 epoch BF16 trên RTX 3060, VRAM đỉnh
`0,084 GiB`; checkpoint tốt nhất là epoch 8, validation soft Tanimoto
`0,2899`.

Threshold `0,3`, không bảo vệ leader, được chọn **chỉ trên split A**. Split B
và timsTOF chỉ dùng để kiểm tra chuyển giao:

| Domain / candidate list | Baseline top-1 | Rerank top-1 | Baseline MRR | Rerank MRR |
|---|---:|---:|---:|---:|
| MassBank A, 64 query, generated | `7,81%` | `9,38%` | `0,1112` | `0,1249` |
| MassBank A, 64 query, mixed | `6,25%` | `9,38%` | `0,1025` | `0,1247` |
| MassBank B sạch, 41 query, generated | `7,32%` | `9,76%` | `0,1138` | `0,1224` |
| MassBank B sạch, 41 query, mixed | `4,88%` | `9,76%` | `0,0955` | `0,1224` |
| timsTOF seed 0, 192 query, generated | `4,17%` | `3,13%` | `0,0807` | `0,0587` |
| timsTOF seed 0, 192 query, mixed | `2,60%` | `0,52%` | `0,0685` | `0,0254` |

Coverage không đổi trong mọi so sánh; đây là gain/rank loss thuần xếp hạng.
Paired bootstrap MRR trên MassBank A là `+0,0137`, CI 95%
`[-0,0406, +0,0701]`; split B sạch generated là `+0,0086`, CI
`[-0,0357, +0,0592]`; split B sạch mixed là `+0,0269`, CI
`[-0,0256, +0,0864]`. Vì các CI đều chứa 0, chưa thể coi đây là gain ổn định.

Trên 31 proxy timsTOF, checkpoint này tăng top-1 `1/31 -> 2/31` và MRR
`0,0579 -> 0,0700` ở threshold `0,3`, nhưng mẫu quá nhỏ. Trên candidate list
timsTOF 192 query, mọi threshold `0,2-0,5` đều làm MRR thấp hơn baseline;
cấu hình tốt nhất vẫn chỉ đạt `0,0624` cho generated và `0,0328` cho mixed.
`protect_leader` giữ top-1 nhưng MRR vẫn giảm còn `0,0724` và `0,0467`.

Kết luận: fingerprint rerank là tín hiệu domain MassBank, không phải một cải
tiến có thể nối vào pipeline timsTOF hiện tại. Hướng tiếp theo cần tối ưu
trực tiếp trên candidate list timsTOF bằng listwise/candidate-level ranker,
hoặc bổ sung dữ liệu timsTOF/multi-component đủ lớn để validation downstream
ổn định hơn.

Artifact:

```text
scripts/eval_massbank_fp_rerank.py
artifacts/spectrum_fp_massbank_splitAB_v1/{best.pt,config.json,metrics.json}
artifacts/massbank_fp_rerank/summary.json
artifacts/massbank_fp_rerank/paired_bootstrap_t030.json
artifacts/massbank_fp_rerank/holdoutB_clean41_predicted_t030_summary.json
artifacts/massbank_fp_rerank/holdoutB_clean41_predicted_mixed_t030_summary.json
artifacts/timstof_fp_rerank/summary.json
artifacts/timstof_fp_rerank/seed0_adapter_generated_sweep.json
artifacts/timstof_fp_rerank/seed0_adapter_mixed_sweep.json
artifacts/timstof_fp_rerank/seed0_adapter_generated_protect_sweep.json
artifacts/timstof_fp_rerank/seed0_adapter_mixed_protect_sweep.json
```

## 11. Mở gallery parent sang toàn bộ cấu trúc train

Thí nghiệm này giữ nguyên query timsTOF và thay gallery parent timsTOF bằng
toàn bộ `270.028` key duy nhất trong train. Query key của split hiện tại bị loại
khỏi gallery; mọi candidate vẫn phải qua neutral mass `10 ppm`, edit rules và
fragment vocabulary như cấu hình Phase 5. DreaMS adapter được dùng cho cả query
và gallery; proxy không tham gia chọn tham số.

Kết quả parent 8:

| Split | Rule | Coverage | Top-1 | Generated MRR@25 |
|---|---|---:|---:|---:|
| seed 0 | timsTOF gallery | 31/192 | 8/192 | 0.08067 |
| seed 0 | all-instrument gallery | 31/192 | 10/192 | **0.08588** |
| seed 1 | timsTOF gallery | 13/192 | 5/192 | 0.03929 |
| seed 1 | all-instrument gallery | **15/192** | **6/192** | **0.04606** |

Như vậy seed 1 tăng 2 hit và seed 0 giữ coverage nhưng tăng top-1. Artifact:

```text
artifacts/timstof_fragment_editing_allgallery_adapter_seed0.json
artifacts/timstof_fragment_editing_allgallery_adapter_seed1.json
```

Gộp candidate top-25 của hai gallery bằng score (`scripts/merge_c3_gallery_channels.py`):

| Split | Union coverage | Union top-1 | Union MRR@25 | Paired delta vs timsTOF gallery |
|---|---:|---:|---:|---:|
| seed 0 | **32/192** | 9/192 | 0.08588 | +0.00521, CI `[0, +0.01563]` |
| seed 1 | **15/192** | 6/192 | 0.04606 | +0.00677, CI `[-0.00035, +0.01910]` |

Trên 371 key duy nhất của hai split, lấy trung bình recall theo key:
MRR `0.06006 -> 0.06356`, delta `+0.00350`, bootstrap 50.000 lần CI
`[-0.00018, +0.00988]`, `P(better)=0.863`. Đây là hướng dương nhưng chưa vượt
gate CI-above-zero; candidate set cũng chỉ là top-25 union, không phải một
generator mới.

Parent 16 trên all-gallery seed 0 tăng coverage lên `33/192` nhưng top-1 giảm
về `8/192` và MRR còn `0.08072`. RRF giữa parent-8 và parent-16 (base weight
`0.7`, rank constant `2`) đạt `34/192`, top-1 `10/192`, MRR `0.08911`; đây là
upper-bound nhỏ của việc thêm parent, không phải cấu hình đủ để ship. Cần chạy
seed 1 trước khi chọn parent count. Kết quả seed 1 đã chạy: parent 16 giữ
`15/192` nhưng MRR giảm `0.04606 -> 0.04369`; RRF parent 8/16 không thêm
coverage hay MRR. Vì vậy parent 8 vẫn là cấu hình mặc định và parent 16 bị loại.

Kiểm tra cross-domain trên 31 proxy MassBank: parent Tanimoto median tăng
`0.176 -> 0.242`, nhưng Recall@25 vẫn `0/31`, MRR vẫn `0`. Vì vậy không được
biến kết quả all-gallery timsTOF thành claim hidden hay claim tổng quát hoá.

Code hỗ trợ:

```bash
# Một gallery:
.venv/bin/python scripts/eval_timstof_analog_editing.py \
    --train artifacts/gen_train_combined_50k_v5.parquet \
    --embeddings artifacts/gen_train_combined_50k_v5_dreams_adapter.npy \
    --instrument timsTOF --gallery-instrument all \
    --fragment-vocabulary artifacts/timstof_fragment_vocabulary.json \
    --parent-rerank-spectra --parent-pool 256 \
    --out artifacts/timstof_fragment_editing_allgallery_adapter_seed0.json

# Gộp hai report:
.venv/bin/python scripts/merge_c3_gallery_channels.py \
    --base artifacts/timstof_fragment_editing_adapter_seed0.json \
    --expanded artifacts/timstof_fragment_editing_allgallery_adapter_seed0.json \
    --fusion score --out artifacts/c3_gallery_union_seed0
```

## 12. External candidate + fragment channel

`scripts/eval_c3_external_fragment_channel.py` kiểm tra các structure pool
COCONUT, PubChemLite, LOTUS và ChEBI/LMSD. Script so khối lượng ứng viên với
neutral mass **hoặc precursor-ion mass**, vì một số pool lưu dạng ion/salt;
đây là lỗi đã sửa so với audit neutral-mass-only trước đó. Candidate ngoài
được chấm bằng MetFrag-lite, chỉ được chèn sau leader, không được đổi rank 1,
và bị chặn khi library confidence `>=0.9`.

Trên 31 proxy đã đóng băng:

| Rule | Coverage | Top-1 | MRR@25 |
|---|---:|---:|---:|
| Frozen candidates | 5/31 | 1/31 | 0.05794 |
| `top1_m0.02_all` | 6/31 | 1/31 | 0.07407 |
| `top9_m0.02_all` | **7/31** | 1/31 | **0.07730** |

`top9_m0.02_all` chèn 63 candidate vào 7 query; hai coverage mới là
`c3p027` và `c3p029`. Trên timsTOF seed-0 analog holdout, external pool có
**0 exact hit**, và mọi policy thử đều giữ MRR `0.0044056`; vì vậy đây là
proxy coverage signal, không phải hidden timsTOF gain. Quyết định: giữ channel
offline và không dùng nó để thay candidate list hiện tại.

Code/artifact:

```text
scripts/eval_c3_external_fragment_channel.py
artifacts/c3_external_fragment_channel/report.json
artifacts/c3_external_fragment_channel/per_query_inputs.csv
```

## 13. DreaMS base + adapted-embedding ensemble

Thí nghiệm ngày 2026-11-12 dựng thêm split timsTOF seed 2 và loại đúng 192
query seed 2 khỏi train adapter. Audit cho `missing_from_exclusion=0`, nên
split này không bị nhìn thấy khi train.

Trên seed 2, all-instrument gallery, parent 8 và fragment vocabulary:

| Rule | Coverage@25 | MRR@25 |
|---|---:|---:|
| DreaMS gốc | 18/192 | 0.05378 |
| Adapted DreaMS | 21/192 | 0.06557 |

Paired delta `+0.01179`, 95% CI `[+0.00214, +0.02568]`.

Thay vì chọn một embedding, hợp nhất top-25 của hai channel bằng RRF đối xứng
(`base_weight=0.5`, `rank_constant=2`):

| Split | Base MRR | Ensemble MRR | Coverage base | Coverage ensemble |
|---|---:|---:|---:|---:|
| seed 0 | 0.07737 | 0.08950 | 26/192 | 31/192 |
| seed 1 | 0.04059 | 0.04151 | 12/192 | 13/192 |
| seed 2 | 0.05378 | 0.06129 | 18/192 | 21/192 |

Trên 543 query key duy nhất của ba split: MRR `0.05914 -> 0.06608`, paired
delta `+0.00694`, 95% CI `[+0.00326, +0.01137]`, 18 key tốt hơn và 1 key
xấu hơn. Đây là tín hiệu candidate-channel timsTOF mạnh nhất trong các thí
nghiệm Class-3 hiện có, nhưng vẫn chưa phải hidden-test gain.

Một bonus theo `fragment support` đã bị loại: dương nhẹ trên seed 0/1 nhưng
seed 2 giảm `-0.00087`, tức không ổn định qua split mới.

Code/artifact:

```text
scripts/build_timstof_holdout_keys.py
scripts/eval_c3_dreams_ensemble.py
artifacts/dreams_adapter_seed2_excl_v1/best.pt
artifacts/timstof_fragment_editing_allgallery_dreams_seed2.json
artifacts/timstof_fragment_editing_allgallery_adapter_seed2.json
artifacts/c3_dreams_ensemble_rrf_w05k2/report.json
```
