# Class-2 learned ranker: train, transfer và leakage audit

Ngày chạy: 2026-11-11.

Mục tiêu: huấn luyện một candidate ranker thật cho Class 2, đo bằng
`MRR@25`/coverage/top-1, rồi kiểm tra xem nó có chuyển được từ domain
MassBank sang timsTOF holdout hay không. Báo cáo này chỉ ghi kết quả đo được;
không có submission nào được tạo.

## 1. Kết luận ngắn

1. **Trong domain MassBank Class-2, ranker học được thắng rõ.** LightGBM
   `lambdarank` đạt `MRR@25 = 0.5114` ở chế độ tail-safe, so với base
   `0.4509` và tail-safe GLACIER `0.4775`; paired gain so với base
   `+0.0604`, 95% CI `[+0.0472, +0.0745]`.
2. **Nhưng nó không transfer sang timsTOF holdout.** Cùng model, cùng feature
   builder, chạy trên 400-molecule holdout: tail-safe `0.7866` so với base
   `0.8052` (paired `-0.0186`, CI `[-0.0279, -0.0096]`). Chế độ chỉ xếp lại
   trong list gốc gần trung tính (`-0.0030`, CI có chứa 0).
3. **Không được dùng `prefusion`/`base_tail`/`fusion_overflow` làm feature
   nếu chưa audit provenance.** Trên holdout, `prefusion` có đáp án ở rank 1
   tới `191/200` molecule FULL (95.5%). Một ranker dùng feature này đạt
   `0.9802` MRR trong CV, nhưng đó là leakage từ pool/FPNet, không phải
   generalization.
4. **Trên holdout, feature “honest” vẫn có tín hiệu học được**: LightGBM CV
   theo molecule đạt `0.8959` full và `0.8267` tail-safe, so với base
   `0.8052`. Đây là diagnostic trên chính holdout, không phải bằng chứng
   deploy vì holdout đã bị nhiễm ở tầng pool/FPNet.
5. **Kết luận triển khai: giữ ranker ngoài submission.** Nó là một experiment
   offline có ích để hiểu feature, nhưng chưa có bằng chứng transfer sạch.
   Muốn ship phải train trên một timsTOF development set riêng, có pool loại
   trừ evaluation keys và FPNet fold-safe.

## 2. Dữ liệu và feature

### Domain huấn luyện

- 248 query MassBank thuộc domain Class-2 cố định của repo
  (`artifacts/validation_external.parquet` + `pubchem_cov`).
- 15.695 candidate rows sau khi gộp 6 nguồn:
  `base`, `pc`, `eng`, `pref`, `tail`, `overflow`.
- Đáp án có mặt trong union ở 193/248 query (77.8%); base list có 180/248.
- Một group = một query; nhãn 1 chỉ cho candidate trùng InChIKey14 với đáp án.

### Domain transfer

- 400 molecule end-to-end holdout (`holdout/truth.csv`):
  - 200 FULL = Class-2;
  - 200 PART = Class-1.
- Candidate table lấy từ run
  `artifacts/holdout_runs/apexfull-ds-pub/e004_candidate_inputs.json`,
  `pc_lists.json`, `eng_lists.json`, `submission.csv`.
- 38.480 candidate rows; coverage 400/400.
- Neutral mass tính từ `holdout/query_keys.csv` bằng `src.casmi.chem.neutral_mass`.

### Feature

64 feature khi có GLACIER, 58 feature khi bỏ GLACIER:

- rank/membership của 6 nguồn: `rank_*`, `has_*`, `inv_rank_*`;
- RRF score/z-score và số nguồn chứa candidate;
- GLACIER score/z-score/rank (chỉ có ở 209/248 query MassBank);
- signed/absolute mass ppm, các cửa sổ 3/10/20 ppm;
- formula match với leader/pref/pc và formula có trong base top-3;
- Tanimoto Morgan r2 tới base rank-1/2/top-5, pref rank-1, pc rank-1;
- descriptor: heavy atoms, rings, aromatic rings, hetero, N/O/S/halogen,
  rotatable bonds, fraction Csp3, HBD/HBA, charge, stereo centers, MW;
- query-level: số candidate, số base candidate, có GLACIER hay không.

Feature `pref`/`tail`/`overflow` và RRF chỉ được dùng trong thí nghiệm
“leaky” để chẩn đoán. Khi làm “honest”, các feature này bị loại bỏ, cùng với
`n_sources` và `query_n_candidates`.

## 3. LightGBM trên MassBank

### Cấu hình

- `objective=lambdarank`, `label_gain=[0, 1]`;
- 200–1000 cây, early stopping 80, `lr=0.05`, `num_leaves=15`,
  `min_data_in_leaf=30`, `feature_fraction=0.8`, `bagging=0.8`;
- 5 repeat × 5 fold, GroupKFold theo query;
- chọn epoch theo validation MRR, không theo loss;
- median best iteration: 48 (có GLACIER).

### Kết quả OOF

| Rule | MRR@25 | Coverage | Top-1 |
|---|---:|---:|---:|
| Base list | 0.4509 | 180/248 | 0.3427 |
| Tail-safe GLACIER 0.5 | 0.4775 | 183/248 | 0.3427 |
| LTR full | **0.6034** | 192/248 | **0.5161** |
| LTR tail-safe | **0.5114** | 192/248 | 0.3427 |
| LTR tail-safe + GLACIER gate | 0.5040 | 189/248 | 0.3427 |

Paired bootstrap 4.000 lần:

| So sánh | Delta | 95% CI | P(better) |
|---|---:|---|---:|
| LTR full vs base | +0.1525 | [+0.1168, +0.1883] | 1.000 |
| LTR tail-safe vs base | +0.0604 | [+0.0472, +0.0745] | 1.000 |
| LTR tail-safe vs GLACIER | +0.0339 | [+0.0220, +0.0466] | 1.000 |

Đây là gain rất lớn trong domain MassBank. Nhưng chính vì lớn, nó phải được
kiểm tra transfer trước khi tin.

## 4. Transfer sang timsTOF holdout

Train trên 248 MassBank query, bỏ toàn bộ feature GLACIER (vì holdout run
không export score), rồi chấm 400 holdout molecule.

| Rule | ALL | FULL (Class-2) | PART (Class-1) |
|---|---:|---:|---:|
| Base | **0.8052** | **0.7017** | **0.9088** |
| LTR full | 0.7588 | 0.6678 | 0.8498 |
| LTR full, base-only | 0.7984 | 0.7111 | 0.8858 |
| LTR tail-safe | 0.7866 | 0.6770 | 0.8963 |
| LTR tail-safe, base-only | 0.8022 | 0.7015 | 0.9030 |

Paired delta vs base:

| Rule | Delta ALL | 95% CI |
|---|---:|---|
| LTR full | -0.0464 | [-0.0680, -0.0251] |
| LTR full base-only | -0.0068 | [-0.0260, +0.0123] |
| LTR tail-safe | -0.0186 | [-0.0279, -0.0096] |
| LTR tail-safe base-only | -0.0030 | [-0.0108, +0.0048] |

**Không có biến thể nào dương.** Tail-safe chỉ xếp lại tail gần như trung
tính; full rerank làm mất điểm. Đây là negative transfer, đúng với cảnh báo
“candidate set và score distribution khác domain”.

## 5. Leakage audit: `prefusion` gần oracle

Trên holdout:

| Feature | FULL top-1 trùng truth |
|---|---:|
| `prefusion` rank 1 | 191/200 = 95.5% |
| `prefusion` rank 1, PART | 175/200 = 87.5% |

Một LightGBM chỉ dùng feature list/rank đạt `0.9802` MRR toàn bộ holdout;
feature set “physical” (vẫn còn `tani_pref1`, `formula_match_pref`) đạt
`0.9540`. Khi bỏ hết `pref`/`tail`/`overflow`/RRF, con số rơi về gần base.

Nguyên nhân: holdout tạo `train.parquet` đã lọc nhưng **pool ứng viên tĩnh**
(`pool_meta.parquet`, `pool_fp.npy`, FPNet) vẫn chứa cấu trúc của các molecule
holdout. `prefusion` là output trung gian của base engine, nên nó có thể
khớp chính xác cấu trúc query. Đây là leakage provenance, không phải một
feature deployable.

Hệ quả:

- Không dùng `prefusion`/`base_tail`/`fusion_overflow` để chọn model hay báo
  cáo gain.
- Nếu muốn đánh giá transfer, phải dùng candidate pool đã loại key evaluation
  và FPNet fold-safe; hoặc chỉ dùng feature có nguồn gốc từ query
  (mass/formula/base list) và chấp nhận gain nhỏ hơn.

## 6. Diagnostic “honest” trên holdout

Đây chỉ là **feature-signal diagnostic**, không phải kết quả deploy. Nhãn
holdout chỉ được dùng bên trong GroupKFold theo molecule.

| Feature set | MRR ALL | MRR FULL | MRR PART |
|---|---:|---:|---:|
| Base | 0.8052 | 0.7017 | 0.9088 |
| Honest full | **0.8959** | **0.9126** | 0.8792 |
| Honest tail-safe | 0.8267 | 0.7393 | **0.9142** |
| Honest no-ENG full | 0.8216 | 0.7451 | 0.8981 |
| Honest no-ENG tail-safe | 0.8108 | 0.7126 | 0.9089 |

Tín hiệu có thật trong domain timsTOF. Nhưng vì holdout bị nhiễm ở tầng pool
và FPNet, không thể biến con số này thành claim hidden. Muốn khai thác phải
tạo một development set timsTOF khác, không dùng chính 400 molecule này để
train/chọn model.

## 7. Neural ranker trên RTX 3060

Đã train một MLP listwise nhỏ trên Vast RTX 3060 (VRAM cap 25% để không
tranh chấp với các job khác):

- input 58 feature (bỏ GLACIER);
- 64 → 64 → 1, GELU, dropout 0.1;
- listwise softmax CE + 0.1 × pointwise BCE;
- AdamW, 60 epoch, early stopping theo validation MRR;
- 3 repeat × 5 fold.

Full run 3 repeat × 5 fold (43 feature honest):

| Domain | Rule | MRR@25 | Top-1 |
|---|---:|---:|---:|
| MassBank (193 query có đáp án) | Base | 0.5794 | 0.4404 |
| MassBank | MLP full | **0.7128** | **0.5855** |
| MassBank | MLP tail-safe | 0.6411 | 0.4404 |
| timsTOF holdout ALL | Base | **0.8052** | 0.6675 |
| timsTOF holdout ALL | MLP full | 0.7423 | 0.6400 |
| timsTOF holdout ALL | MLP tail-safe | 0.7561 | 0.6675 |
| timsTOF holdout FULL | Base | **0.7017** | 0.5000 |
| timsTOF holdout FULL | MLP full | 0.6131 | 0.4700 |
| timsTOF holdout FULL | MLP tail-safe | 0.6281 | 0.5000 |

MLP lặp lại đúng pattern của LightGBM: chỉ dương khi dùng feature leaky;
honest transfer âm. Smoke 1 repeat với feature leaky cho `0.8342` ALL, còn
honest cho `0.7515`; full honest còn tệ hơn. Điều này xác nhận kết luận không
phải do chọn model.

## 8. Quyết định

1. Không nối ranker vào submission hiện tại.
2. Giữ `artifacts/c2_ltr_ranker/` làm bằng chứng trong-domain.
3. Giữ `artifacts/c2_ltr_transfer_smoke/` và
   `artifacts/c2_holdout_ltr_cv_honest/` làm bằng chứng negative/leakage.
4. Hướng tiếp theo đúng:
   - tạo timsTOF development set riêng, key-disjoint với holdout/hidden;
   - pool loại bỏ mọi evaluation key;
   - FPNet fold-safe hoặc retrain không thấy evaluation molecules;
   - train ranker chỉ trên feature có provenance sạch;
   - chọn theo paired MRR, không theo top-1 đơn lẻ.

## 9. Artifact và lệnh chạy

Artifact chính:

- `artifacts/c2_ltr_ranker/report.json`
- `artifacts/c2_ltr_ranker/feature_importance.csv`
- `artifacts/c2_ltr_ranker/lightgbm_ranker.txt`
- `artifacts/c2_ltr_ranker/candidate_rows.parquet`
- `artifacts/c2_ltr_transfer_smoke/report.json`
- `artifacts/c2_holdout_ltr_cv_honest/report.json`
- `artifacts/c2_ltr_transfer_smoke/holdout_per_query.csv`
- `artifacts/c2_mlp_honest_full/report.json`
- `artifacts/c2_mlp_honest_smoke/report.json`

Lệnh:

```bash
# Trong-domain MassBank, có GLACIER
.venv/bin/python scripts/train_c2_ltr_ranker.py \
    --repeats 5 --folds 5 --threads 8 \
    --out artifacts/c2_ltr_ranker

# Transfer sang timsTOF holdout, bỏ GLACIER
.venv/bin/python scripts/eval_c2_ltr_transfer.py \
    --repeats 2 --folds 5 --threads 8 \
    --out artifacts/c2_ltr_transfer_smoke

# Diagnostic feature signal trên holdout (không deploy)
.venv/bin/python scripts/eval_c2_holdout_ltr_cv.py \
    --only honest,honest_no_eng \
    --repeats 3 --folds 5 \
    --out artifacts/c2_holdout_ltr_cv_honest

# MLP trên RTX 3060 (chạy trên Vast)
python scripts/train_c2_mlp_ranker.py \
    --honest \
    --train-table candidate_rows.parquet \
    --transfer-table holdout_candidate_rows.parquet \
    --transfer-truth truth.csv \
    --out mlp_honest_full \
    --repeats 3 --folds 5 --epochs 60 --device cuda
```

## 10. Bài học

- Ranker học được có thể rất mạnh trong một domain hẹp, nhưng feature
  distribution của pipeline không transfer tự động.
- Một candidate list trung gian có thể gần oracle vì pool/FPNet đã thấy
  evaluation structure; phải audit trước khi dùng làm feature.
- `MRR` trong-domain không thay thế được key-disjoint transfer.
- Chọn model theo MRR, không theo loss; nhưng MRR trên holdout bị nhiễm cũng
  không đủ.

## 11. Source-supported mass prior (honest, gated)

Đây là rule vật lý nhỏ, không học trên nhãn: chỉ xét candidate hạng 2-3
(`search_ranks=3`) sau base order. Nếu leader lệch tâm khối lượng `-1.5 ppm`
quá `5 ppm`, candidate gần tâm trong `±3 ppm` và xuất hiện trong cả `base` lẫn
`engine2` thì hoán đổi candidate đó lên hạng 1. Candidate set, độ dài list và
coverage không đổi; nếu gate không đủ điều kiện, thứ tự giữ nguyên.

Trên 248 query MassBank Class-2:

| Rule | MRR@25 | Coverage | Top-1 |
|---|---:|---:|---:|
| Base order | 0.4509199593 | 180/248 | 0.3427419355 |
| + honest `base`/`engine2` source-count prior | **0.4610006045** | 180/248 | **0.3588709677** |

Paired delta `+0.0100806452`, bootstrap 95% CI `[+0.0020161290, +0.0208333333]`;
4 query tốt hơn, 0 query xấu hơn, 244 tie, 18 leader moves và 0 truth-rank
loss. Library gate thật `<0.9` đã được replay trên 248 query: chỉ 3 query có
`library_max >= 0.9`, và cả 4 query đem lại gain đều nằm dưới gate. Vì vậy
delta gated vẫn là `+0.0100806452`, không phải số offline bỏ qua library gate.

Trên timsTOF 400-molecule holdout, base order là `0.8052113095`; rule là no-op
theo MRR, coverage và top-1, với 2 leader moves và 0 truth-rank loss. Đây là
candidate để thử end-to-end Class-2, không phải bằng chứng hidden test.

Các surface cũ có `pref`/`tail`/`overflow` hoặc GLACIER không được dùng làm
khuyến nghị submission: six-source partition làm timsTOF giảm
`0.1078875`, còn tail-safe GLACIER từng cho `0.4775049 -> 0.4956501` nhưng
không sạch dưới strict NIST gate. Chúng chỉ còn là negative control.

Runtime overlay là `kaggle/overlays/class2_honest_mass_prior.py`:

- neutral mass lấy từ `precursor_mz` và adduct thật, median theo molecule;
- source count chỉ dùng `base` và `engine2`, không dùng `pref`, `tail`,
  `overflow` hoặc GLACIER;
- yêu cầu `library_max <0.9`, giữ nguyên candidate array và fallback về list cũ
  nếu thiếu mass/feature/artifact;
- audit ghi status, source count, ppm và leader move.

Builder tạo notebook từ source 0.487 tại `kaggle/fork-c2honest-487`; cell cũ
được đặt `UNION_MASS_MIN_SOURCES = 99` để tắt mass prior union, và honest
overlay chỉ được append đúng một lần. Kaggle smoke v1 đã chạy xong trên 12 phân
tử visible: GLACIER load/scoring thành công, overlay ghi
`CLASS2_HONEST_MASS`, `candidate_set_unchanged=true`, và không có exception.
Audit có `12` `library_gate` cùng `388` placeholder `too_short`, nên visible
smoke không exercise branch move; branch đó được phủ bằng unit test và gated
proxy. Submission ref `58265197` đã được gửi lúc `2026-11-12 07:26 UTC` và đang
`PENDING`; chưa có score.

Code, artifact và lệnh:

```text
kaggle/overlays/class2_honest_mass_prior.py
scripts/build_class2_honest_variant.py
artifacts/c2_honest_mass_prior_gate/report.json
artifacts/c2_honest_mass_prior_gate/audit.json
artifacts/c2_honest_mass_prior_gate/submission.csv
artifacts/c2honest_smoke/class2_honest_mass_audit.json
artifacts/c2honest_smoke/execution_receipt.json
```

```bash
.venv/bin/python scripts/build_class2_honest_variant.py
.venv/bin/python scripts/eval_mass_rank_prior.py \
    --table artifacts/c2_ltr_ranker/candidate_rows.parquet \
    --out /var/tmp/casmi-research-2026-11-12/c2-honest-pre-gate \
    --search-ranks 3 --min-sources 2 --leader-off 5 --free 3
```
