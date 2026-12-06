# Class-3 verifier: asset audit và panel 250-NP

Ngày chạy: 2026-11-11.

Mục tiêu: kiểm tra xem có thể tái lập channel Class-3 của
`heliosli/casmi26-0-488` (decoder + verifier + chèn rank 2/3) hay không; nếu
asset thiếu, dùng panel 250 natural product có sẵn để đo hướng verifier.

## 1. Kết luận ngắn

1. **Decoder/verifier của Heliosli không public.** Kernel metadata chỉ attach
   competition data, fold-safe FPNet, natural-product panel/knowledge và các
   asset của pipeline; không có `denovo_v3.pt`, `denovo_zstats.npz`,
   `denovo_model.py`. Cell `_pushgen_a` tự skip khi thiếu asset.
2. **Vì vậy điểm 0.488 của notebook không chứng minh channel Class-3
   generator đã chạy.** Đó là base pipeline + RR3/FRIGID và các overlay khác.
3. **Panel 250-NP có sẵn và cho tín hiệu dương cho verifier.** Trên scenario
   `structure_removed_from_pool`, LightGBM verifier đạt `MRR@25 = 0.3910` so
   với ranker gốc `0.3605`; paired `+0.0305`, 95% CI `[+0.0149, +0.0473]`,
   coverage không đổi `99/250`.
4. **Gain không đến từ fold-safe FPNet.** Bỏ toàn bộ feature FPNet vẫn
   `0.3910`. Bỏ prior/documentation còn `0.3870`; chỉ ranker + metadata còn
   `0.3847` (`+0.0241`, CI `[+0.0112, +0.0384]`).
5. **Đây vẫn là proxy, chưa phải hidden-test claim.** Panel được chọn từ
   training file và các số tuyệt đối lạc quan; phải thử trên 31-case proxy
   độc lập trước khi nối vào submission.

## 2. Asset audit

Notebook gốc: `/tmp/casmi-research/heliosli-0488/casmi26-0-488.ipynb`.

Cell `_pushgen_a` tìm:

```text
casmi26-fold-safe-fpnet/fpnet_fold0.pt
denovo_v3.pt
denovo_zstats.npz
denovo_model.py
casmi v4 code (casmi.engine)
```

Nếu thiếu bất kỳ asset nào, cell in:

```text
[pushgen] skipped: missing {...}
```

và không tạo `push_gen.json`; cell B không chèn gì.

Kernel `dataset_sources` có:

- `dmitriigluzdov/casmi26-fold-safe-fpnet`;
- `dmitriigluzdov/casmi26-natural-product-knowledge-table`;
- `dmitriigluzdov/casmi26-natural-product-panel-benchmark`;
- các asset pipeline (`v4g`, PubChem prior, catalogue);
- một số entry rỗng (khả năng là dataset private/đã gỡ).

Không có dataset public nào chứa `denovo_v3.pt` hoặc `denovo_model.py` tại
thời điểm khảo sát. Vì vậy không thể tái lập nguyên pipeline Heliosli.

## 3. Panel benchmark thay thế

Đã tải:

```text
dmitriigluzdov/casmi26-natural-product-panel-benchmark
```

vào `data/external/casmi26_panel/`.

Nội dung dùng được:

- `panel.parquet`: 250 NP, mass, số spectrum, adduct;
- `main_candidates.parquet`: candidate list của pipeline cho 3 scenario;
- `pubchem_candidates.parquet`: 1.94M candidate + FPNet/PubChem prior;
- `panel_fpnet_scores.parquet`: fold-safe FPNet score;
- `casmi26-identity-disjoint-validation-folds/`: fold identity/scaffold.

Scenario chọn: `structure_removed_from_pool` — cấu trúc đáp án bị bỏ khỏi
pool, giống Class-3 nhất.

- 28.455 candidate rows;
- 250 molecule;
- 99/250 molecule còn đáp án trong candidate list;
- baseline `ranker_score` MRR `0.3605`, coverage `0.396`, top-1 `0.340`.

## 4. Verifier

### Feature

22 feature:

- `rank`, `ranker_score`, `score_z`, `score_gap`;
- `popularity`, `log_popularity`;
- `in_pool`, `is_generated`, `pool_source` one-hot;
- `formula_freq`, `formula_matches_leader`, `formula_is_mode`;
- `lib_max`, `lib_high`;
- `fold0_full`, `fold0_partial`, `fpnet_ab`;
- `log_substances`, `log_pubmed`, `log_patents`, `np_flags`.

Không dùng SMILES, không dùng candidate key, không dùng molecule id làm
feature.

### Train/eval

- LightGBM `lambdarank`, 5 fold theo `fold_identity` của identity-disjoint
  dataset;
- early stopping theo NDCG@25;
- OOF MRR trên toàn bộ 250 molecule, molecule không có đáp án trong list
  được tính 0;
- paired bootstrap 4.000 lần theo molecule.

## 5. Kết quả

| Feature set | MRR@25 | Top-1 | Coverage | Delta vs ranker |
|---|---:|---:|---:|---:|
| Ranker gốc | 0.3605 | 0.340 | 0.396 | - |
| Verifier đầy đủ | **0.3910** | **0.388** | 0.396 | **+0.0305** |
| Bỏ FPNet | 0.3910 | 0.388 | 0.396 | +0.0305 |
| Bỏ prior/documentation | 0.3870 | 0.384 | 0.396 | +0.0265 |
| Ranker + metadata (bỏ FPNet + prior) | 0.3847 | 0.380 | 0.396 | +0.0241 |
| Bỏ formula | 0.3910 | 0.388 | 0.396 | +0.0305 |

Paired CI của verifier đầy đủ: `[+0.0149, +0.0473]`, `P(better)=1.0`.

Nhận xét:

- Coverage không đổi; gain thuần xếp hạng.
- Fold-safe FPNet không đóng góp trong panel này; feature ranker + nguồn
  candidate + formula/pool là chính.
- Formula feature cũng không đổi kết quả; model dùng rank/source/score.
- Đây là tín hiệu đáng thử, không phải bằng chứng transfer.

## 6. Vì sao chưa nối vào submission

1. Panel lấy từ training file; absolute MRR lạc quan. Chỉ delta giữa hai rule
   là đáng tin hơn.
2. Candidate list trong hidden test có thể khác phân bố; đặc biệt
   `pool_source`/generated ratio.
3. Candidate list export 31-case giờ đã có trong `artifacts/c3export_out/`;
   verifier vẫn không được nối vào submission vì kết quả proxy không đạt gate
   CI (xem §8).
4. Heliosli decoder thiếu, nên không thể tái lập đúng sample count/loglik.

## 7. Việc tiếp theo

1. Chạy lại `kaggle/ho-c3proxy` với một cell export:
   - `submission.csv`;
   - candidate rows + ranker score + source + formula + FPNet score;
   - `e004_candidate_inputs.json` nếu có.
2. Áp verifier panel đã train lên 31-case proxy, chỉ chèn candidate vào rank
   2/3, không đổi rank 1.
3. Chấp nhận nếu:
   - coverage không giảm;
   - paired MRR tăng, CI không chứa 0;
   - exact hits không đổi hoặc tăng.
4. Nếu không transfer, dừng hướng verifier panel và quay lại cải thiện
   fragment vocabulary/analog editing.

## 8. Kết quả proxy 31-case

Kernel riêng `nguynhucng/casmi26-ho-c3export` đã chạy xong:
775 candidate rows / 31 molecule, đúng 25 candidate mỗi molecule, không thiếu
`candidate_key`; ICEBERG và GLACIER đều `status=ok`. Các file
`submission.csv`, `frozen_candidate_evidence.parquet` và
`e004_candidate_inputs.json` đã được tải về `artifacts/c3export_out/`.

Baseline theo rank histogram `1, 3, 3, 13, 19` có:

- `Recall@25 = 0.161` (`5/31`);
- `top1 = 0.032`;
- MRR đúng = `0.0579`.

`c3export_result.json` báo `0.0664` vì score cell cũ cộng `1/99` cho molecule
không có đáp án. Đây là lỗi metric, không phải kết quả thật; file đã sửa là
`artifacts/c3export_out/c3export_result_corrected.json`.

Verifier no-FPNet, giữ nguyên rank 1 và chỉ đổi slot 2/3:

| Rank feature | MRR trước | MRR sau | Delta | 95% CI | Coverage |
|---|---:|---:|---:|---:|---:|
| Final candidate rank | 0.0579 | 0.0579 | 0.0000 | `[0.0000, 0.0000]` | `5/31` |
| `prefusion_rank` aligned | 0.0579 | 0.0687 | **+0.0108** | `[0.0000, +0.0269]` | `5/31` |

Ở cấu hình `prefusion_rank`, hai truth từ rank 3 được đưa lên rank 2
(`c3p008`, `c3p020`), nhưng CI vẫn chứa 0 vì chỉ có 5 hit và 31 molecule.
Không có hit mới và coverage không tăng. Diagnostic full-tail cũng chỉ đạt
`+0.0014` với CI chứa 0, nên không đủ để đổi submission.

**Quyết định:** không nối verifier panel vào submission. Panel result
`0.3910` không transfer đủ qua proxy 31-case; hướng tiếp theo là cải thiện
analog/fragment editing, không tiếp tục tối ưu verifier này.

## 9. Export và evaluator đã triển khai

Builder `scripts/build_c3proxy_notebook.py` chèn exporter ngay sau toàn bộ
overlay và trước cell chấm điểm. Exporter nằm trong
`scripts/c3_evidence_export.py`; nó không sửa `submission.csv`, ghi
`frozen_candidate_evidence.parquet` với candidate rank, source rank,
RRF score, formula, library max, ICEBERG/GLACIER và PubChem evidence.

Evaluator `scripts/eval_c3proxy_verifier.py` giữ cố định rank 1 và chỉ cho
verifier đổi các slot 2/3. Nó báo paired bootstrap MRR, coverage và per-query
rank. Model dùng cho thí nghiệm là
`artifacts/panel_verifier_no_fpnet_model/lightgbm_verifier.txt` (ablation
không FPNet; kết quả panel giống bản đầy đủ).

Lệnh tạo và chạy kernel export:

```bash
PROXY_TAG=c3export PROXY_OUT=ho-c3export \
  C3P_ID=nguynhucng/casmi26-ho-c3export \
  .venv/bin/python -I scripts/build_c3proxy_notebook.py

export KAGGLE_CONFIG_DIR=$HOME/.kaggle-289
kaggle kernels push -p kaggle/ho-c3export
kaggle kernels output nguynhucng/casmi26-ho-c3export -p artifacts/c3export_out
```

## 10. Artifact

- `data/external/casmi26_panel/` — panel 250-NP;
- `scripts/eval_panel_verifier.py`;
- `scripts/c3_evidence_export.py`;
- `scripts/eval_c3proxy_verifier.py`;
- `artifacts/panel_verifier_idfold/report.json`;
- `artifacts/panel_verifier_idfold/lightgbm_verifier.txt`;
- `artifacts/panel_verifier_idfold/feature_columns.json`;
- `artifacts/panel_verifier_idfold/candidate_rows.parquet`;
- `artifacts/panel_verifier_no_fpnet_model/lightgbm_verifier.txt`;
- `artifacts/panel_verifier_no_fpnet_model/feature_columns.json`;
- ablation: `artifacts/panel_verifier_no_fpnet/`,
  `artifacts/panel_verifier_no_priors/`,
  `artifacts/panel_verifier_ranker_meta/`,
  `artifacts/panel_verifier_no_formula/`.

Lệnh:

```bash
.venv/bin/python scripts/eval_panel_verifier.py \
    --out artifacts/panel_verifier_idfold

.venv/bin/python scripts/eval_panel_verifier.py \
    --drop-features fold0_full,fold0_partial,fpnet_ab \
    --out artifacts/panel_verifier_no_fpnet

.venv/bin/python scripts/eval_c3proxy_verifier.py \
    --evidence artifacts/c3export_out/frozen_candidate_evidence.parquet \
    --truth artifacts/c3export_out/c3export_truth.json \
    --model artifacts/panel_verifier_no_fpnet_model/lightgbm_verifier.txt \
    --feature-columns artifacts/panel_verifier_no_fpnet_model/feature_columns.json \
    --out artifacts/c3proxy_verifier_prefusion_eval \
    --rank-mode prefusion --slots 2
```

Artifact proxy:

- `artifacts/c3export_out/submission.csv`
- `artifacts/c3export_out/frozen_candidate_evidence.parquet`
- `artifacts/c3export_out/e004_candidate_inputs.json`
- `artifacts/c3export_out/c3export_result_corrected.json`
- `artifacts/c3proxy_verifier_eval/report.json` (final-order diagnostic)
- `artifacts/c3proxy_verifier_prefusion_eval/report.json`
