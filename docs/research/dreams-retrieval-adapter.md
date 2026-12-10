# DreaMS retrieval adapter cho Class-3

Ngày chạy: 2026-11-11.

## Mục tiêu

Thay việc dự đoán Morgan fingerprint bằng một adapter học trực tiếp hình học
retrieval:

- input là DreaMS embedding 1024 chiều;
- output giữ 1024 chiều và được chuẩn hoá L2;
- cosine giữa hai output được kéo về Morgan radius-2 Tanimoto của hai cấu
  trúc;
- checkpoint được chọn bằng retrieval trên key-disjoint validation, không
  bằng validation loss.

Đây là thí nghiệm neural trên RTX 3060, không phải một submission channel.

## Dữ liệu và chống rò rỉ

- Nguồn: `/workspace/gen_train_combined_50k_v5.parquet` và embedding DreaMS
  tương ứng, 498.562 phổ / 270.028 key.
- Loại 508 query key trước khi chia train/validation, gồm:
  - 192 query timsTOF seed 0;
  - 192 query timsTOF seed 1;
  - 31 Class-3 proxy;
  - các query MassBank holdout đã dùng trước đó.
- Mỗi key chỉ lấy một phổ để batch không bị chi phối bởi phân tử có nhiều
  collision energy/adduct.
- Train: 120.000 key; validation: 2.000 key; retrieval gallery: 30.000 key.
- Train, validation và gallery không trùng key; `class3_proxy.parquet` chỉ
  được dùng để đánh giá.

## Kiến trúc và train

- Residual adapter `LayerNorm -> 1024x256 -> GELU -> 256x1024`.
- Khởi tạo bằng normalized identity: nếu không epoch nào thắng baseline,
  checkpoint `best.pt` giữ đúng identity ban đầu.
- Loss: weighted Smooth-L1 giữa cosine dự đoán và pairwise Morgan Tanimoto;
  cặp giống cấu trúc có trọng số cao hơn.
- BF16 trên RTX 3060, process cap `7 GiB`.
- 12 epoch, batch 512, AdamW, learning rate `3e-4`.
- VRAM đỉnh: `0.048 GiB`.
- Thời gian train: khoảng 147 giây, chưa tính fingerprint và export
  embedding.

## Kết quả retrieval

Validation key-disjoint, 2.000 query và 30.000 gallery:

| Metric | DreaMS gốc | Adapter | Delta |
|---|---:|---:|---:|
| Top-1 Morgan Tanimoto trung bình | `0.27805` | `0.28748` | `+0.00943` |
| Top-20 Morgan Tanimoto trung bình | `0.22740` | `0.23746` | `+0.01006` |
| Tỷ lệ query có Top-20 hit `>= 0.5` | `0.0930` | `0.0980` | `+0.0050` |

Checkpoint tốt nhất là epoch 12 theo tiêu chí Top-20 structural Tanimoto.

## Kết quả fragment editing

Cấu hình giữ nguyên Phase 5: 8 parent, fragment vocabulary timsTOF, spectral
parent rerank pool 256 và trọng số peak cosine `0.25`.

| Split | Recall@25 trước | Recall@25 sau | MRR@25 trước | MRR@25 sau | Exact generated |
|---|---:|---:|---:|---:|---:|
| timsTOF seed 0 | `26/192` (`0.13542`) | **`31/192` (`0.16146`)** | `0.07737` | `0.08067` | `27 -> 31` |
| timsTOF seed 1 | `12/192` (`0.06250`) | **`13/192` (`0.06771`)** | `0.04059` | `0.03929` | `12 -> 13` |

Hai split có 13 query key trùng nhau. Trên 371 query key duy nhất, lấy trung
bình Recall@25 của mỗi key qua các split mà nó xuất hiện:

- trước `0.10108`;
- sau `0.11456`;
- delta `+0.01348`;
- bootstrap bắt cặp 50.000 lần: 95% CI `[0.00000, +0.02695]`,
  `P(better) = 0.96602`.

Mức tăng là directional positive nhưng chưa vượt ngưỡng CI-above-zero. Chỉ có
7 key đổi trạng thái: 6 key vào Top-25 và 1 key rời Top-25.

Seed 0 có 6 query vào Top-25 và 1 query rời Top-25 so với baseline. Seed 1 có
1 query vào và không mất query nào.

MRR không tăng rõ:

- seed 0 delta `+0.00330`, 95% CI `[-0.01217, +0.01874]`;
- seed 1 delta `-0.00130`, 95% CI `[-0.00790, +0.00391]`;
- gộp hai split delta `+0.00100`, 95% CI `[-0.00719, +0.00919]`.

Median `max_parent_tanimoto` tăng:

- seed 0: `0.46609 -> 0.50000`;
- seed 1: `0.40944 -> 0.44365`.

## Class-3 proxy

Trên 31 query MassBank:

- Recall@25 vẫn `0/31`;
- MRR@25 vẫn `0`;
- median generated candidate vẫn `0`;
- median `max_parent_tanimoto` chỉ `0.17526 -> 0.17647`.

Adapter học được cấu trúc gần hơn trong domain timsTOF nhưng không tạo được
parent đủ tốt cho proxy MassBank. Kết quả này không chứng minh tổng quát hoá
sang hidden Class-3.

## Kiểm tra seed 2 độc lập

Để tránh dùng lại split đã thấy, ngày 2026-11-12 đã dựng split timsTOF seed 2
bằng `scripts/build_timstof_holdout_keys.py`. Đúng 192 query của split này
được loại khỏi train adapter; audit so sánh report và exclusion JSON cho kết
quả `missing_from_exclusion=0`.

Adapter được train lại từ đầu với 12 epoch, vẫn dùng validation key-disjoint.
Trên seed 2, gallery all-instrument, parent 8, fragment vocabulary và spectral
parent rerank:

| Rule | Coverage@25 | MRR@25 |
|---|---:|---:|
| DreaMS gốc | 18/192 | 0.05378 |
| Adapted DreaMS | 21/192 | **0.06557** |

Paired MRR delta `+0.01179`, bootstrap 95% CI `[+0.00214, +0.02568]`,
`P(better)=0.99896`. Đây là split mới và không nằm trong train adapter.

## Ensemble base + adapted

Không thay thế hoàn toàn DreaMS gốc bằng adapter. Hai danh sách candidate top-25
được hợp nhất bằng RRF đối xứng:

- base weight `0.5`;
- rank constant `2`;
- cùng candidate rules và chỉ dùng `generated_top25`;
- không đổi mass window hay leakage checks.

| Split | Base MRR | RRF base + adapter MRR | Coverage base | Coverage RRF |
|---|---:|---:|---:|---:|
| seed 0 | 0.07737 | **0.08950** | 26/192 | **31/192** |
| seed 1 | 0.04059 | **0.04151** | 12/192 | **13/192** |
| seed 2 | 0.05378 | **0.06129** | 18/192 | **21/192** |

Gộp 543 query key duy nhất (576 lượt xuất hiện qua ba split):

- MRR `0.05914 -> 0.06608`;
- paired delta `+0.00694`, 95% CI `[+0.00326, +0.01137]`,
  `P(better)=1.0`;
- 18 key tốt hơn, 1 key xấu hơn;
- coverage tăng 9 query qua ba split.

Đây vẫn là kết quả candidate-channel timsTOF, không phải hidden-test Class-3.
Support bonus theo fragment support đã được thử riêng; nó dương trên seed
0/1 nhưng không giúp seed 2 (`delta=-0.00087`), nên bị loại.

## Quyết định

1. Giữ adapter như một candidate cải thiện retrieval timsTOF; recall tăng có
   hướng tích cực trên seed 0/1 và đạt CI-above-zero trên split mới seed 2.
2. Chưa nối checkpoint vào submission hoặc notebook chấm điểm.
3. Chỉ tích hợp nếu một channel Class-3 thực sự dùng adapted embedding và
   vượt baseline trên cùng 25 slot, đồng thời giữ mass/leakage constraints.
4. Không dùng kết quả proxy để tinh chỉnh tiếp; proxy vẫn là external stress
   test.
5. Dùng RRF base + adapter như channel candidate mặc định cho timsTOF; không
   thay toàn bộ base bằng adapter.

## Tái lập

Train trên Vast RTX 3060:

```bash
PYTHONPATH=/workspace:/workspace/src \
  /root/ntl/repo/finetune/.pixi/envs/default/bin/python3.11 \
    train_dreams_adapter.py \
    --train /workspace/gen_train_combined_50k_v5.parquet \
    --embeddings /workspace/gen_train_combined_50k_v5_dreams.npy \
    --out /workspace/dreams_adapter_120k_v1 \
    --exclude-query-json /workspace/timstof_fragment_editing_spectral025_pool256.json \
    --exclude-query-json /workspace/timstof_fragment_editing_seed1_spectral025_pool256.json \
    --exclude-query-json /workspace/class3_proxy.parquet \
    --exclude-query-json /workspace/massbank_class3_holdout_exclusion.json \
    --exclude-query-json /workspace/massbank_class3_holdout2_exclusion.json \
    --exclude-query-json /workspace/timstof_holdout_seed2_keys.json \
    --epochs 12 --batch-size 512 --hidden-dim 256 \
    --max-train-keys 120000 --max-val-keys 2000 --max-gallery-keys 30000 \
    --vram-limit-gib 7 --device cuda \
    --export-source /workspace/gen_train_combined_50k_v5_dreams_adapter.npy \
    --apply /workspace/class3_proxy_dreams.npy \
            /workspace/class3_proxy_dreams_adapter.npy
```

Downstream evaluator dùng cùng command Phase 5 nhưng thay `--embeddings` bằng
`gen_train_combined_50k_v5_dreams_adapter.npy`. Với proxy, thay
`--query-embeddings` bằng `class3_proxy_dreams_adapter.npy`.

## Artifact

- `scripts/train_dreams_adapter.py`
- `scripts/build_timstof_holdout_keys.py`
- `scripts/eval_c3_dreams_ensemble.py`
- `tests/test_train_dreams_adapter.py`
- `artifacts/dreams_adapter_120k_v1/best.pt`
- `artifacts/dreams_adapter_120k_v1/report.json`
- `artifacts/dreams_adapter_120k_v1/downstream_comparison.json`
- `artifacts/timstof_fragment_editing_adapter_seed0.json`
- `artifacts/timstof_fragment_editing_adapter_seed1.json`
- `artifacts/dreams_adapter_seed2_excl_v1/{best.pt,report.json,metrics.json}`
- `artifacts/timstof_fragment_editing_allgallery_adapter_seed2.json`
- `artifacts/c3_dreams_ensemble_rrf_w05k2/report.json`
- `artifacts/class3_proxy_fragment_editing_adapter.json`
