# Spectrum-to-Morgan fingerprint model

## Mục tiêu

Thử thay predictor DreaMS-only bằng một model dùng cả peak spectrum và DreaMS
embedding. Output là Morgan fingerprint radius 2, 2048 bit, dùng làm tín hiệu
xếp hạng candidate Class 3. Đây là model-level experiment; chưa phải một
submission channel.

## Cấu hình

- Input peak: tối đa 128 peak, gồm `mz/precursor`, intensity chuẩn hoá và
  `mz/1000`; padding có mask.
- Metadata: neutral mass, precursor, collision energy, adduct, instrument và
  số peak.
- Encoder: CNN 3 block trên peak; DreaMS 1024 chiều đi qua projection; head
  2048 logit.
- Loss: BCE có positive weight 5 cộng differentiable soft Tanimoto.
- Split: key-disjoint, loại union holdout của evaluator trước khi chia
  train/validation theo key.
- VRAM cap: 7 GiB; peak thực tế khoảng `0,085 GiB` trong run 250k.

## Kết quả

| Run | Rows | Validation soft Tanimoto | Proxy binary Tanimoto median |
|---|---:|---:|---:|
| DreaMS-only MLP cũ | 126.671 | 0,14902 | 0,176 |
| Peak CNN, BCE | 100.000 | 0,10666 | - |
| Peak CNN + DreaMS, BCE | 100.000 | 0,12827 | - |
| Peak CNN + DreaMS, BCE + Tanimoto | 100.000 | 0,21037 | 0,16304 |
| Peak CNN + DreaMS, BCE + Tanimoto | 250.000 | 0,21436 | 0,17969 |

Run 250k dùng 214.387 dòng train và 11.302 dòng validation sau khi loại
holdout. Checkpoint tốt nhất là epoch 6. Cải thiện validation Tanimoto so với
MLP cũ là tín hiệu dương, nhưng proxy chỉ tăng nhẹ và chưa có MRR/Recall@25
end-to-end. Vì vậy không nối checkpoint vào submission hoặc gọi đây là gain
Class 3.

## Rerank thử nghiệm

Checkpoint 250k được dùng để sweep fingerprint khi rerank parent trên đúng
192 query timsTOF seed 0. Weight `0,2` đạt parent Tanimoto median `0,4758`
(baseline `0,4635`) và 90 query có parent `>=0,5` (baseline 88), nhưng full
analog editing chỉ tăng Recall@25 từ `26/192` lên `27/192` và làm MRR@25 giảm
từ `0,07737` xuống `0,07426`. Paired delta MRR `-0,00311`, CI 95%
`[-0,01242, +0,00568]`.

Chấm trực tiếp generated candidate bằng fingerprint còn tệ hơn ở weight `0,2`:
Recall@25 `25/192`, MRR@25 `0,06970`, paired delta `-0,00767`
(95% CI `[-0,02057, +0,00308]`). Rule bị loại; không sửa pipeline.

## Lệnh

```bash
# Trên Vast RTX 3060, sau khi đặt data và embeddings trong /workspace.
PYTHONPATH=/workspace:/workspace/code \
  python train_spectrum_fp_predictor.py \
  --train /workspace/gen_train_combined_50k_v5.parquet \
  --embeddings /workspace/gen_train_combined_50k_v5_dreams.npy \
  --out /workspace/spectrum_fp_tanimoto250k_v1 \
  --max-rows 250000 --max-peaks 128 --epochs 8 \
  --batch-size 128 --hidden-dim 512 --vram-limit-gib 7.0 \
  --val-fraction 0.05
```

```bash
.venv/bin/python scripts/eval_spectrum_fp_predictor.py \
  --checkpoint artifacts/spectrum_fp_tanimoto250k_v1/best.pt \
  --query artifacts/class3_proxy.parquet \
  --embeddings artifacts/class3_proxy_dreams.npy \
  --out artifacts/spectrum_fp_tanimoto250k_v1/proxy_eval.json
```

## Artifact

- `artifacts/spectrum_fp_tanimoto100k_v1/config.json`
- `artifacts/spectrum_fp_tanimoto100k_v1/metrics.json`
- `artifacts/spectrum_fp_tanimoto100k_v1/best.pt`
- `artifacts/spectrum_fp_tanimoto100k_v1/proxy_eval.json`
- `artifacts/spectrum_fp_tanimoto250k_v1/config.json`
- `artifacts/spectrum_fp_tanimoto250k_v1/metrics.json`
- `artifacts/spectrum_fp_tanimoto250k_v1/best.pt`
- `artifacts/spectrum_fp_tanimoto250k_v1/proxy_eval.json`
- `artifacts/spectrum_fp_tanimoto250k_v1/summary.json`
- `artifacts/spectrum_fp_tanimoto250k_v1/parent_sweep.json`
- `artifacts/spectrum_fp_tanimoto250k_v1/parent_edit_w020.json`
- `artifacts/spectrum_fp_tanimoto250k_v1/candidate_edit_w020.json`

`artifacts/class3_proxy.parquet` chỉ được dùng để đánh giá; không dùng key
hoặc target của nó trong train.
