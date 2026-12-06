---
title: "FIORA native dùng L2 norm; train.parquet dùng max=1.0 — chuẩn hóa intensities phải chuyển sang L2 trước khi fine-tune"
author: Nguyenhuucong
date: 2026-12-06
branch: main
id: l-fiora-l2-norm
scope: repo
status: active
src: agent
---

## Decided
FIORA ms_utility.normalize_spectrum default type="norm" (L2: it/||it||₂). train.parquet ms2_normalized_intensities dùng max=1.0. Khác chuẩn này làm RMSE đầu tiên 1.73 (cao) — fine-tune cần chuẩn hóa peaks dict sang L2 trước khi match_fragments_to_peaks + train.
Ghi nhớ cho H20: peaks_dict build lại với n2=np.linalg.norm(it); it=it/n2.

## Tried and ruled out
Không đổi gì ngoài chuẩn hóa — probe 500 rows với max=1.0 cho RMSE 1.73; L2 version đang chạy 5k rows trên vast để so sánh RMSE (kỳ vọng < 1.0 nếu chuẩn đúng).

## Watch out
- Với dedup SMILES + ProcessPool (brain-c3 đề xuất): mỗi phổ cần L2 riêng theo peaks của nó, không dùng chung graph normalization.
- Enveda timsTOF standalone top-1 nền 14% (zero-shot): sau epoch 1 của 5k phải đo lại — nếu < 14% là catastrophic forgetting; nếu 22-35%+ là scale đúng.
- Kế hoạch sampling 100k+: ưu tiên timsTOF, giữ Neg ≥ 35-40% (brain-c3).

In the code:
- Vast script: /workspace/fiora_train/finetune_h20.py (peaks_dict L2 fix ở khối "FIORA native dùng L2 norm")
- FIORA source: /workspace/fiora/source/fiora/MS/ms_utility.py:39 (normalize_spectrum type="norm")

**Bổ sung tick 09:55 (5k L2 GREEN):**
- 5k rows với L2 norm: PROBE 50 steps, max|dW|=5.98e-04 (3.6× so 500 rows), RMSE **1.0147** (giảm từ 1.73 → 1.01). L2 fix hiệu quả, weights MOVE mạnh hơn.
- eval_ft_top1.py trên vast: load ft checkpoint vào fs._S["model"], đo C1+C3 top-1 (228 mols) — đang chạy.
- Checkpoint: vast /workspace/fiora_train/out/fiora_h20_state.pt + report.json.
