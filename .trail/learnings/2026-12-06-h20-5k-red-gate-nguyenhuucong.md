---
title: "H20 5k ft L2 RED: RMSE giảm nhưng C1/C3 top-1 tụt (−0.021/−0.070) và corr(ft,zs)=0.909 > 0.75"
author: Nguyenhuucong
date: 2026-12-06
branch: main
id: l-h20-5k-red
scope: repo
status: active
src: agent
---

## Tried and ruled out
H20 5k fine-tune (LR 1e-5, 1 epoch, 5k rows L2): RMSE 1.73→1.01 (loss học tốt hơn) NHƯNG C1 top-1 13.5%→11.4% (−0.021) và C3 top-1 41.9%→34.9% (−0.070) trên cùng 300 mids fair comparison — catastrophic forgetting. corr(ft, zero-shot) = 0.909 trên 6209 (mid,smiles) pairs — ft học cùng hướng zs, không orthogonal (< 0.75 gate FAIL).
100k bị DỪNG theo RED-GATE. Checkpoint vast /workspace/fiora_train/out/fiora_h20_state.pt (5k) KHÔNG dùng cho submission.

## Watch out
- RMSE giảm không phải chỉ dấu chất lượng — phải đo Enveda timsTOF standalone top-1 trên cùng subset với zero-shot baseline để thấy forgetting (bài học brain-c3).
- Fair comparison: dùng cùng 300 mids (C1 185 + C3 86 + các empty), same subset cho cả ft và zero-shot — trước đó tôi so 78% (46 mols) vs 35% (86 mols) là sai subset.
- 5k chỉ 156 steps — có thể quá ít để ft học tốt, nhưng đà tụt C3 −0.07 là đủ signal để không nhân lên.

In the code:
- Eval: vast /workspace/fiora_train/eval_ft_top1.py → eval_ft_scores.json (300 mids)
- Fair comparison: ft vs zs trên cùng 300 mids — C1 ft 21/185 vs zs 25/185; C3 ft 30/86 vs zs 36/86
- corr: np.corrcoef trên 6209 (mid,smiles) pairs = 0.909

**Bổ sung tick 10:10 (freeze-bb + corr):**
- Freeze-Backbone 5k test đã chạy vast (H20_FREEZE_BB=1, LR 1e-4): freeze graph_module + subgraph, train precursor/edge/dense heads — brain-c2 test 2 phút an toàn nhất trước khi 100k.
- corr(FIORA-pos, GL) trên pos swaps: mean 0.65, min 0.319, max 0.944 — đa số < 0.80; AND-gate (GL+FI) giữ nguyên.
- Slot 17h ĐÃ NỘP: submission 59435243 (h18crosspol) lúc 10:00 UTC; 3 pending chấm (59435243 h18, f523, f524); 1 lượt còn lại hôm nay, reset 17:00 UTC.
