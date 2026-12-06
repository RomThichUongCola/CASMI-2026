---
title: "Arm B-Pos: FIORA-pos rank-1 swap khi leader FIORA<0.30 mở được 14 ca pos; FIORA-pos zero-shot dùng được cho pure_pos nhờ ngd-EMPTY gate"
author: Nguyenhuucong
date: 2026-12-06
branch: main
id: l-arm-b-pos
scope: repo
status: active
src: agent
---

## Decided
Arm B-Pos rank-1 swap: leader_FIORA-pos < 0.30 AND ΔFIORA >= 0.10 AND cand_GL >= leader_GL AND cand_rank<=15 → 14 pos swaps, reweighted +0.00771, CI[+0.00125,+0.01458], bad=[], C1=+0.0025 trên 400 clean-val. Kết hợp F3 pure_neg (5 swaps) = H19-PLUS-POS: 19 swaps, rw +0.01290, CI[+0.00519,+0.02323], bad=[].
Trong cell, gate `ngd` (NegGL nonempty) phải CHỈ áp cho Arm B/F3 (zn_ok), còn pos branch chỉ cần FIORA — vì 14/14 pos swaps có ngd EMPTY (pure_pos không có NegGL scores) và `and ngd` ở vòng ngoài chặn toàn bộ pos branch.
Threshold FI_leader=0.30 là chốt an toàn: 0.70 cho 1 ca C1 bad -1.0 (truth rank 1 bị đẩy), 0.30 chặn hết bad.

## Tried and ruled out
- ICE-consensus gate (cand_ICE >= leader_ICE thêm vào): chỉ còn 5 swaps cùng rw — quá chặt, reject.
- Gộp gate pos/neg thành 1 cấu trúc chung (FI_leader<0.30 cho pure_neg thay F3 NG-delta): mất neo timsTOF Neg-GLACIER — reject, giữ 2 gate riêng.
- Tail-reorder kèm FIORA (reorder 2-25): nguyên nhân mọi bad ca (learning khác); H19 chỉ swap + tail-reorder có guards.

## Watch out
- FIORA-pos zero-shot trên HCD-domain median rank 6 cho C1-pos (weak) nhưng là NEURAL THỨ 3 cho dual-neg; dùng chỉ khi GL leader cũng thấp (<0.70) — leader FIORA cao là dấu hiệu leader có bằng chứng pos mạnh, không đụng.
- match_fragments_to_peaks của FIORA native KHÔNG return (self-mutate trên self.match_stats/compiled_probsALL) — điều kiện `if matches is not None` luôn False; dùng `m.match_stats['num_peak_matches'] >= 2` thay thế.
- SpectralTrainer của FIORA: loss GraphwiseKLLoss, y_tag='compiled_probsALL', Adam lr 2e-4 wd 1e-5 batch 32 (recipe gốc); fine-tune LR 1e-5.
- Compliance: 4 datasets widely-used bị flag not-reproducible trong discussion 764288 (ahmedberatozer/casmi26-pubchem-tier, dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets, prvsiyan fp-models-v2, megayak sim-ranker-rows) — host chưa trả lời; chuẩn bị Slot 2 clean-room + rebuild PubChem chính chủ.

In the code:
- Offline harness: /tmp/k522/h19_plus_pos.py (19-swap combined), /tmp/k522/arm_b_pos_g.py (gate sweep)
- Cell H19: /tmp/k522/cell_h19_final.py — Arm B-Pos section sau arm_b_ok/f3_ok, gate `if 0.0 < ll < 0.80:` (không có `and ngd`)
- H20 fine-tune script: vast `/workspace/fiora_train/finetune_h20.py`

**Bổ sung tick 08:45 UTC (probe xanh + FI plateau):**
- H20 PROBE XANH trên vast: 16 steps (500 rows / batch 32), 0.23 s/step, max|dW|=1.66e-04 tại precursor_module.dense_layers.1.weight, RMSE 1.73 — weights MOVE đúng nguyên tắc.
- FI_leader sweep mở rộng: 0.25 = 12 swaps rw +0.00441; 0.30-0.35 plateau = 14-15 swaps rw +0.00771; 0.45 = 18 swaps cùng rw. Chốt 0.30-0.35.
- "sub_head" là tên Neg-GLACIER; FIORA dùng "precursor_module"/"graph"/"edge" modules — dmax check phải dùng tên đúng model.
- 5k rows chạy trên vast (build ~35 phút, 0.4s/row đơn lõi); full 100k cần dedup canonical SMILES + ProcessPool.

**Bổ sung tick 08:55 (F3 chi tiết + eval script):**
- 5 ca F3: 4 [M-H]- + 1 dual c3_0377; dNG 0.10-0.35, dFI 0.06-0.20; 2 ca truth ranked (c2_0276 rank 14→1 +0.933, c3_0377 rank 2→1 +0.667); 3 ca truth không ranked (an toàn).
- eval_h20_ft.py trên vast sẵn sàng: zero-shot baseline bằng fs.score_candidates + cands_h17.json + truth_h17.json (400 mols đã upload); sau 5k epoch 1 đo RMSE + Enveda timsTOF standalone top-1 (nền 14%) để gate mở 100k.
- Gate đề xuất: RMSE giảm + top-1 tăng → 100k; chỉ RMSE giảm không đủ.

**Bổ sung tick 09:30 (FI>0 gate):**
- FI_leader > 0 gate thêm vào pos_ok: chặn 1 ca FI=0 (c2_0275, truth None — neutral); cùng 13 swaps cùng rw +0.00771 bad=[] — an toàn hơn trên hidden test (FI=0 = FIORA không score; thêm "0.0 < _fi0v < 0.30").
- Cell H19 đã patch FI>0 + not is_pn, notebook synced; push v3 bị block 2-slot — push khi slot trống.
- H19 v2 hiện trên Kaggle (pushed 07:45) không có 2 guards này — offline chênh 1 ca neutral, rủi ro thấp.

**Bổ sung tick 10:05 (bp sweep + eval chạy):**
- bp<=10 variant: 12 swaps cùng rw +0.00771 — 2 ca bp 11-15 đều neutral (c2_0275 FI=0, c2_0264). bp<=15 giữ nguyên.
- eval_ft_top1 restarted trên vast sau fix params file copy (FioraModel.load_from_state_dict cần params JSON cạnh checkpoint) — ft model loaded vào fs._S["model"], đo 300 mids C1+C3.
