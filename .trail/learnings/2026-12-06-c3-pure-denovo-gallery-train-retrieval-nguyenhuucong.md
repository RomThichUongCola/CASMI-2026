---
title: "C3 pure-denovo gallery-train retrieval FAIL: DreaMS non-oracle 1/62 Tan>=0.60"
author: Nguyenhuucong
date: 2026-12-06
branch: main
cost: { minutes: 76, tokens: 367519 }
id: l-11431dae
scope: repo
status: active
src: agent
---

Đo 2026-12-06 trên 62 ca C3 pure-denovo (clean-val), gallery = train timsTOF 1-spectrum-per-key (183,191 keys, loại 62 truth keys), DreaMS embedding non-oracle (không dùng truth khi chọn parent):
- top-10 parent Tanimoto: mean 0.165, median 0.091; >=0.60: 1/62; >=0.55: 4/62; >=0.50: 5/62.
- Cổng brain-c2 >=12/62 FAIL; cộng với VT-lite oracle-parent 0/62 (pool18m + train 275k) → gallery timsTOF KHÔNG chứa parent đủ gần cho lớp cấu trúc này.
- Kết hợp Spec2MolGen-v2/v3 đã forensic-audit encoder leakage (11.5-15.6% Recall@25 là leak, zero-leak chỉ 6/91) và Phase G2 chen ranks 4-7 đã tụt LB -0.002 → cả 3 tuyến C3-de-novo (retrieval+edit, VT-lite, Spec2MolGen) ĐÓNG.

Watch out: 1-spec-per-key bỏ RRF multi-spectrum; có thể thêm vài ca ở mép nhưng không cứu 12/62. Script: /workspace/c3vt/stepA_v2.py trên Vast (nguồn: /tmp/k522/stepA_v2.py), report: /workspace/c3vt/stepA_report.json. DreaMS assets mount sẵn /kaggle/input/casmi26-attributed-v4g-reproduction-assets/... trên Vast; embed batch phải stack (B,101,2), B<=64 trên RTX 3060 (B=1024/256 OOM).
Đo 2026-12-06 trên 400 clean-val, nền h17v2 (MRR 0.64271), Neg-GLACIER 4-model ensemble scores theo logic phase_h11 (spectral_entropy_sim 0.01 Da / 20 ppm):

## Decided
Cross-Polarity Consensus trên 139 neg-capable mids (test thật có ~31% neg-capable: dual 24.25% + neg 6.75%):
- **Arm A (FUSE_KEEP1 ranks 2-25)**: z_ice/8 + z_gl/8 + z_neggl/2, lib in (0, 0.85), std floor 0.05 → +0.00355, CI [+0.00042,+0.00758], P>0=0.981, C1=0. Reweighted (69/24.25/6.75) +0.00289.
- **Arm B (AND-gated rank1 swap: lib<0.80 & leader_GL<0.70 & ΔNegGL>=0.10 & cand_GL>=leader_GL) + Arm A ranks 2-25** → +0.00480, CI [+0.00102,+0.01018], C1=0. Reweighted **+0.00473**.
- Weights 15/70 → 40/20 giữ cùng 4 ca (không ăn may trọng số). 3 ca C2 rank1 flip đúng (0.067-0.091 → 0.5) + 1 C3 0.333 → 1.0.
Cross-polarity rank-1 swap dùng Neg_ens = 0.5·NegGLACIER + 0.5·FIORA trong cả gate (Δ>=0.10) lẫn z-score reorder: offline +0.00771 CI[+0.00167,+0.01542], C1=0, bad=[] trên 400 clean-val.

## Tried and ruled out
- Pure-neg rank1 swap theo neggl ALONE với margin z>=0.10: **-0.07427, P=0.11** — 76% pure-neg đã hit (103/136), swap phá chung. AND-consensus (GL/ICE đồng thuận) là điều kiện bắt buộc khi chạm rank 1.
Tail-reorder (reorder ranks 2-25 theo z-score 4-way) tại cùng thời điểm là nguyên nhân của MỌI bad ca (9/400, gồm 3 ca C1 −0.167..−0.447); swap-only không có bad. Mọi tail reorder có FIORA được reject; chỉ rank-1 swap khi gate AND được giữ.

## Watch out
- test.parquet thật có polarity 69% pos / 24.25% dual / 6.75% neg; clean-val lệch (261 pos / 66 dual / 73 neg) — mọi delta phải reweight trước khi so với LB.
- NEG ckpt shapes khác nhau (d_model 256/320/384, layers 4/5): đọc d_model từ sub_head.weight.shape[1], d_cond từ nl_head.weight.shape[1] - d_model, n_layers đếm từ key pattern.
- RTX 3060: DreaMS embed batch phải B<=64 + PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; preprocess_spectrum trả (101,2) numpy, embed_preprocessed cần (B,101,2) tensor.
Trong notebook cell, hàm z() khai báo biến cục bộ `out = np.zeros(...)` che khuất biến DataFrame `out` dùng ở assert cuối cell → TypeError "list indices must be integers" → kernel ERROR sau khi đã score xong. Trên H18 v3, kernel died ở assert nhưng đã chạy xong score (giờ mất GPU slot). Fix: gán `out = sub.copy()` TRƯỚC assert.
