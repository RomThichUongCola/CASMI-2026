---
title: "C3 pure-denovo gallery-train retrieval FAIL: DreaMS non-oracle 1/62 Tan>=0.60"
author: Nguyenhuucong
date: 2026-12-06
branch: main
cost: { minutes: 14, tokens: 42130 }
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
