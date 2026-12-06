---
title: "NH4→[M+H]+ FIORA proxy REJECT: C1 catastrophic (14/15 bad -0.4..-0.96), chỉ 2 wins nhỏ"
author: Nguyenhuucong
date: 2026-12-06
branch: main
id: l-nh4-proxy-reject
scope: repo
status: active
src: agent
---

## Tried and ruled out
NH4→[M+H]+ proxy trong FIORA zero-shot: trên 55 mols val (NH4 23 + Na 10 + K 4 + formate 18), C1 15 ca hầu như toàn bad −0.4..−0.96 (truth rank 1-2 bị đẩy), chỉ c1_0176 +0.159 và c2_0299 +0.3. FIORA mô hình hoá NH4+ adduct KHÁC H+ về vật lý fragment hơn kỳ vọng — proxy sai vật lý, không thể dùng.

## Watch out
NH4 ≈ 21% LB công khai (~26 mols/124) — vùng này không thể cứu bằng proxy; đường còn lại là FIORA fine-tune với NH4+ thật (train.parquet có đủ NH4+ rows) hoặc chấp nhận no-evidence cho NH4.
Na+/K+ proxy cũng chạy cùng NH4 script — cần tách riêng nếu muốn đo lại, nhưng kỳ vọng tương tự sai vật lý.
Formate [M+CH2O2-H]-→[M-H]- proxy đã cho 2/18 valid trước đây — cũng không đáng.

In the code:
- Proxy scores: vast /workspace/fiora_train/fiora_nh4_proxy_scores.json (55 mols, 1375 valid scores, 148s)
- Offline eval: nh4 rerank per class C1 −0.722 / C2 −0.019 / C3 0.000
- Proxy script: vast /workspace/fiora_train/fiora_nh4_proxy.py (mode map NH4/Na/K→[M+H]+, formate→[M-H]-)
