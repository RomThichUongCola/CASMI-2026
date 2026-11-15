---
title: Hai don bay bi LB bac 26/10 va cai bay patch qua ranh gioi tien trinh
author: Nguyenhuucong
date: 2026-10-26
branch: main
cost: { minutes: 140, tokens: 1053766 }
touches:
  - ".python-version"
  - artifacts/adversarial_importance.csv
  - artifacts/adversarial_query_profile.csv
  - artifacts/adversarial_run.log
  - artifacts/adversarial_summary.csv
  - artifacts/aggregation_seed0.csv
  - artifacts/analog_bins.npz
  - artifacts/channel_scores_decoy0.pkl
  - artifacts/channel_scores_molf30.pkl
  - artifacts/channel_scores_real0.pkl
---

## Decided
- Kênh thư viện ngoài (Enveda-180) và cổng mở rộng parent đều bị LB bác ngày 26/10: Enveda ở ngưỡng 0,99 và 0,90 đều 0,464; gk20 0,457; gk40+Enveda 0,461. Không dựng lại hai hướng này.
- Muốn dùng generation cho Class-3 thì phải tự dựng Engine riêng trong ô cuối của notebook (Engine(L, P, tfp, EngineCfg(generate=True), bank)) rồi gọi thẳng analogs()/generate() — không phụ thuộc việc pipeline nền có gọi hay không.

## Tried and ruled out
- Patch `Engine.generate` từ tiến trình chính: KHÔNG có tác dụng. Bằng chứng: bộ ghi _GEN_STORE rỗng trong biến thể genfix ("khong thu duoc cau truc sinh nao").
- Vá vào TỆP mô-đun sau khi nó đã được import (append wrapper + atexit GATE_STATS): cũng không có tác dụng — không dòng GATE_STATS nào xuất hiện. Đường dẫn đúng là /kaggle/working/v43_v4code/casmi/engine.py (in ra từ casmi.engine.__file__), nhưng mô-đun đã import trước đó nên bản vá vào quá muộn.
- Vì thế gk20 KHÔNG kiểm cổng: chỉ E.cfg.gen_n_analog = 20 đi theo cfg, nên nó là K=20 không cổng (0,457 ≈ v17 0,456). Chiều liều khớp rig: K=20 → 0,457, K=40 → 0,461, nền K=6 → 0,464.

## Watch out
- Public LB chỉ chấm ~124 phân tử, bước nhỏ nhất 1/124 ≈ 0,008. Một kết quả "không đổi" KHÔNG loại trừ thay đổi trên 276 phân tử riêng tư, và ngược lại đừng coi null công khai là null toàn cục.
- Ghi nhãn biến thể phải theo CƠ CHẾ THẬT SỰ CHẠY, không theo tên: một biến thể tên "gk20 có cổng" thực chất là "K=20 toàn cục" sẽ làm sai toàn bộ chuỗi suy luận sau đó.
