---
title: "CASMI 2026: đọc nội dung phản hồi 403, và thang đo đã kiểm chứng bằng API"
author: Nguyenhuucong
date: 2026-10-20
branch: main
cost: { minutes: 95, tokens: 716410 }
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

- **403 Forbidden ở `CreateCodeSubmission` là HẠN MỨT, không phải lỗi kernel.** Đọc *nội dung
  phản hồi* (không chỉ mã HTTP) cho ra:
  `{"message": "Permission 'competitions.participate' was denied"}`. Phép thử quyết định:
  `stack53` v21 — **đã nộp thành công** — cũng trả 403 y hệt, nên đây là cổng toàn cục.
  API cuộc thi: **`maxDailySubmissions = 5`**, và **cửa sổ tính theo giờ ĐỊA PHƯƠNG (UTC+7),
  reset lúc 17:00 UTC**.
  → Hai chẩn đoán sai của tôi đã bị rút lại: "kernel chưa chạy xong" và "đổi dataset làm hỏng
  kernel". Cả hai chỉ là hạn mứt. **Chưa kết luận được gì về dataset cho tới khi lượt reset.**

- **Thang đo đã kiểm chứng bằng API Kaggle** (đọc điểm thật, không phải số trong tên):
  v7c (của ta) 0,441 → v11 (E2R2 + rel>150) 0,446 → v13 (+ dataset CC BY 98k) 0,451 →
  v14 (+ PubChemLite) 0,455 → v15 (+ N1A) 0,455 → v465 (POP_LAM 0,15) 0,456.
  **Kiểm chứng cộng dồn bằng hai phép đo độc lập của ta:** E2R2 đơn 0,443 + rel>150 đơn 0,444
  → 0,441+0,002+0,003 = **0,446**, đúng bằng v11 của họ.
  **Hai bước cuối là +0,000 và +0,001 — trong nhiễu 3 chữ số. Dòng fork của v465 đã cạn.**

- **Bảng xếp hạng thật đứng ở 0,495**, còn notebook công khai tốt nhất ở 0,456 → còn ~0,04 dư
  địa mà **không notebook công khai nào chạm tới**. Muốn đi xa hơn phải tìm ở kiến trúc KHÁC.

- **Ba cơ chế mới nằm ngoài dòng v465** (`lavinwins/enveda-casmi-gold-medal`,
  `ahmedberatozer/casmi26-v18-c3r3`): formula diversification (hạm 5 cấu trúc cùng công thức ở
  hạng 8–25 khi GLACIER z-gap < 0,5) · adaptive alpha (0,70 khi `lib_max < 0,70`) · consensus
  shield · kênh class-3 đặt ứng viên vào hạng 3.

## Tried and ruled out

- Chuỗi quét của `guhongbin` bị biên giới **loại**: `ICE_BUDGET` 9000, `GL_BUDGET` 8000,
  `REL_TH` 1200, `LIB_TAU` 1,05 — v465 giữ 5400/4000/600. Khớp phép đo của ta: `REL_TH` 150 và
  0 đều 0,442.

## Watch out

- **Đọc nội dung phản hồi, đừng chỉ nhìn mã HTTP.** Hai 403 khác nhau hoàn toàn:
  `Cannot access kernel '<ref>' ... wrong kernel slug` (sai slug) và
  `Permission 'competitions.participate' was denied` (hết lượt).
- **Overlay tự chứa (đọc `submission.csv` rồi ghi lại) là cách an toàn để thêm hậu xử lý** — vá
  `rerank_row` sẽ phá đường đối chứng E004 và giết kernel ở ô cuối.
- **Kiểm logic cục bộ bằng dữ liệu thật trước khi đẩy.** Lần đầu tôi viết SMILES đồng phân bằng
  tay và RDKit báo "unclosed ring" → phải sinh bằng `EnumerateStereoisomers`.
- **Cơ chế "đẩy ứng viên xuống cuối" chỉ nổ khi nhóm bị đông phải nằm ở GIỮA phần đuôi**, không
  phải ở cuối — nếu đã ở cuối thì đẩy xuống là no-op. Phải kiểm bằng cả hai tình huống.
