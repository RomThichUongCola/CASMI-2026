---
title: "CASMI 2026: hình học LB 25/10 và Class 3 là đòn bẩy duy nhất"
author: Nguyenhuucong
date: 2026-10-25
branch: main
cost: { minutes: 22, tokens: 237204 }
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
- Tập test 400 phân tử, ban tổ chức chia public/private = 31/69 (thảo luận 748882) ⇒ public ~124 phân tử, **1 phân tử lên hạng 1 = +0,008**. Mọi chênh lệch ≤0,008 trên public là không phân giải được; đừng tiêu lượt nộp cho nó.
- Từ nay phát triển trên nền `dmitriigluzdov/casmi-26-the-data-behind-spectra-to-structures` v20 = 0,464, không phải nhánh v465 của ta (0,460). Ba notebook công khai mới nhất 25/10 đều là bản sao/vỏ của v20; biên giới công khai đã bão hoà.
- Hướng chính: **Class 3**. Ước lượng cộng đồng ~130/400 phân tử vắng mọi CSDL; pipeline đúng hạng 1 chỉ 7/130; generator chạm được 100/130 nếu có analog phù hợp. Thiết kế phải là *cổng theo độ mạnh bằng chứng retrieval* + chấm candidate sinh bằng ICEBERG/GLACIER + chèn features-frozen, không bật generation toàn cục.
- Đã ghi 2 memory dài hạn: `casmi-lb-geometry-and-frontier`, `casmi-class3-is-the-only-lever`.

## Tried and ruled out
- Chạy theo các bước +0,002…+0,004 của thang công khai: trên public 124 phân tử chúng là 0–1 phân tử.
- Mở rộng generation ngây thơ 6→20 analog: v20 0,464 → 0,456. Cơ chế: ranker engine-1 dùng đặc trưng tương đối theo danh sách nên chấm lại ứng viên gốc, xáo top-5 ở ~50% phân tử.
- Tinh chỉnh depth 7 / ngưỡng cổng / slot / LOTUS / popularity trên nền v20: phẳng hoặc âm (cộng đồng + đo của ta khớp nhau).
- "Mở rộng bể ứng viên theo cửa sổ khối lượng": đã no — kênh PubChem chấm **toàn bộ** cửa sổ ±10 ppm (pass1 top 5000, pass2 full fingerprint, ensemble 7 model FPNet), không phải shortlist 200 như tên biến gợi ý.

## Watch out
- `kaggle kernels output` của `pubv28` bị cắt vì output chứa mảng external-reference lớn; **phải kiểm `submission.csv` tồn tại trong output kernel trước khi nộp**, đừng tin thư mục tải về.
- Ghim `docker_image`: bản copy lệch môi trường từng mất >0,01 (0,427 vs 0,441).
- Private = 276 phân tử (69%) sẽ xáo mạnh; chọn 2 bài cuối theo cơ chế + rig, không theo max public.
- Tỷ lệ Class 3 (130/400) là ước lượng cộng đồng, ban tổ chức không công bố.
