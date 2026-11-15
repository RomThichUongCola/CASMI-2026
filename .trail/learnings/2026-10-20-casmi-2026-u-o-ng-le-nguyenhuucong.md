---
title: "CASMI 2026: đường lên biên giới công khai là diff các notebook, không phải mô hình mới"
author: Nguyenhuucong
date: 2026-10-20
branch: main
cost: { minutes: 210, tokens: 2700 }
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

- Notebook của chúng ta **chính là `v7c`** trong dòng dõi notebook công khai của cuộc thi, và
  dòng dõi đó đã được đo từng bước với ghi công rõ ràng. Thang đo chính thức (từ ô 0 của
  `saddamaditya/forensics-lab-apex-synthesis`):

  | bước | điểm |
  |---|---|
  | E006 Window-40 ICE fallback (canqiang) | 0,440 |
  | MetFrag-lite FragGap — **bản của ta** | 0,441 |
  | Engine-2 Rank-2 Insert (antriksharya) | 0,443 |
  | Ngưỡng thăng hạng `rel>150` (seyitkaangunes) | 0,444 |
  | CC BY ChEBI/LMSD + Metric-Keyed E2R2 (omerfarukmerey) | 0,446 |
  | Dual-Gate (saddamaditya & seyitkaangunes) | 0,451 |
  | PubChemLite CC0 (franciscoangulo & guhongbin) | 0,451 |
  | N1A GLACIER NH4/water-loss proxies (seyitkaangunes) | 0,452 |
  | Unified forward-model (ahmedberatozer) | 0,455 |
  | `POP_LAM = 0.15` (guhongbin) | 0,456 |
  | Apex Synthesis (saddamaditya) | 0,456+ |

- `saddamaditya/forensics-lab-apex-synthesis` **chính là `v465` + cổng đôi**: ô 12, 21, 34 giống
  `v465` từng byte, hai ô thêm chỉ vẽ hình ảnh. Không có mã mới nào.

- Chiến lược: **5 lượt nộp/ngày là thước đo**, GPU không phải nút cổ chai. Mỗi lượt một biến
  để quy được công; khi biết các thành phần cộng dồn thì dựng stack. Đo cục bộ trước, và
  **đọc notebook công khai trước khi thiết kế thí nghiệm** — việc đọc tốn 0 giờ GPU, ba ngày tự
  quét nội bộ tốn hàng chục giờ.

- Ô của notebook công khai thường là **bản siêu tập** của ô ta (ô 21: 10527→82896 ký tự; ô 12:
  50770→52002). Vì vậy `scripts/build_submission_notebook.py` có `--replace-cell` để **thay cả ô**,
  không phải `--append-cell` (nối thêm sẽ trùng nội dung).

- Overlay của `mayankraaz` (ô 120) **đã chứa sẵn** rank-2 insert. Dùng nó thì **không** dùng
  thêm ô E2R2 của `v465`: cả hai cùng làm rank-2 insert nên overlay sẽ không bao giờ rơi vào
  nhánh "hai engine đồng ý ở hạng 1" và mất luôn runner-up hedge.

## Tried and ruled out

- `REL_TH` 600→150 và `REL_TH`=0: **cùng** 0,442 → `REL_TH` chỉ chọn cỡ slot, xáo phần đuôi.
- Cổng đôi (`rel>150` hoặc `rel>130 & pop>=2.5`) = 0,444, bằng `rel>150` đơn → nhánh thứ ba
  không thêm gì.
- `max_depth` 6→7 ở cả hai ranker engine 2: 0,444 (+0,003). Công khai ghi +0,004 nhưng trên
  nền khác, và `seyitkaangunes` lại ghi −0,001 → mâu thuẫn, phải tự đo.
- `alpha0` (bỏ hẳn engine 2 khỏi danh sách cuối) = **0,379** → LB **nhạy**, nên mọi kết quả
  null trước đó là null thật chứ không phải thước đo mù.
- Vặn `LIB_TAU`, `P_SIM`, λ MetFrag trên holdout: null (đúng phạm vi, nhưng không suy rộng được).

## Watch out

- **Công cụ Kaggle không đáng tin:** `kaggle kernels output` trả về **cùng nội dung** cho hai
  ref khác nhau (md5 giống hệt ở cả bốn tệp, kể cả tệp mà notebook kia không thể sinh ra).
  `kaggle kernels status` trả 404 với kernel đã nộp. Chỉ tin **submit nhận/403** và **điểm trên
  bảng**. Trước khi dùng một công cụ làm thước đo, kiểm nó trên một trường hợp đã biết đáp án.

- **Kaggle KHÔNG chặn nộp trùng version.** Hai tiến trình độc lập nộp cùng version 21 cách nhau
  7 giây và **cả hai đều được chấp nhận** → mất một lượt nộp. Mọi tiến trình nộp phải đọc/ghi
  chung `artifacts/submitted.txt` trước khi nộp.

- **Vá theo ĐỊNH NGHĨA, không theo tên.** `rel > 150` trong notebook công khai là **luật thăng
  hạng** ở ô 23, KHÔNG phải hằng `REL_TH` (hằng này chỉ chọn cỡ slot). Tôi vá nhầm `REL_TH`,
  nhận 0,442 và suýt kết luận "bằng chứng công khai không tái lập được" — trong khi phép thử
  chưa hề chạm tới luật thăng hạng.

- **Comment còn sót cũng đánh lừa được.** Ô 23 của ta vẫn ghi `# rel > 250 captures…` sau khi
  code đã đổi. Sửa comment cùng lúc vá.

- **Hết lượt trong ngày trả 403 chứ không phải `exceeded`**, nên nhánh xử lý hết lượt phải ngủ
  chờ reset thay vì thoát, và một kernel đã đẩy xong phải được **đăng ký vào hàng nộp** chứ
  không bỏ rơi.

- `Maximum batch GPU session count of 2 reached` = hết slot, **không phải lỗi** — phải xếp hàng
  thử lại.

- Bộ phân loại an toàn của Claude Code chặn chép mã từ notebook Kaggle ngoài vào notebook nộp.
  Cần xin người dùng duyệt **tường minh, ghi rõ tên nguồn** (ví dụ
  `guhongbin/casmi26-v465-v15-pop015`), và giữ ghi công + giấy phép trong notebook.
