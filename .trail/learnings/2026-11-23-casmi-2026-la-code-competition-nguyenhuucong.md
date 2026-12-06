---
title: CASMI 2026 là code competition
author: Nguyenhuucong
date: 2026-11-23
id: l-e1d25e64
scope: repo
status: active
touches:
  - scripts/build_submission_notebook.py
  - artifacts/submitted.txt
  - README.md
  - "artifacts/public_nb/su2567_casmi26-v22-pubchemlite-n1a/casmi26-v22-pubchemlite-n1a.py#_factorial_entry.rerank_row"
---

## Decided
Cuộc thi enveda-CASMI26 là **code competition**: nộp file CSV qua CLI bị trả `400 Bad Request` từ `CreateSubmission`. Mọi bài nộp phải đến từ notebook. Notebook đang dùng: `cngnguynhuuz/casmi26-v7c-e006-fraggap` (private, T4, internet tắt, 14 dataset cộng đồng gắn kèm), điểm công khai **0,441**, nộp 13/10/2026.


**Cú pháp ĐÚNG để nộp (18/10/2026) — thiếu là hỏng:**
```
kaggle competitions submit -c <comp> -k <owner/kernel> -f submission.csv -v <N> -m "..."
```
Code competition **cần cả `-f` (tên tệp output) và `-v` (số phiên bản)**. Ghi chép cũ của
tôi nói "không dùng -f" — SAI, và chính nó là lý do suốt hai ngày không nộp được gì.
Ngoài ra **mỗi version chỉ nộp được MỘT lần** (nộp lại trả 403); muốn mẫu thứ hai phải đẩy
version mới. Quy trình: `kaggle kernels push` (SMOKE 12 phân tử, ~18 phút) → submit → Kaggle
CHẠY LẠI đầy đủ trên tập ẩn khi tính điểm. Không
cần chờ lượt chạy đầy đủ ở bước đẩy.

**Ba cái bẫy đã vấp thật:**

1. **`kaggle kernels push` trả `Maximum batch GPU session count of 2 reached`** khi có 2
   phiên GPU đang hoạt động — và hai phiên đó **có thể KHÔNG hiện ra** khi hỏi
   `kaggle kernels status` trên các slug của mình (phiên của notebook khác vẫn giữ chỗ).
   Đừng kết luận "chỉ có 1 kernel chạy nên phải đẩy được"; hãy kiểm `kaggle quota` và
   hỏi người dùng.
2. **`kernel-metadata.json` copy từ kernel cũ phải bỏ `machine_shape`** (giữ nó thì
   SaveKernel trả 409 Conflict không kèm lý do), nhưng **GIỮ `docker_image`** (ảnh
…

## Watch out
Sửa notebook rồi `kaggle kernels push`, sau đó
`kaggle competitions submit -c <comp> -k <kernel> -f submission.csv -v <N>` — **có cả `-f`
và `-v`**. Notebook chạy chế độ SMOKE 12 phân tử khi commit, chạy toàn bộ khi tính điểm.
Vòng lặp thử lại phải bền với `403` và chỉ dừng ở `exceeded`.

**PHẢI TỰ CHỐNG TRÙNG — mọi tiến trình nộp đọc/ghi chung `artifacts/submitted.txt` trước khi
nộp.** Lúc đầu có hai script độc lập (`submit_loop.sh` và `push_then_submit.sh`) cùng nhắm một
version → mất một lượt. Một tiến trình nộp, một nguồn sự thật. Xem casmi-competition-landscape.
…

_From Claude Code's memory of this repo, last updated Nov 19._
