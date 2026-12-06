---
title: Endpoint REST api/v1/...CreateCodeSubmission đã bị Kaggle khoá (403…
author: Nguyenhuucong
date: 2026-11-23
id: l-9e6b9edc
scope: repo
status: active
touches:
  - scripts/submit_loop.py
  - artifacts/submitted.txt
---

## Decided
Ngày 22/10/2026, `scripts/submit_loop.py` gọi thẳng
`POST https://www.kaggle.com/api/v1/competitions.CompetitionApiService/CreateCodeSubmission`
và nhận **403** với thông điệp:

```
{"error":{"code":403,"message":"Permission 'competitions.participate' was denied","status":"PERMISSION_DENIED"}}
```

Thông điệp này **đánh lừa**: nó trông như hết lượt hoặc thiếu quyền tài khoản. Thực tế
cùng lúc đó, `kaggle competitions submit -c ... -k ... -f submission.csv -v 1`
nộp **thành công** và in `4 submissions remaining today.` — vì CLI đi qua SDK mới
(`api.kaggle.com/v1`, `competitions.competition_api_client.create_code_submission`).

Cả **hai** token (`~/.kaggle/access_token` và `access_token_289`) đều bị 403 ở endpoint
REST cũ ⇒ không phải lỗi token, không phải lỗi tài khoản. Endpoint cũ đã bị khoá.

**Hệ quả đã trả giá:** vòng nộp Python (viết ngày 21/10) **chưa từng nộp được lượt nào**.
Ba lượt nộp thành công duy nhất trong `artifacts/submitted.txt` (`e2r2`, `dualgate`,
`stack53`, ngày 20/10) đều do các script **bash gọi CLI**. Các lần "403/429" mà vòng nộp
ghi log đã bị hiểu sai thành "hết lượt" / "bị cấm tốc độ" suốt hai ngày.

**Why:** Mã phân loại lỗi của vòng nộp coi `403 + "participate"` là *hết hạn mức* và ngủ
tới mốc reset 17:00 UTC. Vì thế một lỗi quyền vĩnh viễn bị hiểu thành lỗi tạm thời, và
mỗi ngày trôi qua mà không ai thấy gì bất thường — log trông hợp lý.

## Watch out
1. **Chỉ nộp bằng CLI**, đừng tự dựng lại đường REST. `scripts/submit_loop.py` nay gọi
   `kaggle competitions submit` qua `subprocess` và nhận diện thành công bằng chuỗi
   `submissions remaining`.
2. Code competition **bắt buộc có `-v <số>`**; bỏ `-v` ⇒ `Code competition submissions
   require both the output file name and the version number`. Không có chế độ "latest".
3. API **không cho đọc số phiên bản** kernel (`kernels.get` 403 với mọi `slug/N`).
   Phải lấy số từ output của `kaggle kernels push` ("Kernel version N successfully
   pushed") và lưu lại — đừng suy đoán.
…

_From Claude Code's memory of this repo, last updated Oct 22._
