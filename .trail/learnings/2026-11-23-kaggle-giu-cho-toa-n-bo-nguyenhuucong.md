---
title: Kaggle GIỮ CHỖ toàn bộ timeout phiên vào hạn mức GPU (mặc định 12 h)
author: Nguyenhuucong
date: 2026-11-23
id: l-eac89ebd
scope: repo
status: active
touches:
  - artifacts/holdout_runs/apexfull-ds-pub-tb/run_manifest.json
  - scripts/gpu_ledger.py
  - scripts/push_all.sh
---

## Decided
Đo ngày 24/10/2026 bằng `GetAcceleratorQuotaStatistics` + log lượt chạy thật.

**Một lượt chạy tốn gì**

`artifacts/holdout_runs/apexfull-ds-pub-tb/run_manifest.json` cho `secs: 10411` (2,89 h).
Phân rã:

| phần | thời gian | tỉ lệ |
|---|---|---|
| ICEBERG (GPU) | 1.920 s | 18% |
| GLACIER (GPU) | 774 s | 7% |
| engine CPU + N1 | ~7.700 s | 74% |

GPU chỉ chiếm 26% thời gian, **nhưng cả phiên bị tính vào hạn mức** vì kernel giữ GPU
suốt lượt chạy.

**Phát hiện quyết định: Kaggle GIỮ CHỖ theo TIMEOUT, không theo thời gian dùng thật**

API trả (chuỗi dị dạng, phải tự bóc — xem `scripts/gpu_ledger.py`):

```
timeUsed     = "322.750194.0s"     (số thật là 322,75)
timeReserved = "43047.783402.0s"   <- ~12 GIỜ cho MỘT phiên đang chạy
```

`timeReserved` = toàn bộ timeout của phiên (mặc định 12 h), giữ chỗ ngay khi phiên bắt
đầu. Với trần 30 h/tuần, **hai phiên song song khoá 24 h** dù mỗi lượt chỉ chạy ~2,9 h.
Đây là lý do thật của các lỗi `Maximum batch GPU session count of 2 reached` và
`Maximum weekly GPU quota ... reached` xuất hiện sớm hơn dự tính.

**Sửa: luôn đẩy bằng `-t 14400` (4 h).** `kaggle kernels push -p <dir> -t 14400`.
Đã cài trong `scripts/push_all.sh`. Giữ chỗ giảm từ 43.200 s xuống 14.400 s mỗi phiên.

**Nhịp: nút thắt là LƯỢT NỘP, không phải lượt chạy**

**SỬA LẠI 24/10 — con số trước đó sai vì lẫn lượt holdout với lượt nộp.** `test.parquet`
của cuộc thi chỉ có **12 phân tử** (bản placeholder, xem casmi-test-is-placeholder),
…

## Watch out
1. **Nhịp: 2–3 kernel nộp mỗi ngày**, đẩy song song 2 slot, mỗi kernel nộp đúng một lần.
2. Vẫn đẩy bằng `-t 14400` để không khoá hạn mức bằng timeout 12 h.
3. **Xác thực equivalence rẻ**: vì chỉ 12 phân tử, có thể so `submission.csv` của hai
   biến thể byte-for-byte trong ~21 phút thay vì chạy holdout 3 h.
4. Trước khi đẩy: `python scripts/gpu_ledger.py`.

_From Claude Code's memory of this repo, last updated Oct 24._
