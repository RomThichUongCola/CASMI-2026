# pipeline_sim replay trên vast1 — đầy đủ qua cell 40

**Ngày:** 2026-12-11 · **Người:** Claude (reorg session)

## Điều gì
Chạy thử pipeline_sim (s00→s03) trên vastai để xác nhận code hoạt động đúng trước khi dùng
làm pre-submit validation.

## Đo bằng gì
`python -m pipeline_sim.run upto=s03_final_check ctx.allow_partial=true` trên vast1
(RTX 3060, py313 venv, mounts 20+ datasets trong /kaggle/input).

## Kết quả
- **s00 materialise: PASS** — cache key giống hệt local (13bba72da…), 9/9 pins verified.
  Chứng tỏ materialise là hàm thuần của notebook, không phụ thuộc môi trường.
- **s01 runner baseline: 95%** — pipeline 0.465 chạy 76 phút trên 400 molecules (SMOKE
  không kích hoạt vì spectrum_id md5 khác pin — mount vast1 khác file Kaggle). Fail cell 48:
  `Engine 2 did not cover all active molecules` (ENG 399/400). Dùng `allow_partial` để
  giữ submission.csv đã ghi (401 rows, valclean IDs đầy đủ).
- **s02 overlay cells: 8/11 cells DONE** — cell 33 (analog input), 34 (analog channel —
  dump candidates 295 molecules, panel logit corr 1.0000), 35 (VT overlay), 36 (VT agree),
  37 (snapshot), 38 (e160 strat), 39 (weak group) chạy hết. Cell 40 fail vì
  `frozen_candidate_evidence.parquet` không tồn tại (hệ quả s01 fail cell 48 trước
  export()). Cells 42/43 cần evidence parquet này nên dừng ở đây.

## Các lỗi môi trường pipeline_sim bắt được (giá trị của stage sim)
1. IPython/matplotlib/seaborn/sklearn thiếu → đã cài dev deps.
2. rdkit version 2026.09.1 ≠ pin 2026.03.3 → **venv pin đổi đúng**.
3. Mount offline-val có test.parquet path ngắn hơn competition → `find()` nhầm →
   rename backup (rollback được).
4. test.parquet/sample_submission.csv là symlink → cp thành file thật.
5. Blob path literal `/kaggle/working` → remap qua builtins.open + Path.open + os.path.join.
6. OURS_BUNDLE/IS_RERUN/NB_T0/COMP globals thiếu trong scope → driver inject.
7. libgomp thiếu cho lightgbm → LD_LIBRARY_PATH torch/lib.

## Quyết định
Pipeline_sim đạt mức tin cậy cho pre-submit check: chạy s00 nhanh (giây) + s01/s02
lâu (giờ) để bắt lỗi mount/env/import trước khi push Kaggle. Cell-48 root cause
(ENG 399/400 trên vast1) là vấn đề data mount vast1, không phải code — sửa sau.

## Phương án bị loại
- Tải 5 datasets scorers: ĐÃ LÀM (jnliang v7/v9/v10/v11 vào /kaggle/input).
- Bypass assert cell 48: can thiệp pipeline pinned — không làm.
