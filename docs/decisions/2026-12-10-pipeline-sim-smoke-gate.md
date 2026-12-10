# Smoke gate pipeline_sim — byte-identical 12 visible

**Ngày:** 2026-12-10 · **Người:** Claude (reorg session)

## Điều gì
pipeline_sim (s00→s03) replay notebook H20d; smoke gate = byte-exact submission.csv
trên 12 visible molecules so với reference từ Kaggle smoke kernel.

## Đo bằng gì
tests/test_psim_smoke.py — filecmp.cmp(shallow=False); skip rõ ràng khi fixture thiếu.

## Kết quả
- s00 materialise: PASS (8/8 module pin + frozen pin d1e757c2… khớp).
- s01/s02/s03 code hoàn tất; **byte-identical gate PENDING Kaggle smoke run** —
  local không tải nổi 30 dataset mounts (~50 GB).
- Reference sẽ chụp bằng smoke kernel 12 visible (pattern fork-*-smoke).

## Quyết định
Chạy smoke trên Kaggle kernel trong nhịp nộp; khi fixture có, test tự bật.

## Phương án bị loại
- Chạy smoke local: 30 datasets ~50 GB, không tải nổi trước 14/12.
