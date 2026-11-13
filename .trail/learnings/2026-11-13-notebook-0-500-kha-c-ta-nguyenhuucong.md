---
title: "Notebook 0,500+ khác ta ở overlay thư viện hai tầng biết adduct, không phải ở model v80"
author: Nguyenhuucong
date: 2026-11-13
branch: main
cost: { minutes: 22, tokens: 237436 }
id: l-847b9c35
scope: repo
status: active
src: agent
---

## Decided
So cấu trúc ba notebook công khai với bản 0,487: khác biệt CHUNG duy nhất là gắn kernel source `popwenman/casmi26-scorer-train-v80` (kit công khai sanpier Apache-2.0, chỉ đổi epochs 16->80). Nhưng đó không phải nguồn điểm.

Bằng chứng: `ionwraith` tự ghi 0,487 và `v589` ghi 0,484, CẢ HAI đã gắn v80 -> v80 không chuyển được điểm. Bảng alex chilton mà ionwraith trích lại: `V8='BOTH'` = 0,461 vs `V8='MASS'` = 0,481 -> bật lại bộ xếp lại đồng phân mất 0,02.

Thứ chỉ bản tự công bố 0,500+ (ozertuu) có là overlay thư viện ngoài HAI TẦNG biết adduct: bảng ADDUCT_DELTA đủ 10 adduct, ép tương thích adduct, cổng ExactMolWt <= 15 ppm, Tier1 cos>=0.80 đẩy hạng 1, Tier2 0.72-0.80 chèn hạng 2, Tier3 0.65-0.72 nâng ứng viên trong bể lên hạng 2, có audit tier1/tier2/tier3. Đây là thay đổi chạm hạng 1.

## Tried and ruled out
- Coi v80 là thành phần +0,013: bị chính hai notebook kia bác (0,484/0,487 khi đã có v80).
- Lấy luôn V8='BOTH' của ozertuu: bảng công khai đo nó tệ hơn MASS 0,02.
- Tin tiêu đề "[0.500+]": API `kernels list` không trả cột điểm cho notebook competition, bảng LB chỉ có đội -> claim này CHƯA xác minh.

## Watch out
`_swap_to_ours` chọn `_hits[0]` theo thứ tự `rglob`, mà dataset `bgunshui/casmi26-scorer-v2-model` vẫn được gắn, nên gắn v80 mà không vá thì bundle "ours" là ai tuỳ hệ thống tệp. Phải `sorted(rglob)` + ưu tiên đường dẫn có 'scorer-train-v80', và log `OURS SELECTION: N candidates, M preferred` là dòng audit bắt buộc đọc.

In the code:
- scripts/build_v80_ensemble_variant.py (2 vá trong ô 14, assert mỗi anchor khớp đúng một lần)
- scripts/build_dual_tier_overlay_variant.py (thay ô 23, 11314 -> 14257 ký tự)
- Diff lưu ở artifacts/frontier_diff/; tài liệu docs/high-score-frontier-diff-2026-11-13.md
- Đã nộp: ref 58308437 (v80 ensemble), ref 58308442 (v80 + overlay hai tầng)
