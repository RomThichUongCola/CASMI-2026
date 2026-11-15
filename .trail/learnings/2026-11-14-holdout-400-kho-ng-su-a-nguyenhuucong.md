---
title: "Holdout 400 không sửa được bằng lọc prior: rò rỉ nằm ở split của model, không ở CSV"
author: Nguyenhuucong
date: 2026-11-14
branch: main
cost: { minutes: 36, tokens: 880298 }
id: l-1caf13ef
scope: repo
status: active
src: agent
---

## Decided
Đóng nhánh "làm holdout honest bằng lọc bảng prior". Audit quét mọi cột khóa trong mọi dataset mount được (400 khóa nhúng thẳng vào kernel vì dataset holdout cũ trả 403 với tài khoản mới): 32 tệp chứa khóa, nhưng popularity prior KHÔNG phải thủ phạm.

Số đo: `pool_popularity.csv` có `pop` p50 = 1,61 cho cấu trúc holdout so với 2,08 của toàn bể; percentile trung vị 0,360; `np_coconut` p50 = 0 so với 1. Prior xếp THẤP chúng.

Rò rỉ thật ở model: `sanpier/casmi-spectrum-model-v1/.../spectrum_split_manifest.parquet` phủ 2.659 khóa (98,6% phổ holdout) — model neural mà pipeline dùng đã thấy chúng khi huấn luyện; `casmi26-fold-safe-fpnet/split.parquet` phủ 86/400.

## Tried and ruled out
- Lọc `pool_popularity.csv` rồi dựng lại: vô nghĩa, prior không ưu ái holdout.
- Tải dataset popularity về local để lọc: dataset nặng 40,8 GB, băng thông local 630 kB/s ≈ 19 giờ. Dừng và xoá.
- `training_observed_losses.parquet` và `pool_units.parquet` (chứa cả 400 khóa): pipeline KHÔNG đọc, nên không phải nguồn.

## Watch out
`base_tail` xếp đáp án hạng 1 cho 199/200 FULL không phải bằng chứng rò rỉ CSV: bể ứng viên hợp pháp chứa đủ 400 cấu trúc (định nghĩa Class 2), cấu trúc đúng giải thích phổ tốt, và model đã thấy chúng. Muốn holdout honest phải huấn luyện lại model + dựng lại bể loại 400 khóa — nhiều ngày, và cần hàng chục GB cache.

Đừng kết luận "chéo thiết bị khó hơn" từ thảo luận công khai: đo trên dữ liệu của ta, ở cùng số tham chiếu, chéo thiết bị cho top-1 CAO hơn (0,803 vs 0,596) và cosine cùng-phân-tử cũng cao hơn (0,5445 vs 0,4267, chênh +0,0614). Phải ba lần sửa nhiễu (độ phủ thư viện, số tham chiếu) mới ra số đúng.

In the code:
- scripts/build_holdout_v2.py -> holdout_v2/ (Class 1 chéo thiết bị, giữ nguyên tên tệp)
- scripts/eval_holdout_v2_instrument.py -> holdout_v2/instrument_gap.json
- kaggle/ho-leak-audit/audit.py -> holdout_leak_audit.csv
- docs/holdout-v2-and-leak-audit.md
- Dataset holdout cũ cngnguynhuuz/casmi26-holdout-h1 trả 403 với tài khoản nguynhucng; muốn chạy holdout v2 phải publish lại dưới tài khoản mới.
