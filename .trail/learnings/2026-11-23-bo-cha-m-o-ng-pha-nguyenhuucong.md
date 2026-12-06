---
title: "Bộ chấm đồng phân cùng công thức huấn luyện trên MassBank thật: top-1 0,191 (cổng 0,30),…"
author: Nguyenhuucong
date: 2026-11-23
id: l-a935d24e
scope: repo
status: active
touches:
  - scripts/build_isomer_model_notebook.py
---

## Decided
Kernel `kaggle/isomer-model` (`scripts/build_isomer_model_notebook.py`), 3 phiên bản,
0 lượt nộp. Dữ liệu: MassBank đầy đủ parse được **84.959 phổ / 9.170 cấu trúc**
(`artifacts/massbank_all.parquet`, dataset `cngnguynhuuz/casmi26-massbank-all`).

**Thiết kế:** truy vấn = phổ MassBank; ứng viên = đồng phân cùng công thức trong bể 710k +
chính cấu trúc truy vấn; 17-18 đặc trưng (13 mảnh phổ + số nguyên tử nặng + số vòng);
LightGBM lambdarank; loại toàn bộ 297 khoá của tập eval khỏi train.
Kiểm định trên đúng 248 cấu trúc Class-2 thật, ứng viên lọc công thức từ PubChem.

| | top-1 | top-3 | MRR |
|---|---|---|---|
| cổng đăng ký trước | **≥ 0,30** | | |
| v2 (có `f_dm` hỏng) | 0,170 | 0,330 | 0,285 |
| **v3 (bỏ `f_dm`)** | **0,191** | 0,381 | 0,305 |
| `f_comb_max` cùng tập | 0,263 | 0,402 | 0,355 |

**Lỗi của tôi ở v2:** `f_dm` = |khối lượng ứng viên − `nm_q`|, nhưng `nm_q` là `precursor_mz`
ở train và `neutral_mass` ở eval. Đặc trưng quan trọng thứ hai ⇒ mô hình học đúng thứ hỏng.
Bỏ đi thì top-1 0,170 → 0,191. Vẫn dưới cổng.

**Giá trị trộn (mô phỏng trên 248 ca, lưới vị trí 2–8 × K 1–10):** tốt nhất **+0,0040 MRR**
⇒ **+0,0013 LB**. Xem casmi-class2-real-numbers: trần với bộ chấm HOÀN HẢO là +0,05 LB,
nhưng mô hình thực tế chỉ đạt 0,19 nên gần như toàn bộ trần bị bỏ phí.

**BẪY ĐO LƯỜNG mới phát hiện:** baseline `f_comb_max` **bị chi phối bởi hoà điểm** — phần lớn
trong ~200 ứng viên không khớp mảnh nào nên cùng bằng 0. Hai lần chạy với **cùng tập ứng viên
…

## Watch out
đừng thử lại họ "đặc trưng mảnh phổ + GBM" cho bài toán này — nó đã đo được
là kém hơn heuristic đơn giản. Muốn vượt thì phải dùng mô hình spectrum→structure thật
(dự phổ từ cấu trúc, hoặc mô hình sinh), không phải thêm đặc trưng thủ công.

---

**THỬ LẠI ĐÚNG HỌ MÔ HÌNH "THẬT" (2026-11-01) — VẪN TRƯỢT CỔNG.**

Lần trước kết luận: phải dùng spectrum→structure thật. Đã dựng đúng thứ đó: GNN trên đồ
thị phân tử + mỗi mảnh cắt 1 liên kết = trung bình embedding nguyên tử + khối lượng chính
xác; đỉnh phổ ghép với mảnh bằng cổng Gaussian theo khối lượng × attention học được;
…

_From Claude Code's memory of this repo, last updated Nov 1._
