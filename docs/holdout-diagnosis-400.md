# Chẩn đoán holdout 400 phân tử h0

Chạy trên `artifacts/holdout_runs/apexfull-ds-pub` (22/10), tệp kết quả
`artifacts/holdout_e2e_ho_apexfull_ds_pub.csv`. Tái lập bằng:

```bash
.venv/bin/python scripts/diagnose_holdout_400.py \
    --run-dir artifacts/holdout_runs/apexfull-ds-pub \
    --results artifacts/holdout_e2e_ho_apexfull_ds_pub.csv \
    --out artifacts/holdout_diag_400
```

Xuất ra `artifacts/holdout_diag_400/per_molecule.csv` (một hàng mỗi phân tử) và
`report.json`. Đáp án so bằng InChIKey14 sau chuẩn hóa tautomer, dùng đúng hàm của
`scripts/score_holdout.py`.

**Kiểm chứng chéo trước khi đọc:** script tính lại hạng từ `submission.csv` rồi so
với tệp kết quả đã có — 400/400 hàng, **0 lệch hạng**, MRR tính lại `0.8052` đúng
bằng MRR cũ. Nếu con số này lệch, mọi số dưới đây vô nghĩa.

## 1. Toàn bộ phần mất là XẾP HẠNG, không phải độ phủ

| | n | MRR@25 | top-1 | phủ |
|---|---|---|---|---|
| tổng | 400 | **0.8052** | 0.667 | 1.000 |
| FULL (Class 2) | 200 | 0.7017 [0.6588, 0.7445] | 0.500 | 1.000 |
| PART (Class 1) | 200 | 0.9087 [0.8792, 0.9367] | 0.835 | 1.000 |

`0/400` phân tử không có đáp án trong danh sách 25. Phân bố hạng:

```
FULL  1:100  2:52  3:35  4:6  5:2  6:3  7:1  8:1
PART  1:167  2:24   3:7  4:1  6:1
```

77,9 đơn vị MRR bị mất, chia thành **38,0 ở cặp hạng 1→2** và **39,9 ở hạng ≥3**.
FULL chiếm 59,7 (77%) toàn bộ phần mất.

## 2. Nguyên nhân: nhầm đồng phân, nhưng không phải đồng phân gần

Trong 133 ca xếp sai, **124 ca (93%) kẻ thắng CÙNG CÔNG THỨC** với đáp án; chỉ 9 ca
khác công thức. Nhưng Tanimoto Morgan-r2 giữa kẻ thắng và đáp án có trung vị chỉ
**0,449**, và 58 ca dưới 0,4. Tức là phần lớn không phải "đồng phân suýt giống nhau",
mà là cấu trúc khác hẳn về mặt phổ mà vẫn trùng công thức.

Hệ quả cho hướng "bộ chấm đồng phân": chỉ 21/133 ca có Tanimoto ≥ 0,7. Sửa hết nhóm
đó cũng chỉ đáng khoảng **0,05 MRR trên holdout**, và đó là con số đã bị LB bác một
lần (xem `docs/class3-solution-research.md`, mục bộ chấm đồng phân).

Kênh khối lượng đã bão hòa: lệch khối lượng chính xác giữa kẻ thắng và đáp án có
trung vị **0,0 ppm**; chỉ 3/133 ca lệch quá 5 ppm. Không còn gì để lấy ở đây.

## 3. Phát hiện chính: 385/400 phân tử đã được bể tĩnh xếp hạng 1 sẵn

Đáp án nằm ở hạng 1 trong từng nguồn ứng viên, theo lớp:

| nguồn | FULL | PART | nhận xét |
|---|---|---|---|
| `prefusion` (bể tĩnh, trước overlay) | **191/200** | 175/200 | rò rỉ |
| `base_tail` (bể tĩnh) | **199/200** | 186/200 | rò rỉ |
| `engine2` (kênh động) | **1/200** | 139/200 | nguồn thật duy nhất |
| `pubchem` | 0/200 | 0/200 | không đóng góp đáp án nào |
| `fusion_overflow` | 0/200 | 0/200 | không đóng góp đáp án nào |

Trên **199/200 phân tử Class 2**, `base_tail` đã đặt sẵn đáp án ở hạng 1. Kênh động
duy nhất (`engine2`) chỉ phủ **1/200**. Nghĩa là: **holdout này không có tín hiệu
Class 2 nào không bị rò rỉ.**

`pubchem` chứa đáp án **0/400** — kiểm bằng cả `pc_keys` thô lẫn InChIKey14 chuẩn hóa
tautomer. Đây là kênh mở rộng analog: ứng viên cùng họ nhưng thay thế F/Cl, không bao
giờ trùng đáp án. `fusion_overflow` cũng 0/400.

### Tập sạch

Định nghĩa: đáp án **không** được `prefusion` hoặc `base_tail` xếp hạng 1.

**n = 15** (14 PART + 1 FULL). Trên 15 phân tử này pipeline được MRR `0.7356`, top-1
`0.5333`, phủ 1,0.

Vậy "trần oracle" mà script báo — MRR `0.9879` nếu luôn chọn nguồn tốt nhất — **là
trần giả**: hai nguồn đóng góp nó (`prefusion`, `base_tail`) đều là bể rò rỉ. Con số
đó không phải headroom, nó là phần thưởng cho việc học thuộc đáp án.

## 4. Overlay đang làm đúng việc, và đó là lý do holdout trông tệ

So danh sách trước overlay (`prefusion`) với bản cuối:

| | MRR trước | MRR sau | tốt lên | xấu đi | không đổi |
|---|---|---|---|---|---|
| tổng | 0.9560 | 0.8052 | 19 | 127 | 254 |
| tập sạch (n=15) | 0.4611 | **0.7356** | 9 | 1 | 5 |
| tập rò rỉ (n=385) | 0.9753 | 0.8079 | 10 | 126 | 249 |

**126 trong 127 ca bị đẩy xuống là phân tử rò rỉ.** Overlay từ chối tin hạng 1 của bể
tĩnh — đúng hành vi cho dữ liệu ẩn, nơi cấu trúc đánh giá *không* nằm trong bể. Trên
tập sạch, cùng overlay đó nâng MRR `0.4611 → 0.7356` (+0,27).

Đây chính là cơ chế đã lừa ta một lần: `base_tail` thô đạt 0,98 trên holdout nhưng nộp
ra LB 0,363 (xem `docs/nhat-ky.md`). **Không được đọc 0,9560 hay 0,9879 như cơ hội.**

## 5. Kết luận và việc nên làm

1. **Holdout 400 phân tử đã cạn với Class 2.** Không có thước đo Class 2 nào trên tập
   này mà không bị rò rỉ. Mọi cải tiến "khôi phục" 0,95+ ở đây sẽ là học thuộc.
2. **Class 1 đã đóng** (0,9087, và phần sạch của nó còn tốt hơn). Trần đồng phân ở đây
   chỉ khoảng +0,003 LB — khớp với kết luận đã có.
3. **Đo Class 2 phải chuyển sang miền 248 truy vấn MassBank thật** — nơi đáp án không
   nằm sẵn trong bể vàng. Đó cũng là kế hoạch tuần này.
4. **Kênh PubChem và fusion_overflow không đóng góp gì trên holdout** — trước khi đầu
   tư thêm vào chúng, cần một phép đo khác chứng minh chúng có phủ thật.
5. Nếu dựng holdout mới: **bắt buộc loại cấu trúc đánh giá khỏi bể tĩnh và FPNet**, và
   kiểm bằng chính script này — cột `prefusion@1`/`base_tail@1` phải về gần 0.
