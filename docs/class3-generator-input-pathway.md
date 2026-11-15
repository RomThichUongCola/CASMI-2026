# Đường vào của phổ trong bộ sinh Class-3: nút thắt là MÔ HÌNH, không phải dữ liệu

Ngày 2026-11-15. Câu hỏi đặt ra: bộ sinh spectrum→SMILES thất bại nhiều lần là vì **dữ liệu**
hay vì **mô hình**? Tài liệu này trả lời bằng đo đạc, và chỉ ra một lỗi kiến trúc cụ thể.

## Bối cảnh: nút thắt đã được khoanh vùng

`scripts/eval_isomer_separability.py` cho thấy khi vũ trụ ứng viên đã được lấp đầy (trung vị
115 đồng phân mỗi công thức), bộ chấm MetFrag-lite đưa cấu trúc đúng vào top-25 với **96,7%**,
hạng trung vị **2**, MRR 0,6115 so với ngẫu nhiên 0,87%. Nghĩa là **xếp hạng đã xong**;
phần thiếu là **đưa được cấu trúc đúng vào danh sách**. Đó là việc của bộ sinh.

Vậy bộ sinh hỏng ở đâu?

## Dụng cụ đo

Hai đại lượng, cả hai đều không phụ thuộc xếp hạng:

1. **coverage@N** — tỉ lệ truy vấn mà cấu trúc đúng nằm trong N mẫu **lấy mẫu** (không phải
   beam search: beam tìm mode, không đo support). `scripts/eval_c3_sampler_coverage.py`
   giải mã N chuỗi song song trong một forward mỗi bước.
2. **biên điều kiện hoá (conditioning margin)** — thay phổ thật bằng phổ 0, hoặc xáo trộn
   phổ giữa các mẫu, rồi đo token-loss đổi bao nhiêu. Một mô hình thật sự dùng đầu vào phải
   mất rất nhiều độ chính xác khi phổ bị phá.

## Kết quả

Chạy `artifacts/gen_run_cov150k` — 150.000 cặp phổ–cấu trúc thật, 8,1M tham số, 12 epoch,
val_loss giảm đều 0,870 → 0,666 → …

### 1. Mô hình bỏ qua đầu vào hoàn toàn

Trên 128 dòng val (cấu trúc chưa từng thấy):

| phổ đưa vào | token-loss |
|---|---|
| phổ thật | 0,71096 |
| phổ = 0 | 0,71091 (Δ **−0,00005**) |
| phổ xáo trộn giữa các mẫu | 0,71087 (Δ **−0,00009**) |

Xoá sạch toàn bộ thông tin phổ **không làm loss xấu đi**. Mô hình không dùng phổ.

### 2. Phân phối token đầu giống hệt nhau giữa các phân tử khác nhau

Bốn phân tử val khác nhau (C18H30N4O2, C13H12F3N5OS, C17H21N3OS, C13H16N4O2):

```
q0 'C':0.778 'O':0.186 'N':0.027 'F':0.004 'c':0.003
q1 'C':0.781 'O':0.184 'N':0.026 'F':0.004 'c':0.003
q2 'C':0.778 'O':0.186 'N':0.027 'F':0.004 'c':0.003
q3 'C':0.777 'O':0.187 'N':0.027 'F':0.004 'c':0.003
```

Khoảng cách L1 trung bình **0,0017** (0,17%). Hoán đổi phổ giữa hai truy vấn đổi phân phối
0,0020 — cùng cỡ với khác biệt giữa hai phân tử khác nhau.

## Cơ chế

`Seq2Seq.encode_condition` trong `scripts/train_gen_bf16.py`:

```python
self.proj = nn.Linear(n_bins, d_model)          # Linear(2000 -> 256)
...
encoder_input = self.proj(spectrum) + condition  # [B, d_model] — MỘT vector
encoded = self.enc(encoder_input.unsqueeze(1))   # [B, 1, d_model]
```

Toàn bộ phổ 2.000 bin đi qua **một lớp tuyến tính duy nhất** thành **một** vector, và decoder
cross-attend vào memory dài **1**. Với memory dài 1, cross-attention suy biến: softmax trên
một khoá duy nhất bằng 1, đầu ra là `W_v · memory` lặp lại cho mọi vị trí — tức là **một hằng
số cộng thêm theo từng mẫu ở mỗi lớp**. Decoder không có chỗ nào để căn một mảnh phổ với một
phần của chuỗi SMILES.

Kiểm chứng bằng số trên một lớp decoder: đo độ lệch chuẩn của đầu ra cross-attention **theo
vị trí** trong chuỗi.

| memory | std theo vị trí |
|---|---|
| dài 1 | **1,4e-08** (nhiễu số thực) |
| dài 8 | 0,0125 |

Decoder không phân biệt được vị trí nào qua cross-attention khi memory dài 1 — mọi vị trí nhận
đúng một vector.

Với đường vào yếu như vậy, cực tiểu hoá token-CE đưa mô hình thẳng tới nghiệm dễ: **học phân
phối biên của SMILES, bỏ qua phổ**. Teacher forcing che mất điều này vì luôn cho tiền tố đúng;
loss thấp mà năng lực sinh bằng 0.

## Kết luận: dữ liệu KHÔNG phải nút thắt

Dữ liệu dùng ở đây đủ và sạch:

- 150.000 cặp phổ–cấu trúc thật, **mỗi cấu trúc đúng 1 phổ**;
- tập val 7.500 cấu trúc **không trùng cấu trúc nào** với train → phép đo là tổng quát hoá
  sang cấu trúc chưa thấy, không phải học thuộc;
- 0 khoá trùng với `artifacts/class3_proxy.parquet` (kiểm theo cả `key` và `smiles`).

Nút thắt là **kiến trúc**. Điều này khớp với learning 2026-10-31 ("thất bại của phương pháp,
đừng thử lại với nhiều epoch hơn mà không đổi kiến trúc") và giải thích luôn các quan sát cũ:
DreaMS conditioning đổi loss 0,000126, margin đúng-vs-xáo-trộn thất bại.

## Một lỗi phụ, cũng phải sửa: điều kiện hoá chết

`artifacts/gen_train_150k.parquet` chỉ có `key, smiles, precursor_mz, mz, intensity`. Không có
adduct, instrument, neutral_mass, collision energy. Hệ quả:

- `adduct_id("")` → 0 = `padding_idx`, vector **0** → nhánh adduct chưa từng nhận gradient;
- `instrument` thiếu → mặc định `"Other"` → chỉ hàng 5 của embedding được train;
- `neutral_mass = 0`, `collision_energy = 0` → metadata là hằng số.

Khi đánh giá trên proxy Class-3 (adduct thật `[M+H]+`→1, `[M+Na]+`→5, `[M-H]-`→7; instrument
`QTOF`→3), mô hình nhận **vector ngẫu nhiên chưa train** cộng vào conditioning. Đo được: tính
hợp lệ SMILES trên dòng val (adduct rỗng, instrument `Other`) là 50–57/100, nhưng trên proxy
Class-3 chỉ còn 2–4/100. Mọi kết quả trước đây đánh giá trên proxy bằng checkpoint train
không có cột adduct đều bị nhiễu bởi lỗi này.

## Bước tiếp theo và cổng đăng ký trước

Sửa đường vào: thêm encoder tích chập cho ra 125 token (tuỳ chọn `--encoder cnn`, mặc định
`linear` để giữ nguyên hành vi cũ), để decoder cross-attend vào memory dài 125 thay vì 1.
Train lại trên tập có đủ điều kiện hoá (`artifacts/gen_train_cnn150k.parquet`, cắt từ
`gen_train_class3_250k_v2.parquet`).

**Cổng, đo trước khi bàn tới coverage:**

| chỉ số | ngưỡng | ý nghĩa |
|---|---|---|
| Δ token-loss khi xáo trộn phổ | **≥ +0,20 nats** | mô hình thật sự dùng phổ |
| L1 phân phối token đầu giữa 2 phân tử khác nhau | **≥ 0,05** | đầu ra phụ thuộc đầu vào |
| tính hợp lệ SMILES khi lấy mẫu | **≥ 0,80** | đã học ngữ pháp |

Chỉ khi cả ba đạt mới đo `coverage@N` và mới có ý nghĩa bàn tới việc tích hợp.

## Lưu ý khi đọc kết quả

- Coverage phải đo bằng **lấy mẫu**, không phải beam: beam tìm mode và trả về vài chuỗi gần
  trùng nhau, nên beam@25 không phân biệt được "mô hình yếu" với "mô hình không tồn tại".
- `beam_search` trong `eval_gen_class3.py` chạy một forward cho **mỗi beam** ở mỗi bước;
  width 200 là 200 forward/bước. Dùng `sample_candidates` trong
  `eval_c3_sampler_coverage.py` (N chuỗi song song, một forward/bước).
- Khoá so sánh: cả đáp án và ứng viên phải đi qua **cùng** một hàm `_key14`. Không trộn với
  cột `key14` của parquet proxy (cột đó chuẩn hoá tautomer; bản RDKit trên instance Vast có
  binding `TautomerEnumerator` hỏng và rơi về khoá thô — khoá thô là thước đo chặt hơn, nên
  coverage đo được là cận dưới).
