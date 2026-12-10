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

### 3. coverage@200 = 0, kể cả TRONG MIỀN

Checkpoint cuối của lần chạy (epoch 6, 200 mẫu mỗi truy vấn, lấy mẫu ở T=1,0):

| | trong miền (100 dòng val) | Class-3 proxy (31) |
|---|---|---|
| coverage@200 | **0/100** | **0/31** |
| khoá duy nhất, trung vị | 136 | 135 |
| truy vấn có công thức đúng | **2/100** | **0/31** |
| Tanimoto tốt nhất, trung vị | 0,2675 | 0,2073 |

Mô hình sinh ra ~136 cấu trúc **hợp lệ và phân biệt** mỗi truy vấn — không phải sụp mode về
một chuỗi — nhưng gần như không bao giờ trúng công thức của phân tử đích. Điểm quan trọng:
**coverage trong miền cũng bằng 0**. Nên đây không thể quy cho lệch miền Class-3; mô hình
không tổng quát hoá nổi sang cấu trúc chưa thấy ngay trong miền huấn luyện.

(Số proxy đo với `--force-adduct "" --force-instrument Other` để khử nhiễu embedding chưa
train mô tả ở dưới.)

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

## Lần sửa thứ nhất: tích chập trên vector bin — vẫn hỏng

Thêm `--encoder cnn` (ba tầng `Conv1d` cho ra 125 token) để decoder cross-attend vào memory
dài 125 thay vì 1. Kết quả sau 3 epoch: **cổng KHÔNG ĐẠT**, và lý do rất cụ thể.

Phổ MS2 thật **cực thưa**: trung vị **21 bin khác 0 trên 2000**. Đo trên 64 phổ val:

| | độ lệch chuẩn GIỮA các phổ khác nhau | độ lệch chuẩn TRONG một phổ |
|---|---|---|
| đầu ra thô của tích chập | **0,00011** | 0,00043 |

Đầu ra tích chập gần như **giống hệt nhau cho mọi phổ**: phần lớn cửa sổ tích chập (receptive
field 49 bin) không chứa đỉnh nào nên chỉ trả về bias. Train thêm không chữa được điều này —
đường vào đã chết về mặt cấu trúc, không phải vì thiếu epoch.

Cổng epoch 3 ghi nhận: `delta_loss_xao_tron = 0,0` (chính xác đến 5 chữ số),
`L1_token_dau = 0,00486`, `ty_le_hop_le = 0,5175` — cả ba dưới ngưỡng.

## Lần sửa thứ hai: token đỉnh

Thay vì vector dày, đưa **mỗi đỉnh thành một token**: đặc trưng là sin/cos Fourier của m/z ở
7 tần số cộng cường độ chuẩn hoá căn bậc hai (15 chiều), tối đa 128 đỉnh mỗi phổ, có mask che
các vị trí đệm. Encoder attention trên các token này; decoder cross-attend vào ~83 đỉnh thật
(trung bình đo được trên tập train).

Bằng chứng đầu vào có tác dụng, đo ở **khởi tạo**: phân phối token đầu của bốn phân tử val
khác nhau cách nhau **L1 = 0,6616**; sau 4 epoch chỉ còn 0,011. Đó là bằng chứng vững vì phép
đo này tất định.

Một đính chính quan trọng: con số Δ = +0,0349 ở khởi tạo mà bản nháp trước ghi là **sai** —
nó là kết quả của **một** hoán vị duy nhất. Đo lại với 8 hoán vị có seed cho
**−0,0032 ± 0,0059**, tức bằng 0. Điều này hợp lý: ở khởi tạo đầu ra là một hàm ngẫu nhiên của
đầu vào, nên cross-entropy với cặp đúng và cặp xáo trộn giống nhau về trung bình. Δ ≈ 0 lúc
khởi tạo **không** phải dấu hiệu hỏng; chỉ số có ý nghĩa ở khởi tạo là L1.

Cùng lúc đó phát hiện một lỗi nữa trong cổng: nó hoán vị `peaks` nhưng **không** hoán vị
`peak_mask`. Các phổ có số đỉnh khác nhau (trung bình 44, từ 5 đến 128), nên sau khi xáo trộn
mask không còn khớp: đỉnh thật bị che và vị trí đệm bị coi là thật. Cả hai phép thử giờ hoán
vị cả mask.

## Phát hiện chính: train XOÁ BỎ phụ thuộc đầu vào

Token đỉnh mang tín hiệu ở khởi tạo. Sau 4 epoch, đo lại đúng bốn truy vấn đó:

| | L1 phân phối token đầu |
|---|---|
| khởi tạo | **0,66160** |
| epoch 2 | 0,00496 |
| epoch 4 | **0,01132** |

(Cột Δloss ở bản nháp trước đã bỏ: các giá trị đó đo bằng một hoán vị duy nhất, ở khởi tạo
còn mắc thêm lỗi không hoán vị mask; xem mục đính chính ở trên.)

L1 giảm **58 lần**. Mô hình không thất bại trong việc học dùng đầu vào — nó **chủ động triệt
tiêu** sự phụ thuộc vốn có. Đường gradient rẻ nhất để giảm cross-entropy next-token là bỏ qua
phổ và học phân phối SMILES vô điều kiện; điều kiện hoá bị đẩy về 0 trong quá trình tối ưu.

Vì `encode_condition` đưa cả `condition` (precursor, khối lượng, adduct, instrument) vào
encoder, và decoder chỉ chạm tới mọi thứ qua cross-attention, nên khi phổ bị bỏ qua thì
**khối lượng cũng bị bỏ qua**. Mô hình thoái hoá thành mô hình ngôn ngữ SMILES thuần.

Đây là lời giải đầy đủ cho câu hỏi "dữ liệu hay mô hình": không phải dữ liệu, không phải biểu
diễn đầu vào — mà là **hàm mục tiêu**.

## Hướng sửa: áp lực căn chỉnh

Thêm `--align-weight` với InfoNCE trong batch: memory gộp (trung bình có mask trên các đỉnh)
phải khớp đúng cấu trúc của chính nó, mọi cấu trúc khác trong batch là âm bản. Đây là hạng tử
duy nhất trong huấn luyện phạt trực tiếp việc bỏ qua đầu vào; nó chặn nghiệm "mô hình ngôn
ngữ thuần" mà CE một mình luôn rơi vào.

Chỉ số cần theo dõi khi chạy: `align_loss_trung_binh` phải giảm từ ~log(batch) xuống; và cổng
`delta_loss_xao_tron` phải vượt 0,20 nats — nếu không thì căn chỉnh chỉ dạy mô hình một không
gian ẩn đẹp mà vẫn không dùng phổ khi giải mã tự do.

### Lần thử InfoNCE: vô hiệu vì đích căn chỉnh suy biến

`--align-weight 1.0`, đích là trung bình embedding token của SMILES đích. `align_loss` đứng
yên ở **4,5646** suốt 6 epoch, đúng bằng `log(96)` — mức ngẫu nhiên tuyệt đối.

Chẩn đoán: cosine giữa đại diện cấu trúc của các phân tử khác nhau là **0,9970**. Mọi cấu
trúc gần như trùng nhau, nên nhiệm vụ tương phản **không thể** giải được và không tạo áp lực
nào. Cổng cuối: Δ 0,00036; coverage trong miền **0/200**, Class-3 **0/31**.

Đây là lỗi thiết kế của phép thử, không phải bằng chứng về mô hình. Đích thay thế đã dựng:
vân tay Morgan (46,5 bit bật trung bình, Jaccard 0,105 giữa hai cấu trúc khác nhau; loss giảm
1,7477 → 0,8630 trong 40 bước trên một batch nhỏ).

### Lỗ hổng thứ ba: margin loss là no-op với kiến trúc peaks

`--condition-margin-weight` hoán vị `spec`, `prec`, `meta`, `add`, `inst` nhưng **không** hoán
vị token đỉnh. Với kiến trúc `peaks`, decoder không đọc `spec`, nên hạng tử này không tác động
gì. Đã vá để nó xáo đúng thứ decoder tiêu thụ. Đây là đòn trực tiếp nhất: nó phạt chính
`shuffled_loss < correct_loss + margin`, tức tối ưu thẳng vào đại lượng mà cổng đo.

### Vì sao margin loss không thể hoạt động: sập encoder là điểm dừng

`conditioning_margin_loss` phạt `relu(margin + CE(m_correct) − CE(m_shuffled))`. Khi encoder
đã sập, `m_correct = m_shuffled`, nên đạo hàm của **hiệu** theo tham số encoder bằng **0 tuyệt
đối**: sập encoder là một điểm dừng của hàm mục tiêu đó, gradient không thể thoát ra.

Đo được, epoch 3 của lần chạy `--condition-margin-weight 1.0`:

| | giá trị |
|---|---|
| Δ loss trên val (16 hoán vị) | **0,00014 ± 0,0007** |
| train_loss | 1,92 (CE ~0,88 + hình phạt ~1,0 chưa hề được trả) |

Δ không phân biệt được với 0 dù hình phạt trực tiếp là 1,0 nats. Cùng lý do với InfoNCE và
CE thuần: ba hàm mục tiêu, một điểm dừng.

### Bài học về dụng cụ đo

Chạy cổng ba lần trên **cùng một checkpoint** với các hoán vị khác nhau cho Δ = 0,00068 /
0,00048 / **0,00139** — chênh nhau 3 lần. Ở độ lớn này, một hoán vị duy nhất có độ nhiễu cùng
cỡ với hiệu ứng cần đo; "xu hướng tăng gấp đôi" qua epoch 1→2→3 là nhiễu, không phải tín hiệu.
Cổng nay lấy trung bình **16 hoán vị có seed** và báo cả độ lệch chuẩn.

### Hướng còn lại: đích tuyệt đối

Thoát khỏi điểm dừng cần một đích **tuyệt đối**, không phải hiệu của hai lần gọi giống nhau.
Vân tay Morgan là đích như vậy: nếu memory sập thành hằng số, loss vân tay đứng ở mức tệ nhất
và gradient vẫn khác 0. Đo trên một batch nhỏ: 1,7477 → 0,8630 trong 40 bước.

## Bảng tổng hợp: sáu can thiệp, một kết cục

Tất cả trên `artifacts/gen_train_cnn150k.parquet` (150.000 cặp phổ–cấu trúc, mỗi cấu trúc
đúng một phổ), ~7,5–8M tham số, BatchNorm-free transformer, BF16.

| lần chạy | biểu diễn đầu vào | hàm mục tiêu | Δloss khi xáo trộn | L1 token đầu | coverage trong miền |
|---|---|---|---|---|---|
| `gen_run_cov150k` | bin, Linear(2000→d) | CE | −0,00005 | 0,0017 | 0/100 |
| `gen_run_cnn150k` | bin, tích chập 125 token | CE | 0,0000 | 0,00486 | – |
| `gen_run_align150k` | token đỉnh | CE + InfoNCE | 0,00036 | 0,01647 | 0/200 |
| `gen_run_margin150k` | token đỉnh | CE + margin | 0,00014 ± 0,0007 | 0,01045 | – |
| `gen_run_fpskip150k` | token đỉnh + skip | CE + vân tay Morgan | −0,00028 ± 0,00058 | 0,01974 | 0/200 |

Ngưỡng cổng: Δ ≥ 0,20 nats. Không lần nào đạt, kể cả khi hình phạt trực tiếp là 1,0 nats
hoặc khi đích là một vector 2048 bit phân biệt được từng cấu trúc.

`fp_loss` của lần chạy cuối đứng yên ở 0,8558 → 0,8661 → 0,8600 qua 8 epoch: đích tuyệt đối
cũng không học được, vì memory **gộp bằng trung bình** trên ~83 đỉnh làm mất chính thông tin
cần dự đoán.

Coverage Class-3 proxy: **0/31 ở mọi lần chạy**. Lần cuối (`fpskip150k`, epoch 8, 200 mẫu mỗi
truy vấn): trong miền 0/200 với 4/200 truy vấn có công thức đúng và Tanimoto tốt nhất trung vị
0,2564; Class-3 0/31, 0/31 công thức đúng, Tanimoto 0,2360.

## Phép đo khép lại: memory chỉ là hàm của khối lượng

Hồi quy ridge trên memory gộp của checkpoint cuối (100 dòng học / 100 dòng kiểm trên val),
dự đoán vân tay Morgan của cấu trúc đích, đo soft Tanimoto trung vị:

| nguồn đại diện | soft Tanimoto |
|---|---|
| memory gộp từ **phổ thật** | 0,1244 |
| memory gộp từ **phổ xáo trộn** | 0,1204 |
| **chỉ `condition`** (khối lượng, không có phổ) | **0,1333** |

Phổ đóng góp **+0,004** Tanimoto. Chỉ riêng khối lượng đã đạt 0,1333 — *cao hơn* khi có phổ.
Kết luận không thể rõ hơn: encoder đã học đúng một việc là chép khối lượng vào memory; toàn
bộ phần phổ bị bỏ. Điều này cũng giải thích `fp_loss` đứng ở 0,86 — đầu vân tay chỉ chạm được
đúng mức cơ sở "khối lượng → cấu trúc".

Đây là lý do gốc của cả sáu thất bại, và nó không phải chuyện chọn hàm mục tiêu.

## Lưu ý về thước đo Tanimoto: va chạm vân tay trên chuỗi béo dài

`best_tanimoto` lớn nhất trong miền là **1,0000** nhưng `n_formula_match` của truy vấn đó là 0.
Kiểm tra tận tay: đáp án là C46H84O6, ứng viên giống nhất là C59H102O6 — chênh 13 carbon — mà
Morgan bán kính 2 vẫn cho Tanimoto 1,0. Chuỗi béo dài lặp cùng vài môi trường hoá học nên chỉ
bật vài bit giống nhau. InChIKey14 hai bên khác hoàn toàn.

Hai hệ quả:
1. Coverage = 0 là **đúng**, không phải lỗi so khớp; phép so dùng InChIKey14 chứ không dùng
   Tanimoto.
2. Đích vân tay của `--fp-weight` vừa bị **hai** khuyết điểm cộng lại: gộp bằng trung bình trên
   ~83 đỉnh, và đích Morgan bán kính 2 khó phân biệt với phần lớn phân tử chuỗi dài trong tập.
   Nếu thử lại hướng này, phải đổi cả phép gộp (attention pool) lẫn đích (vân tay có trọng số
   theo kích thước, hoặc chính công thức + đếm nguyên tố).

## Sửa lại điểm dừng: phụ thuộc vào ĐÍCH, không phải vào kiểu hàm

Lập luận "sập encoder là điểm dừng" đúng với InfoNCE và margin loss vì đích của chúng là một
**hàm của chính mô hình**: khi memory sập, hai vế của hiệu trùng nhau và đạo hàm bằng 0.

Nó **không** đúng khi mỗi cấu trúc có một vector **tham số học được riêng**. Khi đó bảng
embedding luôn có thể tách các cấu trúc ra, nên loss luôn còn đường giảm và phía phổ buộc phải
bám theo. Đo trên một batch 96 mẫu:

| hàm mục tiêu | loss sau 60 bước |
|---|---|
| InfoNCE với đích = trung bình embedding token | **4,5646** = log(96), kẹt suốt 6 epoch |
| InfoNCE với đích = bảng embedding theo cấu trúc | 5,50 → 4,21 → 2,20 → 0,43 → **0,10** |

Đây là dạng CLIP-style mà notebook công khai `arsenii228` dùng cho v2 (0,057 → 0,089 public).
Ý tưởng lấy từ đó; phần chẩn đoán vì sao bản trước của ta vô hiệu là của phiên này.

Cài đặt: `--struct-contrast-weight`, `--struct-dim` trong `scripts/train_gen_bf16.py`; bảng
embedding 126k × 256 ≈ 32M tham số.

## Kết quả quyết định: encoder học được, decoder vẫn không dùng

Lần chạy `gen_run_struct_v2`: InfoNCE với bảng embedding theo cấu trúc, lr riêng `3e-3` và
**tách khỏi weight decay** (bản đầu áp decay 0,01 lên cả bảng 126k hàng, kéo các hàng hiếm về
0 đúng lúc chúng cần giãn ra).

`struct_loss` (log(96) = 4,564):

| epoch | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| giá trị | 4,9318 | 4,5836 | 4,1457 | 3,8474 | **3,6057** |

Hàm mục tiêu **hoạt động đúng thiết kế**: memory phổ dần mang thông tin nhận dạng cấu trúc.

Cổng thì đi ngược chiều:

| epoch | Δloss khi xáo trộn đỉnh (16 hoán vị) | L1 phân phối token đầu |
|---|---|---|
| 1 | −0,00017 ± 0,00047 | 0,02104 |
| 2 | +0,00018 ± 0,00044 | 0,01232 |
| 4 | +0,00025 ± 0,00055 | **0,00834** |

Encoder càng mang nhiều thông tin cấu trúc thì decoder càng ít phụ thuộc vào phổ. **Hai thứ
tách rời nhau.** Đây là kết quả sắc nét nhất của cả phiên, vì can thiệp đã chạy đúng như thiết
kế mà kết cục vẫn không đổi:

> Nút thắt không phải là encoder thiếu thông tin, mà là **decoder không dùng** thông tin ấy.

Decoder tối ưu cross-entropy bằng phân phối SMILES vô điều kiện bất kể memory chứa gì; nó chỉ
cần memory không đổi để ổn định đầu ra, và một encoder càng giàu thông tin thì càng bị
cross-attention bỏ qua.

## MIST: mô hình huấn luyện sẵn, kết quả kém hơn

`coleygroup/MIST` (MIT, được host cho phép rõ ràng ở topic 757307) dự đoán **vân tay Morgan
4096 bit** từ phổ, không sinh SMILES. Chạy `mist_msg_noaug.ckpt` (MassSpecGym, 72M tham số) trên
31 ca proxy: 29 ca chạy được, 2 ca bị bỏ vì danh sách ion của MIST không có `[M+CH3COO]-`.

| | soft Tanimoto trung vị | hard Tanimoto trung vị | cao nhất |
|---|---|---|---|
| MIST (MassSpecGym) | **0,1224** | 0,1389 | 0,1440 |
| bộ tự huấn luyện của ta | 0,21–0,29 | – | – |
| oracle cần cho MRR 0,1326 | 1,0 | – | – |

Nguyên nhân đo được: đầu vào cốt lõi của MIST là **công thức con gán cho từng đỉnh**, và trên
phổ MassBank QTOF này chỉ **13,9/53 đỉnh** nhận được gán ở ngưỡng 20 ppm. MIST cần phổ nhiều
đỉnh kiểu MassSpecGym; proxy không phải loại đó.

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


## Classifier-free guidance: nhạy cảm nhưng KHÔNG liên quan

Sau khi xác định nút thắt là decoder, can thiệp tiếp theo nhắm thẳng vào nó: **bỏ điều kiện
ngẫu nhiên khi huấn luyện** (`--condition-dropout 0.15`) để mô hình có một nhánh vô điều kiện
thật, rồi lúc giải mã khuếch đại `logits_u + w·(logits_c − logits_u)`. Không có bước bỏ khi
huấn luyện thì lượt forward "vô điều kiện" nằm ngoài phân phối và không có gì để khuếch đại.

`scripts/probe_c3_cfg.py` là dụng cụ chặn trước, đo trên cùng một mẫu.

| | epoch 1 | epoch 2 |
|---|---|---|
| `\|logits_c − logits_u\|` bỏ tất cả điều kiện | 0,338 | 0,275 |
| `\|logits_c − logits_p\|` **chỉ bỏ đỉnh** | — | **0,136** (49,5% tổng gap) |
| L1 token đầu, cùng mẫu, bỏ tất cả | 0,0398 | 0,0488 |
| L1 token đầu, cùng mẫu, chỉ bỏ đỉnh | — | 0,0264 |
| L1 token đầu, hai mẫu khác nhau | 0,0356 | 0,0463 |
| CE có điều kiện | 1,0335 | 0,84816 |
| CE vô điều kiện | **1,0258** | **0,84526** |
| ΔCE khi bỏ đỉnh | — | +0,0008 |

Ba điều đo được, theo thứ tự quan trọng:

1. **Nhánh vô điều kiện có thật.** Gap 0,27–0,34 vượt xa ngưỡng 0,05. Các lần chạy trước không
   có gì để khuếch đại; nay có. Cơ chế bỏ điều kiện hoạt động đúng thiết kế.
2. **Phổ đóng góp một nửa tín hiệu đó** (0,136/0,275). Nên câu "decoder bỏ qua phổ" là **quá
   thô** — mô hình *phản ứng* với phổ rõ rệt.
3. **Nhưng phản ứng ấy không liên quan tới cấu trúc đúng.** ΔCE khi bỏ đỉnh chỉ +0,0008, và
   CE vô điều kiện vẫn *tốt hơn* CE có điều kiện ở cả hai epoch.

Quét hệ số guidance, CE teacher-forced, epoch 2:

| w | CE (full) | Δ | CE (chỉ phần phổ) | Δ |
|---|---|---|---|---|
| 1,00 | 0,84816 | 0 | 0,84816 | 0 |
| 1,50 | 0,85417 | +0,00601 | 0,84888 | +0,00071 |
| 2,00 | 0,86332 | +0,01515 | 0,85031 | +0,00214 |
| 3,00 | 0,89141 | +0,04324 | 0,85524 | +0,00708 |
| 5,00 | 0,99022 | +0,14206 | 0,87299 | +0,02483 |

Đơn điệu xấu đi ở **cả hai** biến thể, kể cả biến thể chỉ khuếch đại phần phổ. Kết luận: mô
hình **nhạy cảm với phổ nhưng độ nhạy đó trỏ sai hướng**; khuếch đại nó chỉ làm hại.

Điều kiện tiên quyết để CFG có nghĩa là `CE_có_điều_kiện < CE_vô_điều_kiện`. Hiện ngược lại,
nên hướng này chỉ đáng theo tiếp nếu điều kiện trở nên *có ích* theo epoch.

### Lỗi dụng cụ đã mắc và đã sửa

`load_dataset` dựng lại từ vựng trên khung dữ liệu được đọc; đọc một lát cắt 20.000 dòng cho
từ vựng khác với checkpoint, nên probe đầu tiên báo CE 9,45 trong khi cùng checkpoint ấy kiểm
định ở 1,05. Đã thêm tham số `stoi` để truyền từ vựng đã lưu. Các số đo nhánh không phụ thuộc
nhãn nên vẫn đúng; các số CE thì phải đo lại.

Và một lỗi vận hành: probe đầu tiên nạp đặc trưng đỉnh cho cả 150.000 dòng (~1,3 GB) chồng lên
tiến trình huấn luyện, đẩy RAM 15 GB về 0, làm treo instance hai giờ và giết một lượt huấn
luyện khác trên cùng máy. Nay `--limit` mặc định 20.000, cắt khung **trước** khi dựng đặc trưng.
