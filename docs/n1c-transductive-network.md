# N-1c — mạng phân tử transductive trên tập test: đã đóng

## Nguồn gốc

`analyticaobscura/casmi-2026` (LB 0,488) = `guhongbin/casmi26-v589-alex0484-extlib` (0,484)
**cộng đúng một ô**, kiểm bằng hash từng ô: 31 ô của v589 còn nguyên, chỉ thêm ô N-1c.

Cơ chế: dựng mạng tương đồng phổ **giữa các truy vấn test với nhau** (không dùng thư viện
ngoài), rồi cộng điểm lân cận vào thứ hạng ứng viên:

- chỉ adduct `[M+H]+` / `[M-H]-`, cắt đỉnh dưới `precursor − 1,5`, làm tròn 0,01 Da,
  giữ 120 đỉnh mạnh nhất;
- cosine có dịch cửa sổ theo chênh precursor, cần `≥ 6` đỉnh khớp và `cos ≥ 0,6`;
- điểm lân cận của ứng viên = `Σ w⁴ · Σ(trọng số hạng 1–5 của hàng xóm · Tanimoto)`;
- thứ tự cuối = `z(−log hạng cũ) + λ · z(điểm lân cận)`, `λ = 0,25`.

## Phép đo bắt cặp

`scripts/eval_n1c_holdout.py` dựng lại đúng thuật toán, chạy trên **danh sách ứng viên thật**
của holdout 400 phân tử (`artifacts/holdout_runs/apexfull-ds-pub/submission.csv`) và phổ
truy vấn thật của holdout (`holdout/query_keys.csv` → `data/raw/train.parquet`, đọc theo
row group).

Mạng dựng được: **392 phân tử có phổ, 136 có hàng xóm, 120 cạnh** — so với lần chạy thật
của chính notebook đó (`with spectra 391, with neighbors 114, edges 109`), đây là bản dựng
lại trung thực.

| λ | MRR sau | Δ so với nền 0,805211 | đổi hạng 1 | tốt hơn / xấu đi |
|---|---|---|---|---|
| **0,25** (bản gốc) | 0,805385 | **+0,000174**, CI `[−0,000868, +0,001424]`, P(tốt hơn) 0,577 | **0** | 2 / 3 |
| 0,5 | 0,803001 | −0,002210 | 8 | 7 / 14 |
| 1,0 | 0,778305 | −0,026907 | 46 | 13 / **44** |

## Kết luận

**Ở λ = 0,25 cơ chế này không bao giờ chạm hạng 1** — 136 danh sách bị xáo nhưng 0 lần đổi
người đứng đầu, Δ = +0,0002 với khoảng tin cậy vắt qua 0. **Khi tăng λ đủ mạnh để nó chạm
hạng 1 thì nó thua nặng** (λ=1,0: 13 tốt hơn, 44 xấu đi, −0,027 MRR).

Nói cách khác: cấu hình an toàn của nó là cấu hình không làm gì; cấu hình có tác dụng thì
có hại. Đây là cùng một dạng kết luận với bộ chấm đồng phân và với kênh xếp lại đuôi —
mọi thứ chỉ chạm hạng 2–25 đều không chuyển được thành điểm.

**Không tiêu lượt nộp cho N-1c.** +0,004 trong so sánh chéo hai notebook công khai là
nhiễu, và phép đo bắt cặp giải thích tại sao: nó không đổi hạng 1.

## Đính chính 2026-11-15: LB trả lời NGƯỢC lại kết luận trên

Kết luận "không tiêu lượt nộp" ở trên **sai về mặt thực nghiệm**. Hai lượt nộp hôm nay:

| ref | nội dung | điểm |
|---|---|---|
| 58367696 | N-1c λ=0,25, **một ô duy nhất** trên nền 0,487 đã tái lập 4 lần | **0,488** |
| 58367806 | fork nguyên bản `analyticaobscura/casmi-2026` (v589 + v80 + N-1c) | **0,488** |

Nền 0,487 tái lập được bốn lần (58280382, 58294737, 58294980, 58347260) nên 0,488 là bước
thật chứ không phải nhiễu. +0,001 = 1/8 một lần lật hạng 1. Ensemble v80 đã đo là null trước
đó (58308437 = 0,487), nên nguồn là N-1c chứ không phải scorer.

Phép đo bắt cặp dự đoán đúng **chiều** (+0,0002) nhưng quá bi quan về độ lớn. Bài học: holdout
400 phân tử chỉ có 136 danh sách có hàng xóm, còn tập ẩn thì dày hơn — mật độ mạng là biến
số holdout không nắm được, đúng như mục "Giới hạn" bên dưới đã cảnh báo.

Hệ quả cho thiết kế: N-1c là cơ chế **đầu tiên** chỉ xáo hạng 2–25 mà vẫn chuyển được thành
điểm. Quy tắc cũ "mọi thứ chỉ chạm hạng 2–25 đều không chuyển được" cần đọc lại thành: nó
không chuyển được *qua holdout*, nhưng mạng transductive có cấu trúc phụ thuộc tập test nên
holdout không đại diện được cho nó.

## λ = 0,35: đường cong KHÔNG đơn điệu, đỉnh ở 0,35

Notebook công khai `mathleteutd/casmi26-0-492-network-rerank-learned-reranker` công bố quét λ
trên LB thật, năm điểm:

| `LAM` | 0 | 0,15 | 0,25 | **0,35** | 0,50 |
|---|---|---|---|---|---|
| public LB | 0,487 | 0,487 | 0,488 | **0,492** | 0,484 |

Nội suy tuyến tính từ hai điểm 0,25 và 0,50 — cách tôi đã dự đoán λ=0,35 ≈ 0,486 — là **sai**,
vì đường cong có đỉnh chứ không đơn điệu. Bài học: hai điểm không xác định được một đỉnh; khi
một tham số liên tục có cả phía "quá nhỏ thì vô hiệu" và phía "quá lớn thì hại", đỉnh nằm
giữa và phải đo, không suy ra được.

`λ = 0,35` là cấu hình tốt nhất đã biết trên LB.

## Giới hạn

Holdout là 400 phân tử lấy từ `train.parquet`, cùng miền với tập ẩn nhưng không phải tập ẩn;
mật độ mạng ở tập ẩn có thể khác. Tuy vậy, số cạnh dựng lại (120) khớp với lần chạy thật
của notebook (109) trên **cùng bộ 400 phân tử visible**, nên mật độ không phải nguồn sai lệch
lớn.

## 2026-11-16: mọi nhánh N-1c đã đo được đã được công bố; trần công khai lên 0,494

### Bảng 168 lượt nộp của `alexchilton`

`alexchilton/casmi26-0-492-what-moved-the-board-59-arms` công bố **toàn bộ** lịch sử nộp của
họ: 168 lượt có điểm, 59 nhánh một-nút, mỗi nhánh tính Δ so với nền của nhóm. Nhóm N-1c
(nền `analyticaobscura` 0,488, ref 58314720) đầy đủ là:

| ref | nút | điểm | Δ |
|---|---|---|---|
| 58380172 | `LAM` 0.25 → 0.35 | 0.492 | +0.004 |
| 58314813 | `LAM` 0.25 → 0.50 | 0.484 | −0.004 |
| 58314934 | `TAU` 0.6 → 0.5 | 0.488 | ±0.000 |

Cộng năm điểm của mathleteutd và hai lượt tái lập của ta, `LAM=0.35` giờ có **bốn tài khoản
độc lập** cùng ra 0,492. Đây là tham số duy nhất của cả dòng notebook này có bằng chứng dương
lặp lại được.

Bảng đó cũng cho một con số quyết định cách đọc mọi phép quét: trong 59 nhánh, chỉ **4 nhánh
tăng hơn +0,002**, 20 nhánh hoà, 33 nhánh giảm; mức tăng lớn nhất của cả 168 lượt là **+0,006**.

### Nhiễu giữa hai lần chạy cùng cấu hình là ±0,002

`rogersjohnson` ghi trong notebook nguồn: *"The same code can score about 0.002 apart from one
run to the next: the pipeline skips optional stages when its time guards trip, so the score
depends on the speed of the machine that reruns it."*

Hệ quả: hiệu ứng +0,004 của `LAM` chỉ gấp đôi nhiễu. Mọi phép quét `LAM` mịn hơn (0,30 / 0,375 /
0,40 / 0,425 / 0,45) **không thể phân biệt** được với nhau ở mức một phân tử; điểm số sẽ nhảy
giữa các giá trị lượng tử hoá của MRR một cách ngẫu nhiên. Đọc kết quả quét mịn phải theo quy
tắc: chỉ coi là bước thật khi vượt **+0,004** so với 0,492, tức ≥ 0,496.

### Trần công khai mới: `heliosli/casmi26-0-494-new-public-dataset` = 0,494

Chạy 2026-11-16 07:54 UTC, 106 vote. **Đây không phải dòng N-1c**: diff với nền 0,492 của ta
cho thấy nó **không có ô N-1c và không có APEX overlay**. Chuỗi của nó là busyaprime 0,477
(`casmi26-px-e1..e6, m1..m7, n2`, xem bảng trong notebook anh ta) cộng chồng overlay mới:
hợp ứng viên FRIGID+E1, cổng CV-JOINT, M5 phán xử đồng phân trong danh sách. Nó đọc sáu dataset
công khai của chính heliosli (`casmi26-rr-v3`, `casmi26-denovo-v3`, `casmi26-frigid-e1`,
`casmi26-joint-ranker`, `casmi26-pxv2-deploy`, `casmi26-rt-np`). Chạy đầy đủ mất hàng giờ
(bảng của anh ta dẫn 2 h 38 ph – 2 h 44 ph cho pipeline E007).

Đây là cơ hội duy nhất hiện có **không** nằm trong dải nhiễu: hai cơ chế chưa từng được cộng.
Hai kernel đã dựng, `scripts/build_helios_n1c.py`:

- `kaggle/submit-hel494` — bản sao nguyên văn (đối chứng chuyển tài khoản; tiền lệ mất
  0,002–0,010: heliosli 0,478 trên trang → 0,468 trên tài khoản rogersjohnson);
- `kaggle/submit-hel494-n1c` — nguyên văn cộng ô N-1c **đặt cuối cùng**, `LAM=0.35`, ô lấy
  đúng từ notebook đã cho 0,492 chứ không chép lại.

Vì sao đặt cuối: `heliosli` ghi `submission.csv` vào `ROOT` = `/kaggle/working`, và các overlay
của anh ta xếp lại trong nhóm cùng công thức. Đặt N-1c sau cùng nghĩa là nó xếp lại **thứ tự
cuối**, đúng như ô gốc làm với overlay APEX.

## 2026-11-16: đường cong LAM đã kẹp hai phía — đỉnh ở 0,35 là thật

Bốn lượt nộp trong ngày, trên đúng notebook đã cho 0,492, chỉ đổi một số trong
`_n1c(LAM=..., TAU=0.6)`:

| ref | `LAM` | public LB |
|---|---|---|
| 58424803 | 0.30 | 0.488 |
| — | 0.35 | **0.492** (ref 58377399, tái lập 2 tài khoản) |
| 58424763 | 0.40 | 0.490 |
| 58424961 | 0.45 | 0.486 |

Gộp với hai bộ đã công bố (mathleteutd 5 điểm, alexchilton 3 nhánh), đường cong đầy đủ:

| `LAM` | 0 | 0.15 | 0.25 | 0.30 | **0.35** | 0.40 | 0.45 | 0.50 |
|---|---|---|---|---|---|---|---|---|
| LB | 0.487 | 0.487 | 0.488 | 0.488 | **0.492** | 0.490 | 0.486 | 0.484 |

Hai kết luận đo được:

1. **Đỉnh ở 0,35 không phải nhiễu của một lần đo.** Nó cao hơn cả hai bên (0,30 và 0,40
   đều 0,488/0,490), và hai bên đều thấp hơn. Một điểm đơn lẻ không phân biệt được với
   nhiễu ±0,002, nhưng một đỉnh có hai sườn thì có.
2. **Không nên quét thêm `LAM`.** 0,30 và 0,40 chỉ kém 0,002–0,004 — đúng dải nhiễu — nên
   mọi điểm chen giữa (0,325 / 0,375 / 0,425) không thể vượt qua được sự không chắc chắn đó.
   Vùng đã đo no.

Sắc thái quan trọng: 0,488 → 0,492 chỉ là **nửa lần lật hạng 1 trên 124 phân tử công khai**.
Cả cơ chế N-1c đáng khoảng một phân tử. Nó là tham số duy nhất của dòng notebook này có
bằng chứng dương lặp lại, nhưng nó không phải là nơi còn điểm.

### Phép cộng `hel494` + N-1c: bị chặn ở tầng nộp (chưa đo được)

Ba lần thử nộp kernel dựng từ notebook của heliosli đều trả
`400 Bad Request` ở `CreateCodeSubmission`, không kèm thông điệp (CLI không in body,
`kaggle -W` cũng không):

| kernel | nội dung | kết quả |
|---|---|---|
| `casmi26-hel494` | 0,494 nguyên văn | 400 |
| `casmi26-hel494-n1c` | + N-1c `LAM=0.35` ở ô cuối | 400 |
| `casmi26-hel494-n1cp` | + N-1c ghim hạng 1 | 400 |

Ba giả thuyết đã **bị loại bằng thực nghiệm**, mỗi lần đều miễn phí vì 400 không tiêu lượt:

1. **Không phải tài khoản hay cú pháp.** Cùng lúc đó `casmi26-l4-lam375` nộp được bằng
   đúng `-v 1`. `-v 1` là đúng cho kernel mới (bài học 2026-11-13).
2. **Không phải pin Docker.** `casmi26-hel494-img` giữ nguyên mọi thứ, chỉ đổi
   `docker_image` sang pin của ta (`de153e…` thay `9a6bcf…`) và `is_private: true` → vẫn 400.
3. **Không phải thiếu `submission.csv`.** `casmi26-hel494-diag` thêm một ô cuối tự tạo
   `submission.csv` từ tệp tốt nhất còn lại nếu thiếu → vẫn 400.

Bằng chứng chuỗi chạy hết, nên không phải notebook hỏng: `execution_receipt.json`
(`mode=submission`, `processed_molecules=12`, đúng chế độ smoke của commit),
`cvjoint_overlay_audit.json` (400 phân tử, 76.894 ứng viên, 151 s).

Giả thuyết còn lại: **kích thước output**. Notebook copy dataset vào `/kaggle/working`
(`frigid-e1` một mình 1,6 GB; output có hàng nghìn tệp cache numba + cây antlr4), trong khi
kernel của ta chỉ vài trăm MB. `kaggle/submit-hel494-n1ct` là phép thử: ô N-1c rồi một ô
dọn sạch `/kaggle/working`, chỉ giữ `submission.csv`.

Bài học phương pháp: `kaggle kernels output --file-pattern` của CLI **chỉ nhìn thấy trang đầu
500 tệp**, nên "không tìm thấy tệp" từ lệnh đó không phải bằng chứng vắng mặt. Ba lần tôi
suýt kết luận sai từ chính lỗi này.
