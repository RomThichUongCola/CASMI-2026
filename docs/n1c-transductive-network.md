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
