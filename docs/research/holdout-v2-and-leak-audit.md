# Holdout v2 và audit rò rỉ (2026-11-13/14)

## Vì sao

Ba nguồn công khai chỉ ra hai khuyết điểm có thể sửa của holdout 400 h0:

- **Yohann Roux** (thảo luận 756504): Class 1 thật là **chéo thiết bị** — không thư viện
  công khai nào chứa phổ timsTOF của natural product; mô phỏng ngây thơ (giữ phổ cùng
  thiết bị) dạy ranker **không tin** các khớp đúng.
- **Sophie** (758541): visible `test.parquet` trùng train 100%; phải có **đối chứng
  "đáp án vắng mặt"**; 35% truy vấn NP có đồng phân sai với cosine ≥ 0,7; với ~130 phân
  tử public, coi **±0,02 là nhiễu**.
- **Data card** (759109): `test.parquet` = 400 phân tử / 1.213 phổ / **chỉ timsTOF** /
  7 adduct; visible test là tập con của train (1.213/1.213 phổ trùng).

## Holdout v2 — đã dựng

`scripts/build_holdout_v2.py` → `holdout_v2/` (giữ nguyên tên tệp để notebook không phải sửa).

| | v1 | v2 |
|---|---|---|
| truy vấn | 1.341 phổ timsTOF | 1.307 |
| FULL / PART | 200 / 200 | 200 / 200 |
| thư viện giữ cho Class 1 | phổ **timsTOF** còn lại | **chỉ thiết bị khác**: Orbitrap 2.780, QTOF 495, LC-ESI-QTOF 219, qTof 91, LC-ESI-QFT 66 |
| tham chiếu/phân tử | — | min 2, trung vị 10, max 374 |

### Kết quả phản trực giác: chéo thiết bị KHÔNG khó hơn

`scripts/eval_holdout_v2_instrument.py`, 200 phân tử PART, `holdout_v2/instrument_gap.json`.
Phải sửa ba lần vì nhiễu, mỗi lần đổi kết quả:

| phép so | cùng thiết bị | chéo thiết bị | ghi chú |
|---|---|---|---|
| thô | 0,384 | 0,912 | nhiễu: 54 phân tử không còn tham chiếu trong A |
| cùng tập truy vấn (446) | 0,596 | 0,928 | nhiễu: A ~4 tham chiếu/phân tử, B ~27 |
| **cân bằng số tham chiếu (4/phân tử)** | **0,596** | **0,803** | |
| **so trực tiếp cùng phân tử** | cosine 0,4267 | cosine 0,5445 | chênh trung vị **+0,0614**, chéo mạnh hơn ở **54,7%** |

Kết luận: trên dữ liệu của ta, **khớp chéo thiết bị hơi mạnh hơn**, không yếu hơn. Con số
0,99/0,90 của Yohann là *entropy similarity* trên tập NP khác, không chuyển sang thang
binned cosine. Nên **v2 trung thực hơn nhưng không làm Class 1 khó hơn** — kết luận
"Class-1 đã đóng" vẫn đứng.

## Audit rò rỉ — `kaggle/ho-leak-audit`

Quét mọi cột khóa trong mọi dataset mount được (bỏ tệp >5 GB); 400 khóa **nhúng thẳng vào
code** vì dataset holdout cũ (`cngnguynhuuz/casmi26-holdout-h1`) trả **403** với tài khoản
hiện tại. Kết quả: `holdout_leak_audit.csv`, **32 tệp có khóa khớp**.

| tệp | khóa | pipeline đọc? |
|---|---|---|
| `natural-product-panel-benchmark/.../spectra_folds.parquet` | 2.698 | không |
| `natural-product-knowledge-table/.../training_observed_losses.parquet` | 2.698 | không |
| **`sanpier/casmi-spectrum-model-v1/.../spectrum_split_manifest.parquet`** | **2.659 (98,6% phổ)** | **có — model neural của pipeline** |
| `Enveda180_DreaMS_index.parquet` | 2.489 | không |
| `casmi26-v2-pool/train_structs.parquet` | **400/400** | có — bể ứng viên, đúng định nghĩa Class 2 |
| `pool_popularity.csv` | 397 | có |
| `casmi26-fold-safe-fpnet/split.parquet` | **86** | có |
| `samartalwar/...massbankharmonized/spectra.parquet` | **18** | có |

### Popularity prior vô can — đo được

| | toàn bể | holdout |
|---|---|---|
| `pop` p50 | 2,08 | **1,61** |
| `pop` p95 | 5,753 | 2,484 |
| `np_coconut` p50 | 1 | **0** |
| `np_lotus` p95 | 1 | 0 |

Percentile `pop` trung vị của holdout: **0,360** — prior **xếp thấp** chúng, không nâng.

### Kết luận của audit

Rò rỉ **không nằm ở bảng lọc được**, mà ở **model**: split của model phổ công khai phủ
98,6% phổ holdout, và FPNet phủ 86/400. `base_tail` xếp đáp án hạng 1 cho 199/200 FULL
không phải vì một CSV ưu ái chúng — bể ứng viên *hợp pháp* chứa đủ 400 cấu trúc (định
nghĩa Class 2), cấu trúc đúng giải thích phổ tốt, và model đã thấy chúng khi huấn luyện.

**Nên holdout 400 không sửa được bằng lọc prior.** Muốn honest phải huấn luyện lại model
và dựng lại bể loại 400 khóa — việc của nhiều ngày, và cần ~hàng chục GB dung lượng cache
(instance 3060 hiện chỉ còn 5,4 GB trống).

## Việc đã làm tiếp thay vào đó

`kaggle/fork-c2honest-487b` (ref 58347260): đo sạch luật honest mass prior trên nền 0,487
đã tái lập ba lần — không union rerank, không wheel RDKit thứ hai.
