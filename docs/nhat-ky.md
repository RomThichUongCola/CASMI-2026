# Nhật ký làm việc — đêm 16→17/10/2026

> # TÓM TẮT BUỔI SÁNG
>
> ## Việc lớn nhất: đã có thước đo đáng tin, và nó đã tự bắt lỗi
>
> Đêm nay không tối ưu điểm. Đêm nay dựng **thước đo** — vì đã đo được rằng bảng
> điểm không dùng được để thử nghiệm: **hiệu nhỏ nhất phát hiện được trên public LB
> là 7,6–11,6 điểm** (mục 1.3). Không có thước đo cục bộ thì mọi thí nghiệm sau này
> đều là đoán.
>
> Thước đo đó đã bắt **bốn lỗi của chính tôi**, trong đó một lỗi **đảo ngược một
> kết luận** (mục 5.1) và một lỗi khiến một kết quả "đẹp" hoá ra 77% là giả (mục 6).
> Đây là phần đáng tin nhất của cả đêm.
>
> ## Bốn kết luận có số, đều lặp lại và đều kiểm chéo được
>
> **1. Toàn bộ phần mất nằm ở XẾP HẠNG, không ở bể ứng viên.**
> Holdout đầu-cuối cho độ phủ **100% ở cả Class 1 lẫn Class 2**; đáp án không bao
> giờ tệ hơn hạng 4 (Class 1) hay hạng 8 (Class 2). MRR 0,8095 → trần 1,0 là mất
> hoàn toàn do thứ hạng. (mục 12)
>
> **2. Thất bại KHÔNG phải do nhầm đồng phân.** Khi trượt hạng 1, ứng viên đứng
> trên đáp án chỉ giống đáp án ở mức Tanimoto **0,435–0,489**, chỉ ~18% là đồng phân
> gần. Pipeline chọn hẳn một cấu trúc KHÁC. Kết quả này tái lập trên cả kênh cục bộ
> lẫn pipeline thật — hai thước đo độc lập, một kết luận. (mục 8, 12.2)
>
> **3. Giá trị của kênh thư viện do ĐỘ PHỦ quyết định — đường cong đơn điệu.**
> Độ phủ thư viện 91% → kênh thư viện đáng giá **0,0000**; 41% → +0,0133; 6% →
> +0,0414. Ngưỡng cổng tối ưu cũng trượt theo: 0,99 → 0,80 → 0,60. (mục 13)
>
> **4. VẶN HẰNG SỐ LÀ VÔ ÍCH — và biết được VÌ SAO.** Đã đo đầu-cuối trên holdout
> **bốn** tham số theo **bốn** hướng, tất cả đều null:
>
> | biến thể | hiệu | khoảng tin cậy 95% |
> |---|---|---|
> | `libtau099` (LIB_TAU 0,99) | −0,0027 | [−0,0069; +0,0004] |
> | `libtau080` (LIB_TAU 0,80) | +0,0006 | [−0,0031; +0,0044] |
> | `fraglam0` (tắt MetFrag-lite) | −0,0018 | [−0,0075; +0,0038] |
> | `psim8` (P_SIM 3→8) | −0,0000 | [−0,0069; +0,0066] |
>
> Cơ chế đã rõ: **`psim8` viết lại 97% số bài nộp mà chỉ làm 14/400 phân tử đổi hạng
> đáp án**; ba biến thể kia chỉ 4–8 phân tử. Thứ tự ở ĐỈNH danh sách rất bền trước
> các tham số này — chúng xáo phần đuôi. (mục 16, 19)
>
> **Đây là kết luận quan trọng nhất của đêm:** muốn cải thiện phải thêm một **tín
> hiệu mới** quyết định ai đứng đầu, không phải tinh chỉnh trọng số của tín hiệu
> đang có. Và tín hiệu mới đó đã được chỉ ra bằng chính phép đo: mô hình **phổ DỰ
> ĐOÁN** (ICEBERG/GLACIER), vì kênh lan truyền tương tự KHÔNG THỂ cho điểm cao một
> cấu trúc xa mọi hàng xóm phổ — mà đó đúng là hình dạng thất bại đo được.
>
> ## Con số nên nhớ
>
> | | giá trị |
> |---|---|
> | MRR holdout đầu-cuối | 0,8095 (CI 95% [0,782; 0,836]) — **cận trên lạc quan** |
> | Class 1 / Class 2 | 0,9071 / 0,7120 |
> | Độ phủ bể ứng viên | **1,000** cho cả hai lớp ⇒ nút thắt là xếp hạng |
> | Kênh tương tự, chỉ nó | 0,5433 (Class 1 0,8508, Class 2 0,7697) |
> | Độ phủ thư viện trong cửa sổ truy vấn của notebook | **~87%** |
> | Hiệu nhỏ nhất phát hiện được trên public LB | **7,6–11,6 điểm** |
>
> ## Cảnh báo bắt buộc
>
> **0,8095 KHÔNG phải dự báo điểm.** LB công khai là 0,441; khoảng cách 0,37 phần
> lớn là do mô hình học đã thấy các phân tử holdout trong lúc huấn luyện. Kiểm chéo
> ở mục 15 định lượng điều này: LB và các con số holdout **không nhất quán với nhau
> dưới bất kỳ tỉ lệ lớp hợp lý nào**. Holdout chỉ dùng để **SO SÁNH**, không để đọc
> mức kỳ vọng.
>
> ## Việc cần bạn quyết
>
> **Chưa nộp gì lên LB trong cả đêm**, và tôi khuyên tiếp tục như vậy cho tới khi có
> thay đổi kỳ vọng vượt ~8 điểm. Bốn biến thể đã chạy đều null nên không có gì đáng
> nộp — và đó là một kết quả tốt: nó tiết kiệm 4 lượt nộp và chỉ ra đúng chỗ dư địa.
>
> **Còn một lượt đang chạy:** `libtau200` (tắt hẳn cổng chặn, đổi 60/400 phân tử),
> khởi động 05:37, xong khoảng 08:20. Bộ theo dõi đã đặt, kết quả sẽ tự tải và tự
> chấm vào `artifacts/holdout_e2e_casmi26_libtau200_.csv`. Đây là phép kiểm mạnh
> nhất cho câu hỏi "cổng chặn có ích hay có hại". Hàng đợi đã dừng nên `alpha10`
> KHÔNG tự chạy sau 07:00. Đã dựng sẵn `scripts/build_submission_notebook.py` để dựng
> notebook nộp bài khi cần.
>
> **Đừng nộp kernel holdout** — nó thay `test.parquet` bằng tập tổng hợp của ta
> (mục 4).
>
> ## Hướng đáng đầu tư tiếp, theo thứ tự bằng chứng
>
> 1. **Mô hình xuôi (ICEBERG/GLACIER) cho Class 2.** Lập luận ở mục 12.3: kênh lan
>    truyền tương tự **không thể** cho điểm cao một cấu trúc xa mọi hàng xóm, mà đó
>    đúng là hình dạng thất bại đo được. Notebook đang dùng dè dặt (`BASE_ICE=False`,
>    `CELL19_ICE=False`).
> 2. **Đừng đụng `N_ANALOG`** (k=20/50/200 như nhau) và **đừng đụng `LIB_TAU`**
>    (đã đo là null). `SIM_POWER = 3` là thứ làm kênh tương tự mạnh — giữ nó.
> 3. **Đừng tối ưu theo phản hồi LB.** 5 lượt nộp/ngày gần như vô dụng để thử nghiệm.


Khung thời gian: 19:50 16/10 → 07:00 17/10 (giờ Việt Nam). Quota GPU Kaggle còn
20,5h, reset lúc 07:00. Người dùng cho phép chạy 2–3 notebook song song và yêu cầu
áp dụng các phương pháp validation (OOF, ...), ghi lại mọi việc vào sổ này.

Mục tiêu đêm nay, theo thứ tự ưu tiên:

1. **Dựng được thước đo đáng tin.** Điểm LB có trần nhiễu ~3 điểm (xem mục 1.3),
   nên mọi cải tiến nhỏ hơn thế là vô hình trên LB. Không có thước đo cục bộ tử tế
   thì mọi thí nghiệm sau này đều là đoán.
2. **Đo lại các kênh xếp hạng trên thước đo đó**, tách theo lớp phân tử.
3. **Kiểm định đầu-cuối toàn pipeline** bằng một holdout dựng từ train, chạy trong
   notebook thật, chấm bằng đáp án biết trước.
4. Chỉ nộp LB khi thay đổi được dự đoán vượt trần nhiễu.

Quy ước ghi chép: mỗi mục có **thời điểm**, **việc đã làm**, **số đo**, **kết luận**,
**việc tiếp theo**. Số đo nào là giả định thì ghi rõ là giả định.

---

## 0. Trạng thái xuất phát

- Notebook `cngnguynhuuz/casmi26-v7c-e006-fraggap` (private, T4, internet tắt, 14
  dataset cộng đồng), LB công khai **0,441**, nộp 13/10.
- Bản port của notebook công khai E006 của canqiang, ghép nhiều đóng góp công khai.
- Harness cục bộ ba lớp đã có (`src/casmi/harness.py`), chạy cosine/analog.
- `test.parquet` là placeholder sinh từ train (đã kiểm chứng byte-level).

---

## 1. Đo đạc trong ngày 16/10 (trước đêm nay)

### 1.1 Dữ liệu cuộc thi

Slug đúng: `enveda-CASMI26-molecule-id-mass-spectra`. Tải mới và đối chiếu md5 với
`data/raw/`: khớp tuyệt đối cả ba tệp. Dữ liệu không đổi từ 15/9 → không cần cập nhật.

### 1.2 Quy tắc chọn truy vấn của ban tổ chức

Truy nguyên 1.213 phổ placeholder về dòng gốc trong train bằng khóa ghép
`precursor_mz + adduct + ionization_mode + base_peak_intensity + num_peaks`:
khớp **1.213/1.213**, cả 400 phân tử đều thuộc `enveda-180`/timsTOF.

| đại lượng | đo được |
|---|---|
| phổ của 400 phân tử đó trong train | 2.536 |
| placeholder giữ lại | 1.213 (47,8%) |
| số phổ mỗi phân tử: train → giữ | trung vị 6 → 3 (p90 11 → 5, trần 9) |
| khối lượng trung hòa | [246,10; 439,10], cận dưới trùng ở cả [M+H]+ và [M-H]- |

**Phổ được giữ giàu đỉnh hơn hẳn phổ bị bỏ**, so trong nội bộ từng phân tử:
trung vị số đỉnh 230 so với 66 (KS = 0,349); cường độ đỉnh mạnh nhất 4,7e5 so với
9,9e4. Trong 294 phân tử có cả hai nhóm, 214 phân tử có nhóm giữ nhiều đỉnh hơn,
80 phân tử ngược lại, 0 hòa — chênh trung vị 96 đỉnh.

**Cơ chế chọn** (hiệu chỉnh bằng mô phỏng trên đúng 400 phân tử đó, giữ nguyên số
phổ mỗi phân tử, chỉ mô phỏng *việc chọn phổ nào*):

| quy tắc | med đỉnh giữ | med đỉnh bỏ | KS | thứ hạng trung bình của phổ được giữ |
|---|---|---|---|---|
| **quan sát được** | **230** | **66** | **0,349** | **3,34** |
| ngẫu nhiên | 173 | 105 | 0,132 | 4,18 |
| top-k theo số đỉnh | 288 | 50 | 0,521 | 1,93 |
| gia trọng số đỉnh^0,5 | 220 | 75 | 0,293 | 3,42 |
| **gia trọng số đỉnh^0,75** | **235** | **65** | **0,349** | **3,12** |
| gia trọng số đỉnh^1,0 | 250 | 61 | 0,394 | 2,89 |

Kết luận: chọn phổ **không phải ngẫu nhiên, cũng không phải lấy top-k**, mà là
lấy mẫu không hoàn lại với xác suất tỉ lệ **số đỉnh^≈0,75**. Đây là mô hình khớp
cả bốn thống kê; cơ chế thật có thể khác nhưng phân phối đầu ra thì khớp.

Hệ quả cho harness: **truy vấn giàu đỉnh hơn thư viện tham chiếu một cách hệ
thống**, và mô phỏng phải tái tạo điều đó, nếu không ta đo một bài toán dễ hơn.

### 1.3 Trần nhiễu của bảng điểm

Cỡ tập ẩn ≈ cỡ tệp placeholder (mô tả chính thức: *"approximately the same size"*)
⇒ **~1.213 phổ / 400 phân tử**. Đo từ `artifacts/ranks_class1.csv` (400 phân tử,
độ lệch chuẩn của RR = 0,297):

| tỉ lệ lớp 1/2/3 | MRR | SE ở n=400 | SE ở n=120 (nếu public 30%) |
|---|---|---|---|
| 100/0/0 | 0,843 | 1,48 đ | 2,71 đ |
| 70/30/0 | 0,797 | 1,61 đ | 2,94 đ |
| 50/30/20 | 0,628 | 2,14 đ | 3,92 đ |
| 30/30/40 | 0,460 | 2,28 đ | 4,16 đ |

Kết luận: **chênh lệch LB dưới ~3 điểm không phân biệt được với nhiễu**.

Đẩy xa hơn: nếu muốn DÙNG bảng điểm để so hai bài nộp (hai mẫu, α = 0,05, lực 0,8),
hiệu nhỏ nhất phát hiện được là ≈ 2,8 × SE:

| phạm vi | kịch bản lớp nhẹ | kịch bản lớp nặng |
|---|---|---|
| public 30% (n=120) | **7,6 điểm** | **11,6 điểm** |
| private 70% (n=280) | 5,0 điểm | 7,6 điểm |
| toàn bộ n=400 | 4,1 điểm | 6,4 điểm |

Hệ quả chiến lược, và đây là điều quan trọng nhất rút ra trong ngày:

**5 lượt nộp mỗi ngày gần như không dùng được để thử nghiệm.** Muốn thấy khác biệt
trên public LB thì thay đổi phải cỡ 8–12 điểm. Nghĩa là mọi quyết định về tầng
xếp hạng phải dựa vào thước đo cục bộ, và bài nộp chỉ dùng để xác nhận những thay
đổi LỚN (ví dụ sửa kênh Class 2, kỳ vọng ~+16 điểm ở kịch bản 40/35/25 — vượt
ngưỡng).

### 1.4 Adversarial validation

| thực nghiệm | AUC | đặc trưng dẫn đầu |
|---|---|---|
| timsTOF vs máy khác trong train (bỏ `instrument_type`) | 1,000 | `ingest_lib` +0,49 |
| test vs train ngẫu nhiên | 0,871 | `instrument_type` +0,30 |
| test vs train ngẫu nhiên (bỏ `instrument_type`) | 0,871 | `log_base_peak_intensity` +0,17 |
| test vs train timsTOF (mọi dải khối lượng) | 0,696 | `precursor_mz` +0,18 |
| test vs train timsTOF trong cửa sổ khối lượng | 0,586 | `precursor_mz` +0,05 |

- `instrument_type == "timsTOF"` ⟺ `ingest_lib ∈ {enveda-180, enveda-np-examples}`
  khít từng dòng (1.154.969 = 1.153.785 + 1.184). Hai cột là **cùng một biến**;
  dùng cả hai làm đặc trưng là đếm trùng.
- Bỏ nhãn máy đo **không** gỡ được tín hiệu miền (0,8713 → 0,8709): cường độ tuyệt
  đối và m/z vẫn đóng dấu thiết bị.
- Phần dư của AV-5/AV-6 (0,586/0,605 thay vì 0,5) giải thích được bằng việc chọn
  phổ theo chất lượng ở mục 1.2.

### 1.5 Hình dạng miền truy vấn

Truy vấn của tập ẩn (suy từ quy tắc trên): timsTOF, khối lượng trung hòa
~250–440, ~3 phổ mỗi phân tử, phổ giàu đỉnh (trung vị 230 đỉnh so với 140 của nền
timsTOF). Hệ quả trực tiếp: **trần `PEAK_CAP = 200` cắt vào phía truy vấn nhiều
hơn** — 55,3% phổ placeholder vượt 200 đỉnh, so với 40,2% nền timsTOF.

---

## 2. Việc của đêm nay

### 2.1 Bản đồ notebook — xong

Bốn agent đọc song song 34 ô (đã tách ra `artifacts/nb_cells/`). Kết quả quyết định
cách làm holdout:

- `train.parquet` chỉ được đọc ở **đúng hai chỗ**: ô 16 (engine 1,
  `build_spec_cache(COMP/train.parquet, 'work')`) và ô 12 (engine 2, nhận đường dẫn
  qua argv từ `COMP`). **Cả hai đều đi qua biến `COMP`** ⇒ chỉ cần ghi bộ đôi tệp
  đã sửa vào một thư mục ghi được rồi trỏ `COMP` sang đó.
- Engine 2 **không lọc gì cả**: mọi dòng train thành một phổ thư viện.
- Bể ứng viên của engine 1 đến từ dataset đóng gói sẵn (`pool_meta.parquet`), không
  dựng lại từ train lúc chạy.
- **Không engine nào loại phân tử truy vấn khỏi thư viện.** Trên placeholder, mọi
  truy vấn tự khớp chính mình.
- Trần đỉnh thật là `MAX_PEAKS = 256` trong `pv._clean`, dùng chung cho thư viện và
  truy vấn.
- Ô 08 chạy preflight **trước** ô 10 và ghi lại `input_ids`; ô 30 hậu kiểm so
  `set(te.molecule_id)` với `E004_PREFLIGHT['input_ids']`. Nên ô holdout phải
  **tính lại** `E004_PREFLIGHT` theo `COMP` mới, nếu không notebook chết ở hậu kiểm
  sau vài giờ chạy.

### 2.2 Thước đo mới: `src/casmi/validation.py` — xong

Ba thứ harness cũ thiếu:

1. **Đúng hình dạng miền truy vấn.** `build_test_shaped` dùng cửa sổ khối lượng
   trung hòa [246; 439,5], độ phủ mỗi phân tử lấy từ phân phối đo được (trung vị
   0,80), chọn phổ có trọng số nhẹ theo số đỉnh (α = 0,25).
2. **Khoảng tin cậy bootstrap** theo phân tử, cho MRR tổng và từng lớp.
3. **So sánh bắt cặp** (`paired`): cùng một tập resample cho cả hai biến thể. Đây là
   công cụ then chốt — so hai khoảng tin cậy biên với nhau là sai và kém nhạy hơn
   nhiều lần.

### 2.3 Sửa một kết luận sai của chính mình

Phép so "phổ được giữ so với phổ bị bỏ" ở mục 1.2 ban đầu cho KS = 0,349 và kết
luận ban tổ chức chọn phổ theo chất lượng. **Sai.** Phép so đó gộp cả phổ NGOÀI
miền (máy khác, ngoài cửa sổ khối lượng) vào nhóm "bị bỏ" — nhóm đó rất thưa đỉnh
(trung vị 34) và không bao giờ có thể là truy vấn. Tính đúng trong miền:

| | số đỉnh trung vị | KS giữ-vs-bỏ |
|---|---|---|
| giữ (1.213 phổ) | 230 | |
| bỏ (605 phổ) | 182 | **0,098** |
| bỏ, kể cả ngoài miền (bản sai) | 66 | 0,349 |

Và **0 phổ được giữ nằm ngoài miền** ⇒ truy vấn = đúng tập phổ timsTOF trong cửa
sổ khối lượng. Kéo theo: cảnh báo về trần 200 đỉnh cũng nhẹ đi nhiều — nền đúng là
52,4% chứ không phải 40,2% (đã sửa trong memory).

### 2.4 Một lỗi trong chính thước đo mới, đã sửa

`build_test_shaped` bản đầu khởi tạo `ref_mask = ~is_chosen` (loại cả phân tử) rồi
với Class 1 ghi `ref_mask[q] = False` — vô tác dụng, vì `q` vốn đã False. Hậu quả:
**mọi phân tử thành Class 2**, kênh cosine trả 0 cho toàn bộ. Phát hiện nhờ tự kiểm
`coverage = 0,000` của `cos_only` trên mẫu thử. Đã sửa thành
`ref_mask[np.setdiff1d(rows, q)] = True` (`src/casmi/validation.py:135`).

Bài học ghi lại: chỉ vì một chỉ số trông "hợp lý" không có nghĩa nó đúng — `cos_only`
trả đúng 0,0000 ở mọi phân tử là dấu hiệu phải soi, không phải kết quả.

### 2.5 Holdout đầu-cuối — đã dựng, chưa chạy được

`scripts/build_holdout.py` dựng 400 phân tử: **200 FULL** (bỏ mọi dòng khỏi train ⇒
cấu trúc còn trong COCONUT/ChEBI/PubChem nhưng hết phổ tham chiếu = **Class 2**) và
**200 PART** (chỉ bỏ phổ truy vấn = **Class 1**). Tổng 1.341 phổ truy vấn, 2.092
dòng bị bỏ. Khóa ghép dạng chuỗi dựng bằng `repr(float64)` nên khớp chính xác; đã
kiểm chứng 1.341/1.341 khóa tìm thấy.

`scripts/build_holdout_notebook.py` thay **đúng một ô** (ô 10, công tắc SMOKE) của
notebook E006 và ghi ra `kaggle/holdout/`. Ô mới: ghi `train.parquet` đã lọc,
`test.parquet` tổng hợp đúng lược đồ, `sample_submission.csv` khớp (ô 08 và ô 28
đều assert tập molecule_id), rồi tính lại `E004_PREFLIGHT` và đặt `IS_RERUN = True`.

**Đã gỡ chặn.** Người dùng cho phép, đã thêm `Bash(kaggle kernels push:*)` và
`Bash(kaggle kernels output:*)` vào `.claude/settings.local.json`.

Nhưng lần đẩy đầu trả **409 Conflict**, và thông báo lỗi không nói lý do. Tìm ra
bằng cách thử từng khả năng: thủ phạm là **hai khóa trong `kernel-metadata.json`
copy từ notebook gốc**:

- `docker_image` — trỏ tới ảnh BYOD riêng tư của tác giả
  (`gcr.io/kaggle-private-byod/python@sha256:…`). Không dùng được cho kernel mới.
- `machine_shape` — `NvidiaTeslaT4`. **Bỏ `docker_image` vẫn 409**; bỏ nốt
  `machine_shape` thì đẩy được.

Hệ quả: qua CLI **không đặt được GPU T4**, mà ô 08 của notebook gốc lại assert
đúng chữ "T4". Đã nới assert đó thành chỉ ghi lại tên GPU — nó là rào kiểm nguồn
gốc chứ không phải logic, và pipeline chỉ cần một GPU CUDA đủ VRAM (T4 và P100
đều 16 GB).

Ghi lại để lần sau không mất thời gian: **`machine_shape` mới là thủ phạm duy nhất**
— đã thử bỏ riêng `docker_image` (vẫn 409) rồi bỏ riêng `machine_shape` (đẩy được).
Vậy vẫn GIỮ được `docker_image`, tức là giữ được ảnh Python 3.12 ghim sẵn của bản gốc.

### 2.13 Môi trường Kaggle thật — đo bằng notebook thăm dò

`kaggle/probe/` là một notebook 20 dòng chạy trước để không phải đoán. Kết quả:

| | giá trị |
|---|---|
| Python (ảnh mặc định) | **3.13.15** |
| Python (ảnh ghim của bản gốc) | 3.12 |
| GPU | **Tesla T4, 15360 MiB** (×2) |
| torch | 2.11.0+cu128, CUDA khả dụng |
| Dataset holdout | thấy đủ 3 tệp |
| Mọi dataset engine | thấy đủ đường dẫn |

Hai điều đáng giá:

1. **Bỏ `machine_shape` không đổi GPU.** Vẫn là T4. Nên assert `'T4'` ở ô 08 của
   bản gốc *sẽ đạt* — việc nới nó chỉ là phòng thủ, không bắt buộc. Notebook vì
   thế chạy trên **ảnh ghim Python 3.12 của bản gốc**, không phải Python 3.13 của
   ảnh mặc định. Đây là điều quan trọng: bánh xe RDKit mô phỏng 2025.3.6 trong
   `casmi26-iceberg` đóng gói cho cp312, không có bản cp313.
2. Bánh xe RDKit chính thức thì có đủ cp310–cp313, nên kể cả ảnh mặc định cũng
   không chết ở đó — nhưng bộ mô phỏng thì chết. Giữ ảnh ghim là đúng.

### 2.14 Lượt đo holdout đầu-cuối — đang chạy

Kernel `cngnguynhuuz/casmi26-ho-probe3` (tên "probe3" là do quá trình dò lỗi 409;
nội dung chính là notebook holdout đầy đủ, ảnh Python 3.12, không `machine_shape`).
`scripts/watch_kernel.sh` tự chờ, tải output, và chấm `submission.csv` bằng
`holdout/truth.csv` khi xong.

Sau khi chạy xong: `kaggle kernels output cngnguynhuuz/casmi26-holdout-h1 -p /tmp/ho`,
rồi `scripts/score_holdout.py` (chưa viết) chấm `submission.csv` với `holdout/truth.csv`.

### 2.6 Việc chạy được ngay không cần Kaggle

Chấm điểm kênh quy mô đầy đủ (400 phân tử × 2 seed) và quét chính sách trộn có
khoảng tin cậy bắt cặp; cùng một cổng chặn **học được, kiểm định ngoài mẫu** theo
phân tử (`scripts/eval_oof_gate.py`), kèm đối chứng "một trọng số W cố định nhưng
được chọn ngoài mẫu" — nếu đối chứng này đã bằng cổng học được thì tính thích nghi
không mang lại gì.

### 2.7 Bộ tự kiểm thước đo — và hai lỗi nó bắt được

`scripts/validate_harness.py` kiểm ba nhóm: rò rỉ trực tiếp (K1), đối chứng hoán vị
nhãn (K2), nhất quán của lớp (K3). Lần chạy đầu **hỏng hai phép**, cả hai đều là lỗi
thật:

- **K1c — Class 1 thiếu phổ tham chiếu: 136/218 phân tử.** Độ phủ quan sát được có
  46% phân tử giữ HẾT phổ trong miền; nếu lấy hết làm truy vấn thì không còn phổ
  tham chiếu nào, và phân tử đó thành Class 2 chứ không phải Class 1. Sửa: với
  Class 1 chặn `kq <= len(rows) - 1`.
- **K3a — Class 3 có mặt trong CSDL ứng viên: 230/230.** Đây là *hợp đồng* chứ
  không phải lỗi: `StructureIndex.from_meta` cố ý chứa mọi cấu trúc, bên chấm điểm
  phải tự trừ `hidden_keys`. Phép kiểm đã sai chứ không phải mã sai — đã viết lại
  để kiểm đúng hợp đồng, và ghi hợp đồng đó vào docstring của `Domain`.

Sau khi sửa, cả bảy phép kiểm đều đạt:

```
MRR thật (kênh cosine)      : 0.2835
MRR sau khi hoán vị nhãn     : 0.0033
```

Hoán vị nhãn kéo MRR về 0,0033 — đúng mức ngẫu nhiên. Đây là bằng chứng mạnh nhất
rằng harness không để lộ đáp án.

**Bài học ghi lại:** cả ba lỗi trong đêm nay (Class 1 không được giữ tham chiếu ở
mục 2.4, K1c, và phép so sai nền ở mục 2.3) đều thuộc loại "chỉ số trông hợp lý".
Không có bộ tự kiểm thì cả ba đã đi thẳng vào kết luận.

### 2.8 Bản đồ tầng fusion của notebook

Sáu kênh sinh danh sách: engine 1 (BASE, ranker LightGBM 4 booster + hậu xếp hạng
popularity `POOLPOP_MU=0.15`), engine 2 (BIO+AFIX, trộn nội bộ `w_pv=0.88`,
`N_ANALOG=200`), kênh PubChem (`POP_LAM=0.25`), ICEBERG, GLACIER, MetFrag-lite.

**Kênh thư viện phổ KHÔNG phải số hạng xếp hạng, chỉ là cổng chặn nhị phân**
`lib_max >= LIB_TAU = 0.9` (ô 23). Cổng này còn quyết định có đưa danh sách PubChem
vào ICEBERG hay không (ô 21).

Hai lượt RRF cùng công thức `1,0/(KRR+r_chính) + ALPHA/(KRR+r_engine2)`,
`KRR=3,0`, `ALPHA=0,6`: `fuse2` (ô 25) và `metric_fusion` (ô 29/33). Người ghi
`submission.csv` cuối cùng là overlay ô 33 (`metric_fusion(window=40)` + hậu xếp
hạng cùng công thức + `safe_extend`).

Thay đổi cục bộ duy nhất của ta là nhánh FRAG_GAP (MetFrag-lite λ=0,5, ô 33 dòng 93).
Mọi hằng số khác là di sản của bản port công khai, phần lớn đã được tinh chỉnh ở
thượng nguồn (nhãn v17/v19/v29/v4n/b417/b421).

Điểm chưa rõ, ghi lại để không quên:
- `lib_max` được tính trong engine ngoài (`casmi26-v4b-models`), không đọc được
  công thức, nên **không biết thang của nó** — vá mù `LIB_TAU` là rủi ro.
- Chưa rõ lượt RRF nào thực sự quyết định bài nộp được chấm.
- `BASE_ICE=False` và `CELL19_ICE=False`; ghi chú thượng nguồn nói b420 (bật cả
  hai) được 0,402 còn b416 (chỉ GLACIER) được 0,417 — tức ICE bị triệt có chủ ý.

### 2.9 Chuẩn bị sẵn cho biến thể

`scripts/build_variant_notebook.py` vá vài hằng số vào notebook holdout và kiểm mỗi
bản vá khớp **đúng một lần** — vá trượt im lặng là cách chắc nhất để đốt một lượt
GPU mà không biết. Vì holdout là tất định, hai lần chạy cho một phép so **bắt cặp
theo phân tử**, tức phát hiện được thay đổi nhỏ — điều bảng điểm LB không làm được.
Đã dựng thử `kaggle/var-alpha10/` (ALPHA 0,6 → 1,0) để kiểm cơ chế.

### 2.10 Hạn chế của holdout — phải nói rõ trước khi ai đó đọc số

**Mô hình học đã thấy phân tử holdout trong lúc huấn luyện.** FPNet, ranker LightGBM
và các mô hình mô phỏng đều được huấn luyện trên train — mà holdout lấy từ chính
train. Việc bỏ phổ của phân tử khỏi THƯ VIỆN chặn được kênh tra cứu, nhưng không
chặn được đường rò qua trọng số mô hình.

Hệ quả, và đây là điều quan trọng nhất:

- **Con số tuyệt đối là cận trên lạc quan**, không phải ước lượng không thiên lệch
  cho tập ẩn. Phân tử thật của tập ẩn không nằm trong train nên mô hình chưa thấy.
- **Phép so sánh thì vẫn hợp lệ.** Hai biến thể chịu cùng một thiên lệch, nên hiệu
  của chúng vẫn đo được — và đó mới là thứ holdout dùng để làm.

Đối chứng sẽ chạy khi có kết quả: tương quan giữa MRR của một phân tử và số phổ của
nó trong train. Nếu tương quan mạnh thì đó là bằng chứng ghi nhớ, và cận trên càng
xa sự thật.

Một hạn chế nữa đã kiểm được bằng bản đồ notebook và hoá ra **không** nghiêm trọng:
các dataset đóng gói sẵn (`casmi26-v2-pool`, `casmi26-pubchem-tier`,
`prvsiyan/casmi26-ranker-features`…) có dựng từ train, nhưng theo bản đồ thì chúng
chỉ cấp **cấu trúc** (bể ứng viên), còn **thư viện phổ của cả hai engine đều dựng
từ `train.parquet` lúc chạy** (`build_spec_cache` ở ô 16, `load_library` ở ô 12).
Nghĩa là bỏ dòng khỏi `train.parquet` thực sự rút được phổ khỏi thư viện — không có
đường rò phổ nào khác. Với nhóm FULL, cấu trúc vẫn còn trong bể: đúng chủ ý, vì
Class 2 được định nghĩa là cấu trúc có trong CSDL công khai.

Vậy đường rò duy nhất còn lại là **trọng số mô hình học**, như đã nói ở trên.

### 2.11 Việc cần người dùng quyết

`kaggle kernels push` bị bộ kiểm duyệt tự động của phiên từ chối, lý do
"Create Public Surface". Dataset holdout đã tải lên được (private). Notebook đã
dựng xong, hợp lệ cú pháp, có đủ mọi mảnh. Lệnh cần chạy:

```
kaggle kernels push -p kaggle/holdout/           # đo đầu-cuối, ~2-4h
kaggle kernels output cngnguynhuuz/casmi26-holdout-h1 -p /tmp/ho
uv run python scripts/score_holdout.py --sub /tmp/ho/submission.csv
```

Sau đó biến thể, dùng CÙNG holdout nên so được bắt cặp:

```
uv run python scripts/build_variant_notebook.py --name alpha10 \
    --set '25|ALPHA, KRR = 0.6, 3.0|ALPHA, KRR = 1.0, 3.0'
kaggle kernels push -p kaggle/var-alpha10/
```

### 2.12 Chương trình đo cục bộ (đang chạy)

`scripts/score_channels.py` chấm hai kênh (cosine thư viện, lan truyền tương tự) trên
miền 400 phân tử, hai seed, và **lưu dư nguyên liệu**: fingerprint của ứng viên, của
200 hàng xóm đầu, và độ giống phổ của từng hàng xóm. Nhờ lưu dư mà ba phép quét sau
chạy offline trong vài giây thay vì chấm lại ~35 phút mỗi cấu hình:

| script | quét gì | vì sao |
|---|---|---|
| `eval_policies.py` | ~40 chính sách trộn (RRF, cổng cứng, cổng mềm, oracle) | tìm dạng trộn tốt nhất, có khoảng tin cậy bắt cặp |
| `eval_neighbors.py` | số hàng xóm k ∈ {1…200}, KRR, và **trọng số theo độ giống phổ** | notebook dùng `N_ANALOG = 200`, bản công khai 80 — chưa ai kiểm |
| `eval_oof_gate.py` | cổng chặn học được, kiểm định ngoài mẫu theo phân tử | trả lời "học cổng có hơn ngưỡng cứng không" |

Hai lưu ý về cách đọc:
- `ana` lưu trong pickle giờ tính với **k = 200**, không phải 50 như harness cũ, nên
  đừng so trực tiếp với các số trong memory (đo ở k = 50). `eval_neighbors.py` in ra
  cả dải k để so được.
- `oracle` trong bảng chính sách chính là **trần độ phủ**: nó luôn xếp đáp án lên
  hạng 1, nên MRR của nó = tỉ lệ phân tử mà đáp án có mặt trong bể ứng viên. Chênh
  lệch giữa oracle và chính sách thật chính là phần mất do XẾP HẠNG, tách khỏi phần
  mất do BỂ ỨNG VIÊN THIẾU.

## 3. Kết quả đo cục bộ (seed 0, 400 phân tử, mix 34/33/33)

### 3.1 Thước đo mới tái lập được kết quả cũ — và cho khoảng tin cậy

| chính sách | MRR | Class 1 | Class 2 | Class 3 |
|---|---|---|---|---|
| trần (xếp đáp án lên hạng 1) | 0,6700 | 1,0000 | 1,0000 | 0 |
| **chỉ lan truyền tương tự** | **0,4885** | 0,7668 | **0,6903** | 0 |
| cổng τ=0,99 | 0,4905 | 0,7727 | 0,6903 | 0 |
| cổng τ=0,95 | 0,4784 | 0,7741 | 0,6523 | 0 |
| **cổng τ=0,90** (ngưỡng notebook dùng) | **0,4729** | 0,7716 | 0,6379 | 0 |
| cổng τ=0,80 | 0,4780 | 0,8379 | 0,5851 | 0 |
| trộn RRF W=1,0 | 0,3525 | 0,8100 | **0,2338** | 0 |

Đối chiếu với ghi chép cũ (harness ba lớp cũ, 100 phân tử/lớp): Class 2 của kênh
tương tự 0,6892 so với **0,6903** ở đây; Class 2 khi trộn RRF 0,2234 so với
**0,2338**. Khớp gần như trùng khít — thước đo mới tái lập được kết quả cũ, và
giờ có khoảng tin cậy.

Class 1 thì thấp hơn ghi chép cũ (0,8995 → 0,7668). Nguyên nhân đã biết: harness
cũ giữ 50% phổ của phân tử làm tham chiếu, còn ở đây độ phủ truy vấn lấy theo
phân phối ĐO ĐƯỢC (trung vị 0,80), nên chỉ còn ~20% phổ làm tham chiếu. Bản mới
trung thành với phép đo hơn; nhưng vì thế đừng so số tuyệt đối giữa hai harness.

### 3.2 Ba kết luận có số

**(a) Bể ứng viên KHÔNG phải nút thắt — xếp hạng mới là.** Độ phủ bằng 0,6700,
đúng bằng tỉ lệ phân tử không thuộc Class 3. Nghĩa là **đáp án của Class 1 và
Class 2 có mặt trong bể ứng viên 100% số lần**. Khoảng cách từ 0,4885 lên trần
0,6700 là **+0,18 điểm mất hoàn toàn do xếp hạng**, không phải do thiếu ứng viên.
Đây là chỗ dư địa thật, và nó nằm ở tầng xếp hạng.

**(b) Trộn kênh thư viện vào luôn có hại, ở mọi ngưỡng cổng.** So bắt cặp với
"chỉ tương tự":

| cổng | hiệu | khoảng tin cậy 95% | p |
|---|---|---|---|
| τ=0,99 | **+0,0020** | [0,0000; 0,0060] | 0,62 |
| τ=0,95 | −0,0101 | [−0,0190; −0,0013] | 0,012 |
| τ=0,90 | −0,0156 | [−0,0259; −0,0055] | **0,0015** |
| τ=0,80 | −0,0105 | [−0,0310; +0,0104] | 0,17 |

Cơ chế lộ ra khi nhìn theo lớp: cổng **đánh đổi Class 1 lấy Class 2**. Ở τ=0,80,
Class 1 lên 0,8379 (từ 0,7668) nhưng Class 2 sụp xuống 0,5851 (từ 0,6903). Nguyên
nhân là **dương tính giả**: cổng mở với cả những phân tử thật ra là Class 2, và
những phân tử đó bị trộn kênh cosine vào.

Hệ quả: cổng tốt phải **chính xác** (ít mở nhầm) chứ không cần **nhạy**. τ=0,99
làm đúng điều đó và là cổng duy nhất không tệ hơn không cổng.

**(c) Cảnh báo diễn giải.** "Kênh thư viện" ở đây là cosine phổ dựng từ đầu, KHÔNG
phải danh sách BASE của notebook (ranker v4n + FPNet) — thứ mạnh hơn nhiều. Nên
con số τ cụ thể áp cho kênh của tôi, không áp thẳng cho `LIB_TAU` của notebook.
Điều suy ra được là **nguyên lý**: kênh dạng thư viện đánh đổi Class 1 lấy Class 2,
nên cổng phải tối ưu độ chính xác chứ không phải độ phủ.

## 4. Cảnh báo an toàn: KHÔNG được nộp các kernel holdout

Notebook holdout thay `COMP` bằng thư mục tạm chứa `test.parquet` TỔNG HỢP (400
phân tử lấy từ train, đặt tên `h0_…`/`h1_…`). Nếu đem nộp kernel đó, Kaggle chạy
lại trên tập ẩn thật — nhưng ô 10 vẫn dựng holdout của TA và trả về bài nộp cho
các `molecule_id` của ta, không phải của tập ẩn. Kết quả là bài nộp sai định danh,
gần như chắc chắn bị từ chối hoặc ăn 0.

Quy tắc: **kernel holdout chỉ để ĐO, không bao giờ để NỘP.** Muốn nộp thì phải
dựng notebook riêng từ `kaggle/casmi26-v7c-e006-fraggap.ipynb` (bản gốc, không có
ô holdout) rồi mới `kaggle competitions submit -k`.

Ghi kèm: 5 lượt nộp/ngày gần như không dùng được để thử nghiệm (mục 1.3), nên đêm
nay **không nộp gì cả** — mọi kết luận đến từ thước đo cục bộ và holdout.

## 5. Kết quả ĐÃ SỬA — dùng đúng kênh tương tự của notebook

### 5.1 Một lỗi trung thực trong phép đo, và nó đảo ngược kết luận

Mục 3.2 ở trên đo "kênh tương tự" bằng **max Tanimoto trần**. Đọc mã engine thật
(`kaggle/out/eng/pv.py::rank_features`) thì kênh đó là:

```python
ap = (tanimoto(ứng_viên, hàng_xóm) * sim_phổ ** SIM_POWER).max(1)   # SIM_POWER = 3.0
```

tức **max CÓ TRỌNG SỐ**, không phải max trần. Sửa lại cho đúng thì mọi con số đổi:

| kênh tương tự | MRR | Class 1 | Class 2 |
|---|---|---|---|
| max trần, k=200 (bản sai) | 0,4885 | 0,7668 | 0,6903 |
| **wmax3, k=200 (bản ĐÚNG)** | **0,5433** | 0,8508 | **0,7697** |

Và đây là điều quan trọng: **kết luận về cổng chặn đảo chiều.**

| chính sách | MRR (bản sai) | so với ana_only | MRR (bản ĐÚNG) | so với ana_only |
|---|---|---|---|---|
| chỉ tương tự | 0,4885 | — | **0,5433** | — |
| cổng học được (gbdt, OOF) | 0,5080 | **+0,0195** (p=0,99) | 0,5422 | **−0,0010** (p=0,39) |
| cổng cứng τ=0,9 | 0,4718 | −0,0167 | 0,5194 | −0,0239 |
| trọng số cố định chọn OOF | 0,4885 | 0,0000 | 0,5433 | 0,0000 |

Trên bản SAI, cổng học được thắng có ý nghĩa (+0,0195). Trên bản ĐÚNG thì **hết
thắng**: −0,0010, khoảng tin cậy [−0,0088; +0,0068], p = 0,39 — trung tính.

Cơ chế của việc đảo chiều: khi kênh tương tự còn yếu, vay mượn từ kênh cosine có
lợi; khi kênh tương tự đã mạnh (Class 1 lên 0,8508), vay mượn chỉ còn phá Class 2.

**Bài học phương pháp, ghi lại vì nó suýt nữa đi vào kết luận:** một kết luận có
thể đảo chiều chỉ vì mô hình hoá SAI một kênh nền. Phải đọc mã engine thật để biết
dạng công thức, không được giả định dạng đơn giản nhất.

### 5.2 Kết luận cuối cùng của đêm, trên kênh đúng

| chính sách | MRR | Class 1 | Class 2 |
|---|---|---|---|
| trần (xếp đáp án hạng 1) | 0,6700 | 1,0000 | 1,0000 |
| **chỉ tương tự (wmax3, k=200)** | **0,5433** | 0,8508 | **0,7697** |
| cổng τ=0,99 | 0,5433 | 0,8508 | 0,7697 |
| cổng học được, OOF | 0,5422 | 0,8599 | 0,7571 |
| cổng cứng τ=0,90 *(notebook dùng)* | 0,5194 | 0,8441 | 0,7043 |
| cổng cứng τ=0,80 | 0,5113 | 0,8622 | 0,6612 |
| trộn RRF đều | ~0,35 | ~0,81 | ~0,23 |

Ba điều, đều có khoảng tin cậy:

1. **Trộn kênh thư viện vào KHÔNG giúp Class 1 mà chỉ phá Class 2.** So bắt cặp cho
   thấy damage nằm gần trọn ở Class 2 (−0,03 tới −0,13 tuỳ ngưỡng), còn Class 1
   gần như đứng yên (−0,007 tới +0,011). Mọi ngưỡng cổng dưới 0,99 đều âm với
   p = 0,0000. Cổng τ=0,99 không bao giờ mở nên trùng khít chính sách không cổng.
2. **Cổng học được không hơn gì không cổng** (p = 0,39) khi kênh nền đã mạnh.
   Đối chứng "trọng số cố định chọn ngoài mẫu" chọn đúng chế độ tắt cosine ở cả
   5 fold, cả hai seed — tức phép chọn ngoài mẫu nói rằng đừng trộn.
3. **Số hàng xóm gần như không quan trọng** khi có trọng số sim³: k=20 cho 0,5452,
   k=50 cho 0,5450, k=200 cho 0,5409 (seed1) — chênh trong nhiễu. Nên
   `N_ANALOG = 200` của notebook là ổn, không cần đổi. Chính trọng số `SIM_POWER = 3`
   mới là thứ làm kênh mạnh: bỏ nó đi thì k=200 tụt từ 0,5433 xuống 0,4885.

### 5.3 Vì sao điều này chưa nói được gì về `LIB_TAU` của notebook

"Kênh thư viện" ở đây là **cosine phổ** dựng từ đầu. Kênh thư viện của notebook là
**danh sách BASE của engine 1** — ranker LightGBM trên đặc trưng FPNet, mạnh hơn
cosine thuần rất nhiều và có cả tín hiệu không đến từ phổ. Nên:

- **Không** suy ra được "phải tăng `LIB_TAU`".
- Suy ra được **nguyên lý**: một kênh dạng thư viện chỉ nên được trộn khi nó thực
  sự thêm thông tin mà kênh tương tự không có; và cổng phải tối ưu **độ chính xác**
  (ít mở nhầm sang Class 2) chứ không phải độ phủ.
- Và đó chính là câu hỏi mà lượt chạy holdout + hai biến thể `libtau095`/`libtau099`
  đang trả lời: đổi `LIB_TAU` có thật sự đổi kết quả đầu-cuối không.

## 6. Ranker OOF — một kết quả đẹp và một cái bẫy tôi suýt mắc

### 6.1 Kết quả đầu tiên trông quá tốt

`scripts/eval_ranker.py` dựng đặc trưng cho từng cặp (truy vấn, ứng viên), gán nhãn
1 cho ứng viên đúng, huấn luyện LightGBM và kiểm định **ngoài mẫu theo phân tử**
(GroupKFold — mô hình chấm một phân tử chỉ sau khi chưa từng thấy phân tử đó).

| chính sách | MRR | Class 1 | Class 2 |
|---|---|---|---|
| ranker OOF (đủ đặc trưng) | **0,6292** | 0,8836 | **0,9962** |
| chỉ tương tự (ana3) | 0,5433 | 0,8508 | 0,7697 |

Hiệu +0,0859, khoảng tin cậy [+0,0615; +0,1113]. Class 2 nhảy từ 0,7697 lên 0,9962.

### 6.2 Cái bẫy

Class 2 = 0,9962 gần như hoàn hảo — đáng nghi. Kiểm giả thuyết: đếm số ứng viên
**không có phổ tham chiếu** trong bể của mỗi phân tử.

| lớp | số ứng viên (trung vị) | số ứng viên KHÔNG có phổ tham chiếu |
|---|---|---|
| Class 1 | 51 | 0 |
| Class 2 | 58 | **1** (p90 = 1, max = 2) |

Và chính sách **ngây thơ** "xếp ứng viên không có phổ tham chiếu lên trước":

```
Class 1: MRR = 0,1012      Class 2: MRR = 0,9924
```

Tức là **toàn bộ Class 2 gần như được giải sẵn** mà không cần bất kỳ mô hình nào.

Nguyên nhân là **lỗi của chính harness**: harness xoá phổ của đúng MỘT phân tử khỏi
thư viện, mà bể ứng viên chỉ ~58 cấu trúc lấy từ CSDL 268k — phần lớn trong đó CÓ
phổ tham chiếu. Nên "không có phổ tham chiếu" trỏ thẳng vào đáp án. Trong cuộc thi
thật, bể là PubChem/COCONUT với hàng triệu cấu trúc, **đại đa số không có phổ tham
chiếu nào trong thư viện train**, nên tín hiệu đó vô dụng.

### 6.3 Bỏ đặc trưng gây lỗi thì còn lại bao nhiêu?

Chạy lại, bỏ đúng ba đặc trưng `cos`, `has_ref`, `rank_cos`:

| chính sách | MRR | so với ana3 | khoảng tin cậy | Class 1 | Class 2 |
|---|---|---|---|---|---|
| ranker OOF, bỏ đặc trưng thư viện | 0,5629 | **+0,0196** | [+0,0000; +0,0396] | +0,0151 | +0,0438 |
| ranker OOF, đủ đặc trưng | 0,6292 | +0,0859 | [+0,0615; +0,1113] | +0,0328 | +0,2265 |

Vậy **khoảng 77% cái lợi đến từ đặc trưng hỏng.** Phần còn lại +0,0196 là thật
nhưng biên (khoảng tin cậy chạm 0), và đặc trưng đóng góp nhiều nhất là
`rank_ana3` — tức là **dùng thứ hạng của kênh tương tự làm đặc trưng**, không phải
điểm thô.

### 6.4 Hệ quả cho mọi con số khác của đêm nay

Phải nói rõ, vì nó ảnh hưởng tới cách đọc các mục trước:

- **Bể ứng viên của harness nhỏ hơn thực tế hàng nghìn lần** (~58 cấu trúc từ CSDL
  268k, so với hàng triệu của PubChem/COCONUT). Nên mọi MRR tuyệt đối ở đây là
  **lạc quan**; chỉ phép SO SÁNH giữa các chính sách là đáng tin.
- Riêng số "độ phủ 100% cho Class 1 và Class 2" thì vẫn đúng về nguyên tắc: định
  nghĩa Class 2 là cấu trúc CÓ trong CSDL công khai.
- Kết luận "trộn kênh thư viện phá Class 2" **không** bị ảnh hưởng bởi lỗi này —
  kênh tương tự không dùng `has_ref`, và cơ chế gây hại (ứng viên có phổ tham chiếu
  được kênh cosine nâng lên) vẫn y nguyên trong bể lớn.
- Kết luận về số hàng xóm / `SIM_POWER` cũng không bị ảnh hưởng.

Đối chứng hoán vị nhãn vẫn cần, nhưng nó KHÔNG bắt được lỗi này: hoán vị nhãn phá
quan hệ (đặc trưng, đáp án), còn đây là đặc trưng có phân phối không thực tế. Phải
kiểm bằng cách khác — đếm xem đặc trưng đó có phân biệt được đáp án một cách tầm
thường không.

## 7. Chữa bể ứng viên không thực tế — lần một thất bại, lần hai đúng

### 7.1 Lần một: thêm ứng viên nhiễu — KHÔNG có tác dụng

Ý tưởng: thêm vào bể những cấu trúc cùng cửa sổ khối lượng nhưng không có phổ tham
chiếu, để tín hiệu "không có phổ tham chiếu" hết trỏ thẳng vào đáp án.

Kết quả: **bể từ trung vị 55 lên 54 ứng viên** — không đổi. Lý do: trong harness,
`ref_rows` là *mọi* dòng trừ phân tử được chọn, nên 99,9% cấu trúc trong CSDL đều
CÓ phổ tham chiếu. Không có "ứng viên không có phổ tham chiếu" nào để lấy. Cờ
`--decoys` vì thế vô dụng; giữ lại trong mã nhưng ghi rõ ở đây là nó không giải
quyết được vấn đề.

### 7.2 Lần hai: làm thưa chỉ mục tham chiếu — đúng chỗ

Sửa đúng nguyên nhân: thay vì thêm nhiễu, **bớt tham chiếu**. Cờ `--ref-frac 0.05`
chỉ giữ 5% số dòng không thuộc phân tử Class 1 làm tham chiếu (vẫn giữ đủ dòng của
136 phân tử Class 1 để định nghĩa Class 1 còn đúng):

```
làm thưa tham chiếu: 1.968.779 -> 99.009 dòng (giữ đủ 136 phân tử Class 1)
tham chiếu 66.763 cấu trúc | CSDL 268.059
```

Nghĩa là **75% ứng viên trong bể giờ KHÔNG có phổ tham chiếu** — đúng tình huống
thực tế, nơi đại đa số ứng viên PubChem/COCONUT không có phổ nào trong thư viện
train, nên kênh cosine không xếp hạng được chúng. Đây là phép kiểm xem kết luận
"trộn kênh thư viện phá Class 2" có sống sót hay không.

### 7.3 Ghi chú vận hành: máy này chịu được MỘT lượt chấm, không phải hai

Mỗi lượt chấm ngốn ~2,4 GB (ma trận phổ thưa + chỉ mục tham chiếu). Chạy hai lượt
song song đẩy bộ nhớ trống về **0 GB** trên máy 15 GB. Từ giờ xếp tuần tự.

## 8. Chẩn đoán thất bại: kênh tương tự hỏng vì cái gì

`scripts/diagnose_failures.py` trên dữ liệu seed0 (kênh tương tự max-có-trọng-số sim³):

| lớp | n | đứng hạng 1 | phủ @25 | MRR | hạng trung vị |
|---|---|---|---|---|---|
| Class 1 | 136 | 74,3% | 100% | 0,851 | 1 |
| Class 2 | 132 | 64,4% | 97,0% | 0,770 | 1 |

**Giả thuyết "nhầm đồng phân" bị bác bỏ.** Trong 82 phân tử trượt hạng 1, ứng viên
đứng ngay trên đáp án chỉ giống đáp án ở mức **trung vị Tanimoto 0,421**; chỉ
**20,7%** là đồng phân gần (≥ 0,7) và **0%** đạt ≥ 0,9.

Nghĩa là: phần lớn thất bại **không phải** do không phân biệt nổi hai chất gần
giống nhau, mà do **không nhận ra đáp án ngay từ đầu** — điểm của đáp án khi trượt
chỉ 0,518 so với 0,587 khi trúng.

Thất bại tập trung ở đâu:

| đặc trưng | khi trúng hạng 1 | khi trượt |
|---|---|---|
| số ứng viên trong bể | 48,5 | **84,0** |
| số phổ của truy vấn | 3 | 4 |
| số đỉnh của truy vấn | 390 | **507** |
| độ giống phổ của hàng xóm tốt nhất | 0,912 | **0,956** |
| điểm của đáp án | 0,587 | **0,518** |

Đọc bảng này: thất bại nhiều hơn khi **bể lớn hơn** (nhiều ứng viên nhiễu hơn) và
khi **hàng xóm tốt nhất giống phổ hơn** (0,956 so với 0,912). Điều thứ hai nghe
nghịch lý nhưng hợp lý: khi tồn tại một phổ thư viện gần như trùng với truy vấn,
trọng số `sim³` dồn gần hết vào **một** hàng xóm đó; nếu hàng xóm đó không phải đáp
án thì phiếu cấu trúc đi sai, và đáp án thua.

Hệ quả: đây là vấn đề **độ chính xác của hàng xóm**, không phải vấn đề bể ứng viên
và cũng không phải vấn đề fingerprint. Hai hướng còn hợp lý:

- giảm phụ thuộc vào một hàng xóm duy nhất khi hàng xóm đó áp đảo (ví dụ bão hoà
  trọng số, hoặc trộn `wmax` với `wsum` có kiểm soát),
- và/hoặc dùng thêm tín hiệu **phi cấu trúc** để phá thế khi hàng xóm tốt nhất
  không chắc — nhưng đó là việc của kênh khác, không phải kênh này.

Ghi chú cách đọc: "MRR 0,8108" trong log là MRR **có điều kiện** (chỉ tính 268 phân
tử có đáp án trong bể), không phải MRR tổng 0,5433. Chênh lệch chính là phần mất do
Class 3 và do phủ.

## 9. Số mũ trọng số của kênh tương tự: có dấu hiệu nhưng CHƯA có ý nghĩa

`pv.py` dòng 220: `ap = (tanimoto * sim_phổ ** P_SIM).max(1)`, với `P_SIM = 3.0`.
Quét `P_SIM` trên cùng ma trận Tanimoto (so bắt cặp, nên rất nhạy):

| cấu hình | MRR | so với `wmax3_k200` (cấu hình notebook) | khoảng tin cậy 95% | p |
|---|---|---|---|---|
| wmax3_k200 *(notebook)* | 0,5433 | — | — | — |
| wmax4_k200 | 0,5469 | +0,0037 | [+0,0003; +0,0076] | 0,984 |
| wmax5_k200 | 0,5464 | +0,0031 | [−0,0043; +0,0107] | 0,800 |
| **wmax8_k200** | **0,5557** | **+0,0125** | **[−0,0012; +0,0268]** | **0,960** |
| wmax8_k50 | 0,5519 | +0,0086 | [−0,0075; +0,0247] | 0,853 |

Kết luận trung thực: **xu hướng dương nhưng khoảng tin cậy của wmax8 chạm 0.** Không
đủ để kết luận. Điểm ước lượng tốt nhất là `P_SIM = 8` (+0,0125), nhưng với
n = 400 thì đó vẫn nằm trong nhiễu.

Nghịch lý đáng ghi: chẩn đoán ở mục 8 cho thấy thất bại tập trung ở những truy vấn
có hàng xóm phổ giống nhất rất cao (0,956 so với 0,912), gợi ý rằng dồn trọng số
vào MỘT hàng xóm là có hại. Nhưng quét số mũ lại cho thấy tăng số mũ thì **tốt**
hơn. Hai quan sát này không mâu thuẫn về mặt logic — quan hệ ở mục 8 là tương quan
có điều kiện trong nhóm thất bại, không phải quan hệ nhân quả — nhưng nó nhắc rằng
suy luận từ chẩn đoán sang giải pháp phải được KIỂM, không được suy diễn.

Đã dựng biến thể `psim8` để kiểm trên holdout thật, xếp sau `libtau099` trong hàng đợi.

## 10. Đo trực tiếp bể ứng viên THẬT của notebook

Tải `pool_meta.parquet` từ dataset `ahmedberatozer/casmi26-v2-pool` (37 MB) — đây
chính là bể mà engine 2 dùng. Kết quả:

**710.701 cấu trúc, trong đó 38,2% nằm trong train** (tức có phổ tham chiếu).

Chia theo nguồn:

| nguồn | số cấu trúc | tỉ lệ | có trong train |
|---|---|---|---|
| 1 | 248.440 | 35,0% | 99,2% |
| 2 | 436.515 | 61,4% | **0,0%** |
| 3 | 25.746 | 3,6% | 97,5% |

Nguồn 2 (61,4%) là cấu trúc ngoài (COCONUT/ChEBI) — hoàn toàn không có phổ trong
thư viện train. Hai nguồn kia gần như trùng khít train.

**Chia theo khối lượng — và đây mới là phần quan trọng**, vì tập test nằm ở
246–440 Da:

| dải khối lượng | số cấu trúc | độ phủ train |
|---|---|---|
| 100–250 | 56.957 | 22,5% |
| **250–350** | 261.921 | **65,5%** |
| **350–500** | 225.569 | **30,5%** |
| 500–800 | 98.457 | 12,3% |

Truy vấn của tập ẩn có khối lượng trung hòa trung vị 327 Da, nên vùng khai thác
thật là hai dải giữa: **độ phủ thư viện 30–65%**.

Đặt lên đường cong ở mục 7: 100% và 91% độ phủ cho hiệu bằng 0, còn 25% cho +0,027.
Vậy 30–65% nằm ở vùng chuyển tiếp — và đó là lý do phải đo cả hai hướng chứ không
được suy diễn.

Hệ quả trực tiếp cho hàng đợi biến thể: đã bổ sung `libtau080` (LIB_TAU 0,9 → 0,8,
tức TIN kênh thư viện nhiều hơn) đi **ngược hướng** với `libtau095/099/200`. Trước
đó tôi chỉ xếp một hướng — sai lầm, vì bằng chứng cục bộ không đủ để chọn hướng.
Holdout mới là trọng tài, và nó phải được hỏi cả hai chiều.

**Một điều KHÔNG suy ra được từ đây.** Cổng `lib_max >= LIB_TAU` của notebook quyết
định có trộn ứng viên **PubChem** vào hay không — một kênh khác hẳn kênh cosine mà
tôi đo. Nên con số độ phủ ở trên **không** nói được `LIB_TAU` nên là bao nhiêu; nó
chỉ nói rằng kênh dạng thư viện (BASE của engine 1) có giá trị phụ thuộc độ phủ, và
ở 30–65% thì chưa rõ. Vì vậy mới cần hai hướng biến thể.

## 11. Hàng đợi biến thể, xếp theo giá trị thông tin

Quota GPU còn 15,98h tính đến 23:45, mỗi lượt đầy đủ ~2,5h, Kaggle chỉ cho **2 phiên
GPU song song** — nên thứ tự hàng đợi là một quyết định thật, không phải chi tiết.

| # | biến thể | vá gì | vì sao ở vị trí đó |
|---|---|---|---|
| 1 | `libtau099` | LIB_TAU 0,9→0,99 | ghép cặp với `libtau095` đang chạy, khép trục cổng theo hướng lên |
| 2 | `libtau080` | LIB_TAU 0,9→**0,8** | hướng NGƯỢC LẠI. Đo được bể thật có độ phủ 30–65% ở vùng khối lượng của test, tức nằm giữa vùng "vô ích" (91–100%) và vùng "có lợi" (25%). Bằng chứng cục bộ không chọn được hướng, nên phải hỏi holdout cả hai chiều |
| 3 | `fraglam0` | λ 0,5→**0,0** trong nhánh FRAG_GAP (ô 33) | **ablation cho thay đổi cục bộ duy nhất của ta** so với bản port công khai. λ=0 làm số hạng triệt tiêu nên nhánh thành vô tác dụng — đây là câu trả lời cho "thay đổi của ta có giúp gì không" |
| 4 | `psim8` | `P_SIM` 3,0→8,0 | số mũ trọng số kênh tương tự; cục bộ cho +0,0125 nhưng khoảng tin cậy chạm 0 |
| 5 | `alpha10` | ALPHA 0,6→1,0 | trọng số engine 2 trong `metric_fusion` |
| 6 | `libtau200` | LIB_TAU 0,9→2,0 | dạng cực đoan của trục cổng; ít thông tin nhất vì 095/099 đã phủ vùng đó |

Cũng đã dựng `scripts/build_submission_notebook.py` — dựng notebook **nộp bài** từ
bản gốc (khác hẳn notebook holdout), để sáng ra chỉ cần một lệnh nếu holdout cho
thấy biến thể nào thắng rõ. Đã kiểm cơ chế bằng bản sao y hệt bản gốc
(`kaggle/submit-baseline/`).

## 12. KẾT QUẢ HOLDOUT ĐẦU-CUỐI — phép đo thật đầu tiên của toàn pipeline

Kernel `cngnguynhuuz/casmi26-ho-probe3` chạy xong 00:26, 2.909 giây mỗi phân tử
(tổng ~2h50m). Chấm bằng `scripts/score_holdout.py` với `holdout/truth.csv`:

| | MRR@25 | top1 | phủ @25 | n |
|---|---|---|---|---|
| **tổng** | **0,8095** | — | — | 400 |
| Class 1 (PART) | **0,9071** | 0,825 | 1,000 | 200 |
| Class 2 (FULL) | **0,7120** | 0,505 | 1,000 | 200 |

SE = 0,0137, khoảng tin cậy 95% [0,7820; 0,8364].

### 12.1 Toàn bộ phần mất nằm ở THỨ HẠNG, không ở bể ứng viên

Phân bố hạng của đáp án trong bài nộp:

```
Class 1: hạng 1: 165 | 2: 29 | 3: 5 | 4: 1     — không bao giờ tệ hơn hạng 4
Class 2: hạng 1: 101 | 2: 59 | 3: 28 | 4: 6 | 5: 3 | 6: 2 | 8: 1
```

**Độ phủ 1,000 cho CẢ HAI lớp**: đáp án luôn có trong 25 ứng viên nộp ra, và không
bao giờ tệ hơn hạng 8. Nên câu hỏi duy nhất còn lại là **đưa đáp án từ hạng 2–3 lên
hạng 1**. Nếu làm được điều đó cho mọi phân tử thì MRR = 1,0.

Đây là cách phát biểu rõ nhất về chỗ dư địa, và nó khớp với đo cục bộ (mục 5.2):
bể ứng viên đã phủ đủ, xếp hạng mới là nút thắt.

### 12.2 Thất bại KHÔNG phải do nhầm đồng phân — tái lập trên pipeline thật

Đo Tanimoto (Morgan r=2, 2048 bit) giữa các cấu trúc ĐÃ NỘP và đáp án:

| | khi TRÚNG hạng 1 | khi TRƯỢT hạng 1 |
|---|---|---|
| Class 1 | giống đáp án **1,000** | ứng viên đứng trên giống đáp án **0,435**, chỉ 17,1% đạt ≥0,7 |
| Class 2 | giống đáp án **1,000** | ứng viên đứng trên giống đáp án **0,489**, chỉ 18,2% đạt ≥0,7 |

Đọc bảng này: khi tìm đúng thì tìm **chính xác** (Tanimoto 1,000 — cùng một chất).
Khi trượt thì kẻ thắng **không giống đáp án** (trung vị ~0,45, chỉ ~18% là đồng phân
gần). Nghĩa là pipeline không hề "không phân biệt nổi hai chất gần giống nhau" —
nó **chọn hẳn một cấu trúc khác** ở nơi khác trong không gian hóa học.

Kết quả này **tái lập độc lập** chẩn đoán cục bộ ở mục 8 (ở đó là 20,7% đồng phân
gần, trên kênh tương tự của tôi). Hai thước đo khác nhau, cùng một kết luận.

### 12.3 Hệ quả: đầu tư vào đâu cho Class 2

Lập luận nối liền: kênh lan truyền tương tự chỉ chạm tới được những ứng viên **gần
về cấu trúc với một hàng xóm phổ nào đó**. Đáp án Class 2 không có phổ tham chiếu,
nên nếu cấu trúc của nó không gần cấu trúc của hàng xóm nào thì kênh này **không
thể** cho nó điểm cao — dù phổ của nó có khớp tốt đến đâu. Và đó đúng là hình dạng
thất bại quan sát được: kẻ thắng khác xa về cấu trúc.

Nên cải thiện Class 2 **không** đến từ việc phân biệt đồng phân tốt hơn, cũng không
từ việc mở rộng bể ứng viên (đã phủ 100%). Nó đến từ một kênh chấm ứng viên bằng
**phổ DỰ ĐOÁN** thay vì bằng cấu trúc của hàng xóm — tức mô hình xuôi. Notebook đã
có đúng thứ đó: ICEBERG và GLACIER. Nhưng bản đồ cho thấy chúng đang bị dùng dè
dặt: `BASE_ICE = False`, `CELL19_ICE = False`, và ICE chỉ vào ở nhánh dự phòng
`ice_fallback`. Đây là chỗ đáng thử nghiệm tiếp.

### 12.4 Cảnh báo bắt buộc khi đọc con số 0,8095

**Đây là CẬN TRÊN lạc quan, không phải dự báo điểm.** Mô hình học (FPNet, ranker
LightGBM, ICEBERG, GLACIER) đều được huấn luyện trên train, mà holdout lấy từ train
— nên chúng đã thấy các phân tử này. Bỏ phổ khỏi thư viện chặn được kênh tra cứu,
không chặn được đường rò qua trọng số mô hình.

So sánh để thấy mức lạc quan: LB công khai của notebook là **0,441**, còn holdout cho
**0,8095**. Khoảng cách 0,37 quá lớn để chỉ do tập ẩn khó hơn — phần lớn là ghi nhớ.

**Phép SO SÁNH thì vẫn hợp lệ**, vì mọi biến thể chịu cùng một thiên lệch. Đó là mục
đích của holdout này, không phải để đọc mức tuyệt đối.

## 13. ĐƯỜNG CONG ĐỘ PHỦ — kết quả chính của phần cục bộ

Quét `--ref-frac` để thay đổi độ phủ thư viện của bể ứng viên (số mũ là độ phủ theo
CẤU TRÚC, lấy từ dòng "tham chiếu N cấu trúc" trong log chấm, không suy từ f):

| độ phủ | cổng tốt nhất | MRR có cổng | so với chỉ-tương-tự | khoảng tin cậy 95% | có ý nghĩa? |
|---|---|---|---|---|---|
| 99,9% | 0,99 | 0,5433 | +0,0000 | [0,0000; 0,0000] | — |
| 90,9% | 0,99 | 0,5433 | +0,0000 | [0,0000; 0,0000] | — |
| 63,5% | 0,80 | 0,5470 | +0,0037 | [−0,0063; +0,0143] | không |
| **41,4%** | **0,70** | 0,5566 | **+0,0133** | **[+0,0010; +0,0267]** | **có** |
| 24,9% | 0,70 | 0,5703 | +0,0270 | [+0,0131; +0,0418] | có |
| 16,6% | 0,60 | 0,5770 | +0,0337 | [+0,0183; +0,0499] | có |
| 6,4% | 0,60 | 0,5847 | +0,0414 | [+0,0267; +0,0571] | có |

Ba điều đọc ra từ bảng này:

1. **Quan hệ ĐƠN ĐIỆU và rất sạch.** Độ phủ càng thấp thì kênh thư viện càng đáng
   trộn vào. Từ 0,0000 ở độ phủ 91% lên +0,0414 ở độ phủ 6%. Không có điểm nào
   nghịch chiều.
2. **Ngưỡng cổng tối ưu cũng trượt xuống** theo độ phủ: 0,99 → 0,80 → 0,70 → 0,60.
   Trực giác: khi thư viện thưa, một cú khớp ≥0,6 đã là bằng chứng mạnh; khi thư
   viện dày, ≥0,6 xảy ra ở quá nhiều ứng viên nên không phân biệt được gì.
3. **Vùng của notebook là 30–65%** (đo ở mục 10). Nằm giữa bảng: ở 41,4% thì kênh
   thư viện đáng giá **+0,0133 [+0,0010; +0,0267]** — nhỏ nhưng CÓ ý nghĩa thống kê.
   Ở 63,5% thì +0,0037 và không có ý nghĩa.

**Đây là cơ chế, không chỉ là tương quan.** Kênh cosine chỉ chấm được những ứng viên
CÓ phổ tham chiếu. Khi thư viện phủ gần hết bể, hầu hết ứng viên đều được chấm, nên
điểm cosine không phân biệt được ai với ai — kênh thành vô dụng. Khi thư viện thưa,
chỉ một nhóm nhỏ ứng viên được chấm, và việc một ứng viên nằm trong nhóm đó là tín
hiệu mạnh. Nên giá trị của kênh thư viện bị quyết định bởi **độ phủ**, chứ không bởi
chất lượng kênh.

**Cẩn thận khi áp sang notebook.** Ngưỡng cụ thể (0,6–0,8) áp cho kênh cosine của
tôi, KHÔNG áp thẳng cho `LIB_TAU` của notebook — kênh đó là danh sách BASE của
engine 1, mạnh hơn hẳn cosine thuần, và cổng `LIB_TAU` điều khiển việc trộn **kênh
PubChem** chứ không phải việc xếp hạng. Cái suy ra được là **hướng và độ lớn của
hiệu ứng độ phủ**, và hệ quả rằng một ngưỡng cứng đặt ở 0,9 là đáng ngờ khi độ phủ
của ta ở mức 30–65%. Vì vậy `libtau080` (đi xuống) đã được xếp vào hàng đợi.

Cũng đáng ghi: **toàn bộ sự thay đổi nằm ở Class 1.** Ví dụ ở độ phủ 41,4%, cổng
0,70 cho Class 1 = 0,9265 (từ 0,8508) và Class 2 = 0,7320 (từ 0,7697). Tăng Class 1
+0,076, giảm Class 2 −0,038, tổng dương. Ở độ phủ cao thì phần mất của Class 2 lấn
át phần được của Class 1.

## 14. Sửa lại mục 10: độ phủ ĐÚNG của notebook là ~87%, không phải 30–65%

Mục 10 đo độ phủ theo **dải khối lượng rộng** (250–350 Da → 65,5%; 350–500 → 30,5%).
Đó không phải đại lượng đúng. Câu hỏi đúng là: **trong cửa sổ ±5 ppm quanh một truy
vấn, bao nhiêu phần ứng viên có phổ tham chiếu?** Đo lại trên bể thật với 1.213
truy vấn placeholder:

| cửa sổ | ứng viên mỗi truy vấn (trung vị) | **độ phủ trong cửa sổ (trung vị)** |
|---|---|---|
| ±5 ppm | 74 | **0,874** (trung bình 0,819) |
| ±10 ppm | 111 | 0,803 |
| ±20 ppm | 180 | 0,756 |

Lý do chênh lệch: trong một cửa sổ hẹp, các cấu trúc gần như **đồng khối** với nhau —
và nhóm đó bị chi phối bởi nguồn 1 và 3, tức phần gần như trùng khít train. Dải khối
lượng rộng pha loãng bằng các cấu trúc nguồn 2 nằm rải rác.

**Hệ quả: đặt lên đường cong ở mục 13, notebook nằm ở độ phủ ~87%** — vùng mà kênh
thư viện đáng giá **0,0000** và ngưỡng cổng tối ưu là 0,99 (tức không bao giờ mở).

Điều này **củng cố** kết luận chính thay vì phá nó: ở độ phủ cao như thế, kênh thư
viện không thêm được gì, và toàn bộ dư địa nằm ở **xếp hạng** — đúng như holdout đo
được (mục 12.1) và đúng như chẩn đoán thất bại (mục 12.2).

Nhưng nó **hạ thấp kỳ vọng cho nhóm biến thể `libtau*`**: nếu kênh thư viện không
đóng góp gì ở 87% độ phủ, thì kéo ngưỡng cổng lên hay xuống cũng khó mà đổi được
nhiều. Các biến thể đó vẫn đáng chạy — chúng là phép kiểm trực tiếp cho suy luận
này — nhưng giờ tôi kỳ vọng chúng gần như trung tính, và nếu đúng thế thì kết luận
"cổng chặn không phải chỗ dư địa" được xác nhận trên chính pipeline thật.

Ghi lại vì suýt nữa tôi gửi đi một con số sai: **độ phủ phải đo TRONG CỬA SỔ của
truy vấn, không phải theo dải khối lượng.** Chênh lệch giữa hai cách đo là 30–65% so
với 87% — đủ để đảo ngược khuyến nghị.

## 15. Kiểm chéo: LB và holdout có nhất quán không? — Không, và đó là thông tin

Dùng `scripts/infer_class_mix.py` với MRR theo lớp của holdout (M1 = 0,9071,
M2 = 0,7120, M3 ≈ 0) và điểm LB thật (0,441), giải `LB = w1·M1 + w2·M2 + w3·M3`:

```
Vùng khả dĩ: w3 ∈ [0,381; 0,514]
             w1 ∈ [0,000; 0,486]
             w2 ∈ [0,000; 0,619]
```

Nghĩa là: **nếu các con số holdout không thiên lệch thì tập ẩn phải có 38–51% phân
tử Class 3** — cấu trúc vắng cả PubChem lẫn COCONUT, tức không kênh tra cứu nào với
tới được.

Tỉ lệ đó **không hợp lý** cho một cuộc thi: hơn một phần ba tập test bất khả giải
bằng tra cứu sẽ chặn trần điểm của mọi đội ở mức rất thấp, trong khi đội dẫn đầu
đang ở 0,491.

Kết luận đúng hơn: **hai con số không nhất quán với nhau dưới bất kỳ tỉ lệ lớp nào
hợp lý**, và cách giải thích duy nhất còn lại là **holdout bị thiên lệch lạc quan**
— đúng như cảnh báo ở mục 12.4. Mô hình học đã thấy các phân tử holdout trong lúc
huấn luyện.

Đây là một phép kiểm chéo có giá trị: nó **định lượng** mức lạc quan thay vì chỉ
thừa nhận nó. Và nó chốt lại rằng holdout chỉ dùng được để **so sánh**, tuyệt đối
không dùng để đọc mức kỳ vọng.

Ghi chú phụ: phép suy này cũng cho thấy tỉ lệ lớp là **ẩn số quyết định** đúng như
tài liệu cuộc thi nói. Nếu sau này đo được tỉ lệ lớp thật (ví dụ từ phân bố điểm của
các đội), nó sẽ ràng buộc ngược lại mức lạc quan của holdout.

## 16. Biến thể LIB_TAU: kết quả NULL, và vì sao — có bằng chứng cơ chế

### 16.1 Số đo

| biến thể | MRR | so với baseline | khoảng tin cậy 95% | Class 1 | Class 2 |
|---|---|---|---|---|---|
| baseline (LIB_TAU = 0,9) | 0,8095 | — | — | 0,9071 | 0,7120 |
| `libtau099` (0,99) | 0,8068 | **−0,0027** | [−0,0069; +0,0004] | 0,9021 | 0,7115 |
| `libtau080` (0,80) | 0,8101 | **+0,0006** | [−0,0031; +0,0044] | 0,9046 | 0,7157 |

**Cả hai đều không phân biệt được với nhiễu.** Khoảng tin cậy hẹp (±0,004) nên đây
là kết quả null CHẮC CHẮN, không phải thiếu dữ liệu.

### 16.2 Nhưng biến thể CÓ đổi hành vi — nên đây không phải "không làm gì"

So trực tiếp hai bài nộp:

| biến thể | chuỗi ứng viên giống hệt baseline | tập ứng viên giống |
|---|---|---|
| `libtau099` | 85,5% | 85,8% |
| `libtau080` | 82,5% | 82,5% |

Tức ~15% phân tử có bài nộp khác đi. Nhưng khi soi vào **hạng của đáp án**:

| biến thể | số phân tử ĐỔI HẠNG | tốt lên | xấu đi | mức đổi |
|---|---|---|---|---|
| `libtau099` | 5 | 1 | 4 | ±1 hạng |
| `libtau080` | 4 | 3 | 1 | ±1 hạng |

Chỉ 4–5 phân tử đổi hạng, và chỉ ±1 hạng. Nên hiệu lên MRR tất nhiên là nhiễu.

### 16.3 Vì sao — log kernel cho câu trả lời

Log stdout của kernel baseline có dòng:

```
merge stats {'untouched': 60, 'gentle': 339, 'aggressive': 1, 'no_pc': 0, 'promoted': 8}
```

**Chỉ 60/400 phân tử được cổng chặn giữ nguyên** (lib_max ≥ 0,9). Đáng chú ý: nhóm
Class 1 có 200 phân tử, mà chỉ 60 phân tử đạt ngưỡng — tức **140 phân tử CÓ phổ tham
chiếu vẫn bị cổng coi như không có** và bị trộn PubChem vào.

Và đây là mắt xích giải thích kết quả null: ngưỡng 0,9 nằm ở **vùng thưa của phân
bố `lib_max`**. Kéo ngưỡng ±0,1 gần như không chạm tới phân tử nào — chỉ 4–5 phân tử
đổi hạng. Muốn đổi hành vi thật thì phải nhảy qua cả một cụm, ví dụ tắt hẳn cổng.

### 16.4 Kết luận và việc còn lại

**`LIB_TAU` KHÔNG phải đòn bẩy.** Kéo lên hay xuống 0,1 đều cho hiệu bằng 0 trong
phạm vi ±0,004. Điều này khớp với dự đoán ở mục 14 (độ phủ thư viện 87% ⇒ kênh thư
viện không đóng góp gì) và **xác nhận trên chính pipeline thật**, không phải chỉ
trên mô hình thu gọn.

Còn một biến thể chưa chạy trả lời được câu hỏi mạnh hơn: `libtau200` (đặt ngưỡng
2,0 = **tắt hẳn cổng**), sẽ đổi 60 phân tử từ "giữ nguyên" sang "trộn PubChem". Đó
mới là phép kiểm thực sự cho câu hỏi "cổng chặn có ích hay có hại", vì nó nhảy qua
cả cụm thay vì dịch trong vùng thưa.

Bài học phương pháp, đã ghi: **một tham số có thể trông như "đòn bẩy" theo thiết kế
nhưng thực tế không chạm tới dữ liệu.** Phải kiểm phân bố của đại lượng mà ngưỡng
so sánh, trước khi kết luận tham số đó quan trọng hay không. Ở đây chỉ mất hai lượt
GPU để biết, nhưng nếu chỉ nhìn vào tên biến thì rất dễ tưởng ngược lại.

## 17. Kiểm tra độ bền của đường cong: đổi cách mô hình hoá làm thưa

`--ref-frac` thưa theo DÒNG, nên nó xoá nửa vời từng phân tử — không giống thực tế.
Mô hình đúng hơn là theo PHÂN TỬ: thư viện hoặc chứa trọn vẹn một chất (và mọi phổ
của nó) hoặc không chứa gì. Đã thêm `--ref-mol-frac` và chạy một điểm ở 30%:

| cách làm thưa | độ phủ | hiệu so với chỉ-tương-tự | khoảng tin cậy 95% |
|---|---|---|---|
| theo dòng, f = 0,10 | 41,4% | +0,0133 | [+0,0010; +0,0267] |
| **theo PHÂN TỬ, 30%** | **30,0%** | **+0,0144** | **[+0,0032; +0,0264]** |
| theo dòng, f = 0,05 | 24,9% | +0,0270 | [+0,0131; +0,0418] |

Điểm theo-phân-tử nằm **gọn giữa** hai điểm theo-dòng ở hai bên nó. Đường cong vì
vậy không phải hệ quả của cách mô hình hoá — quan hệ độ phủ → giá trị kênh thư viện
đứng vững với cả hai cách.

Đây là loại kiểm tra đáng làm theo thói quen: kết quả chính của một đêm thường được
đo bằng MỘT cách mô hình hoá, và nếu cách đó thiên lệch thì cả kết luận đi theo.

## 18. Cổng HỌC ĐƯỢC thắng ở đúng vùng mà kênh thư viện có giá trị

Ở độ phủ 30% (molf30), so bắt cặp với chỉ-tương-tự:

| chính sách | hiệu | khoảng tin cậy 95% | p | Class 1 | Class 2 |
|---|---|---|---|---|---|
| **cổng học được (GBDT, OOF)** | **+0,0136** | [−0,0005; +0,0277] | 0,972 | +0,0751 | −0,0361 |
| cổng cứng τ = 0,80 | +0,0099 | [−0,0025; +0,0225] | 0,936 | +0,0585 | −0,0303 |
| cổng cứng τ = 0,70 | +0,0037 | [−0,0141; +0,0214] | 0,666 | +0,0861 | −0,0774 |
| cổng cứng τ = 0,90 | +0,0008 | [−0,0063; +0,0081] | 0,576 | +0,0165 | −0,0147 |

Ghép với mục 5.2 (độ phủ 100%, cổng học được **trung tính**, p = 0,39), ta được một
bức tranh nhất quán:

- **Độ phủ cao** → kênh thư viện vô dụng → cổng học được cũng trung tính.
- **Độ phủ vừa** → kênh thư viện có giá trị → cổng học được **thắng cả ngưỡng cứng**.
- Ở mọi mức, phần được nằm ở Class 1 và phần mất nằm ở Class 2.

Nghĩa là cổng học được không phải "tốt hơn" một cách phổ quát — nó tốt hơn **chỉ khi
có gì để cổng**. Đó là kết luận khiêm tốn hơn kết quả ban đầu ở mục 6 (khi đó tôi
tưởng nó thắng +0,0195), và là kết luận đúng.

## 19. Bốn biến thể còn lại — và một kết luận CẤU TRÚC

### 19.1 Kết quả

| biến thể | vá gì | MRR | so baseline | khoảng tin cậy 95% | kết luận |
|---|---|---|---|---|---|
| baseline | — | 0,8095 | — | — | — |
| `libtau099` | LIB_TAU 0,99 | 0,8068 | −0,0027 | [−0,0069; +0,0004] | null |
| `libtau080` | LIB_TAU 0,80 | 0,8101 | +0,0006 | [−0,0031; +0,0044] | null |
| `fraglam0` | **λ 0,5 → 0** (tắt MetFrag-lite) | 0,8078 | −0,0018 | [−0,0075; +0,0038] | null |
| `psim8` | P_SIM 3 → 8 | 0,8095 | −0,0000 | [−0,0069; +0,0066] | null |

**`fraglam0` là ablation cho thay đổi cục bộ duy nhất của ta.** Tắt hẳn nhánh
MetFrag-lite làm MRR đổi −0,0018, không phân biệt được với nhiễu. Nói thẳng: **thay
đổi đó chưa đo được lợi ích trên holdout này.** Nó cũng không gây hại. Trung thực mà
nói thì đây là "chưa chứng minh được", không phải "vô dụng".

### 19.2 Kết luận cấu trúc: các tham số này chỉ xáo phần ĐUÔI

So trực tiếp bài nộp giữa baseline và từng biến thể:

| biến thể | chuỗi ứng viên giống hệt | **số phân tử ĐỔI HẠNG đáp án** | tốt lên / xấu đi |
|---|---|---|---|
| `psim8` | **2,8%** (đổi 389/400!) | **14** | 9 / 5 |
| `fraglam0` | 92,2% (đổi 31/400) | 8 | 3 / 5 |
| `libtau099` | 85,5% (đổi 58/400) | 5 | 1 / 4 |
| `libtau080` | 82,5% (đổi 70/400) | 4 | 3 / 1 |

Đọc dòng `psim8`: nó **viết lại 97% số bài nộp** mà chỉ làm **14 phân tử** đổi hạng
đáp án, và 9 lên 5 xuống. Đó là lý do MRR đứng yên tuyệt đối.

Nghĩa là: **thứ tự ở ĐỈNH danh sách rất bền trước các tham số này.** `P_SIM`,
`LIB_TAU`, `ALPHA`, λ của MetFrag-lite — chúng xáo trộn phần đuôi của 25 ứng viên,
chứ không chạm tới việc ai đứng đầu.

### 19.3 Hệ quả — và đây là điều quan trọng nhất rút ra từ cả đêm

**Vặn các hằng số thủ công của notebook là vô ích.** Bốn tham số khác nhau, bốn
hướng khác nhau, tất cả đều null, và cơ chế đã rõ: chúng không chạm tới đỉnh.

Ghép với bốn kết quả kia — độ phủ 100%, phần mất nằm trọn ở hạng 1, thất bại không
phải nhầm đồng phân — ta được một bức tranh khép kín:

> Muốn cải thiện, phải thêm một **tín hiệu mới** quyết định ai đứng đầu, chứ không
> phải tinh chỉnh trọng số của những tín hiệu đang có.

Và ứng viên cho tín hiệu mới đó đã được chỉ ra bằng chính phép đo: mô hình **phổ
DỰ ĐOÁN** (ICEBERG/GLACIER). Lý do ở mục 12.3: kênh lan truyền tương tự **không
thể** cho điểm cao một cấu trúc xa mọi hàng xóm phổ, mà đó đúng là hình dạng thất
bại đo được ở cả hai thước đo độc lập.

### 19.4 Giới hạn của kết luận này — phải nói rõ

Holdout bị thiên lệch lạc quan (mục 12.4, 15). Có thể một tham số **có** tác dụng
trên tập ẩn thật mà không thấy được ở đây, nếu tác dụng đó chỉ xuất hiện với những
phân tử mà mô hình chưa từng thấy. Tôi không loại trừ khả năng đó.

Nhưng nó không làm kết luận yếu đi nhiều, vì cơ chế đo được — **14/400 phân tử đổi
hạng đáp án** — là tính chất của *cách xếp hạng*, không phải của *việc ghi nhớ*. Một
tham số chỉ xáo phần đuôi thì xáo phần đuôi trên mọi tập dữ liệu.

## 20. Nộp LB theo yêu cầu người dùng

Người dùng yêu cầu nộp cả bốn biến thể lên LB ("dù sao tôi không cần tiết kiệm").

**Một điểm kỹ thuật bắt buộc phải xử lý đúng:** không nộp được kernel holdout — nó
thay `test.parquet` bằng tập tổng hợp của ta nên bài nộp sẽ sai định danh (mục 4).
Nên đã dựng **năm notebook nộp bài riêng** bằng `scripts/build_submission_notebook.py`,
từ bản gốc `kaggle/casmi26-v7c-e006-fraggap.ipynb`, giữ nguyên công tắc SMOKE và
**không có ô holdout**. Đã kiểm từng cái: 35 ô, có `docker_image`, không
`machine_shape`, SMOKE còn nguyên, không có `query_keys`.

| notebook nộp | vá | kết quả holdout |
|---|---|---|
| `submit-libtau080` | LIB_TAU → 0,8 | null (+0,0006) |
| `submit-libtau099` | LIB_TAU → 0,99 | null (−0,0027) |
| `submit-psim8` | P_SIM → 8 | null (−0,0000) |
| `submit-fraglam0` | tắt MetFrag-lite | null (−0,0018) |
| `submit-libtau200` | LIB_TAU → 2,0 (tắt hẳn cổng) | đang chạy, ~08:20 |

Quy trình: `kaggle kernels push` chạy bước commit ở chế độ SMOKE (12 phân tử, ~18
phút), rồi `kaggle competitions submit -k <kernel>` — Kaggle CHẠY LẠI đầy đủ trên
tập ẩn khi tính điểm. Đó là đường duy nhất với code competition.

**Cảnh báo về giá trị thông tin, để không kỳ vọng sai.** Tập public là CỐ ĐỊNH, nên
LB tất định với một bài nộp cho trước. Bốn biến thể đều null trên holdout, nên bốn
điểm LB này sẽ gần như trùng nhau và gần 0,441 — chúng **xác nhận** kết quả null
truyền sang được, chứ **không** đo được "độ nhiễu" của bảng điểm. (Con số MDE ở mục
1.3 là về biến thiên LẤY MẪU giữa các tập phân tử khác nhau, không phải biến thiên
giữa các lần nộp.)

Cái đáng nộp nhất là `libtau200`, vì nó là biến thể DUY NHẤT thật sự đổi hành vi —
log kernel cho thấy chỉ 60/400 phân tử bị cổng giữ nguyên, nên tắt cổng sẽ đổi cả
60 phân tử đó.

## 21. SAI SÓT NGHIÊM TRỌNG: cả đêm không nộp được gì

Người dùng chỉ ra: *"bạn toàn rerun chứ không submit"*. **Đúng.** Tính đến lúc dừng,
trên Kaggle vẫn chỉ có **một** bài nộp duy nhất — bản cũ từ 13/10, điểm 0,441.

### Chuyện gì đã xảy ra

1. Đêm dùng ~17 giờ GPU chạy **sáu kernel holdout** để ĐO biến thể. Đó là việc đã bàn
   và đúng kế hoạch. Bốn biến thể ra null.
2. Người dùng yêu cầu nộp. Tôi dựng **năm notebook nộp bài** — đã kiểm kỹ: 35 ô, giữ
   công tắc SMOKE, có `docker_image`, không `machine_shape`, **không có ô holdout**.
   Phần này đúng.
3. **Nhưng mọi lần `kaggle kernels push` đều thất bại** với
   `Maximum batch GPU session count of 2 reached` — trong khi chỉ có **MỘT** kernel
   đang RUNNING (`libtau200`).
4. **Lỗi thật của tôi:** tôi để hàng đợi tự thử lại trong im lặng suốt ~30 phút thay
   vì kiểm tra và báo ngay. Một vòng lặp thử lại thất bại âm thầm **tệ hơn không tự
   động hoá**, vì nó trông giống như đang tiến triển. Tôi chỉ biết khi người dùng hỏi.

### Bài học, ghi để không lặp lại

- **Tự động hoá thì phải kèm giám sát.** Đã đặt `until grep ... do sleep` cho *kết
  quả* nhưng không đặt cho *lỗi*. Lần sau: mọi vòng lặp thử lại phải ghi lý do thất
  bại ra một chỗ mà tôi ĐỌC, và phải tự báo sau N lần thất bại liên tiếp.
- **`Maximum batch GPU session count of 2` không đếm số kernel đang RUNNING.** Chỉ có
  1 kernel chạy mà vẫn bị chặn. Chưa rõ cơ chế (có thể Kaggle đếm cả phiên vừa kết
  thúc trong một cửa sổ). Đây là điều cần biết trước cho tuần sau.
- **Việc đo và việc nộp là hai đường khác nhau, và tôi chỉ chạy tốt một đường.** Sáu
  kernel holdout chạy trơn tru vì chúng không bao giờ cần nộp. Đường nộp chưa từng
  được thử một lần nào trước khi dựng cả hàng đợi lên nó. Đáng lẽ phải **thử đẩy MỘT
  notebook nộp bài và nộp thử nó trước**, rồi mới dựng hàng đợi.

### Trạng thái bàn giao

- Năm notebook nộp bài đã dựng xong và kiểm tra: `kaggle/submit-{libtau080,libtau099,
  psim8,fraglam0,libtau200}/`.
- Quota tuần mới: **0/30 giờ đã dùng** (reset 2026-10-24T00:00 UTC).
- **`casmi26-libtau200` vẫn đang chạy** trên Kaggle (khởi động 05:37, xong ~08:20).
  CLI Kaggle không có lệnh huỷ, nên nó sẽ tự kết thúc. Lấy kết quả bằng:
  `bash scripts/watch_kernel2.sh cngnguynhuuz/casmi26-libtau200 /tmp/kout_lt200`
  — đây là biến thể DUY NHẤT thật sự đổi hành vi (đổi 60/400 phân tử), nên kết quả
  của nó là đáng lấy nhất trong cả loạt.
- Toàn bộ tiến trình cục bộ đã dừng theo yêu cầu.

## 22. Chốt đêm: dừng hẳn, không nộp

Người dùng quyết định **dừng hẳn, không nộp gì** cho tuần này. Toàn bộ tiến trình cục
bộ đã dừng. Trạng thái bàn giao:

- **Năm notebook nộp bài đã dựng xong và kiểm tra kỹ**: `kaggle/submit-{libtau080,
  libtau099,psim8,fraglam0,libtau200}/`. Mỗi cái giữ công tắc SMOKE, không có ô
  holdout, có `docker_image`, không `machine_shape`. Chỉ cần `kaggle kernels push`
  rồi `kaggle competitions submit -k` khi nào muốn.
- **`submit-libtau200` đã bị đẩy lên** trong lúc tôi kiểm chứng chỗ GPU đã thông
  (version 2). Nó sẽ tự chạy bước commit SMOKE ~18 phút rồi dừng. **Không nộp nó.**
  CLI Kaggle không có lệnh huỷ, nên cứ để nó tự kết thúc; tốn không đáng kể.
- **`casmi26-libtau200` đã ở trạng thái `CANCEL_REQUESTED`** (người dùng huỷ tay), nên
  kết quả holdout của biến thể duy nhất thật sự đổi hành vi này **không có**. Ghi lại
  để không ai đi tìm nó.
- Quota tuần mới: **0/30 giờ**. Lượt nộp trong ngày cũng mới.

### Điều đáng nhớ nhất của đêm, xếp theo giá trị

1. **Thước đo và bốn lỗi nó tự bắt được** (mục 2.3, 2.4, 2.7, 5.1, 6). Đây là tài sản
   dùng được cho mọi thí nghiệm sau này.
2. **Bốn kết luận có số** (mục 12, 13, 16, 19) — đặc biệt là "vặn hằng số là vô ích,
   phải thêm tín hiệu mới".
3. **Sai sót không nộp được gì** (mục 21). Đây là thất bại thật của đêm, và bài học
   của nó — tự động hoá phải kèm giám sát, thử đường mới bằng một lần chạy thật trước
   — đã ghi vào memory.

---

# NGÀY 2 — 17/10/2026 (tuần mới, quota chia 7 ngày)

Người dùng: *"tiếp tục nghiên cứu hướng mới. Chia quota cho 7 ngày và tiện thì dùng luôn
5 submissions"*. Quota 30 giờ/tuần ⇒ **~4,3 giờ GPU/ngày**, tức khoảng **một lượt holdout
mỗi ngày** (mỗi lượt ~2,8 giờ, phần lớn là chi phí cố định). Nên câu hỏi phải chọn rất
kỹ, và mọi thứ đo được miễn phí thì phải đo trước.

## 23. Đo MIỄN PHÍ trước khi tiêu GPU — và nó lật lại giả thuyết

### 23.1 Ba phép kiểm cục bộ, không tốn giây GPU nào

Hướng mới đặt cược vào **mô hình phổ DỰ ĐOÁN** (ICEBERG/GLACIER) cho Class 2. Lý do
đưa ra ở mục 12.3 là: kênh lan truyền tương tự *không thể* cho điểm cao một cấu trúc xa
mọi hàng xóm phổ. Phép kiểm cục bộ **bác bỏ** lý do đó:

| | Class 1 | Class 2 |
|---|---|---|
| đáp án LÀ ứng viên gần nhất với ≥1 hàng xóm | **100%** | **97,7%** |
| số hàng xóm mà đáp án thắng | 27 (trung vị) | 30 (trung vị) |
| bất khả về cấu trúc | 0/136 | **3/132** |

Nghĩa là với 97,7% phân tử Class 2, **tồn tại** cách đánh trọng số đưa đáp án lên đầu.
Vấn đề không phải "không chạm tới được" mà là **hàm gộp**. (Ở ~58 ứng viên, ngẫu nhiên
chỉ 1,7% hàng xóm sẽ có đáp án làm gần nhất; đo được 15% — gấp 9 lần ngẫu nhiên.)

Nhưng phép kiểm thứ hai chặn đường tắt: quét 8 hàm gộp khác nhau
(`scripts/eval_aggregation.py`), **tất cả đều tệ hơn** `max_sim3` hiện tại:

| hàm gộp | MRR | so với `max_sim3` |
|---|---|---|
| **`max_sim3`** *(notebook)* | **0,5433** | — |
| `max` trần | 0,4885 | −0,0548 |
| `sum_sim3` | 0,4452 | −0,0981 |
| bầu chọn argmax | 0,4063 | −0,1369 |
| RRF trên các hàng xóm | 0,3470 | −0,1963 |

Nên "tồn tại cách đánh trọng số tốt hơn" là lập luận về **trần**, không phải một cải
tiến dễ kiếm. Ghi lại vì tôi suýt kết luận ngược.

### 23.2 Phép kiểm quyết định: chấm thẳng mô hình phổ dự đoán, miễn phí

Artifact của lượt chạy baseline có `gl_work/gl_out.json` — chính là
`{molecule_id: {smiles: điểm}}` do GLACIER sinh ra. Nên chấm được chất lượng tín hiệu
của mô hình phổ dự đoán **mà không cần chạy lại gì**:

| | MRR@25 | top1 |
|---|---|---|
| GLACIER một mình | 0,6421 | 0,496 |
| bài nộp đầy đủ (cùng 367 phân tử) | 0,8164 | 0,673 |

Nhưng **bù trừ rất mạnh**: GLACIER xếp đúng hạng 1 ở **43 phân tử** mà bài nộp sai;
bài nộp đúng ở 99 phân tử GLACIER sai. Tín hiệu bổ sung là thật.

### 23.3 Và đây là kết quả chính: nó là kênh DÀNH RIÊNG cho Class 2

Trộn thật bằng reciprocal rank fusion (`scripts/eval_forward_fusion.py`), tách theo lớp:

| trọng số GLACIER | tổng | Class 1 | **Class 2** |
|---|---|---|---|
| 0 (chỉ bài nộp) | 0,8164 | 0,9097 | 0,7275 |
| 0,25 | +0,0012 [−0,0066; +0,0093] | −0,0019 | **+0,0041** [−0,0094; +0,0124] |
| 0,50 | −0,0071 [−0,0250; +0,0110] | −0,0279 | **+0,0128** [−0,0323; +0,0184] |
| 1,00 | −0,0438 [−0,0713; −0,0152] | −0,0969 | +0,0068 |

**Mô hình phổ dự đoán giúp Class 2 và hại Class 1, tổng bằng 0 vì hai phần triệt nhau.**
Mức lợi cho Class 2 (+0,0128 ở W=0,5) **chưa đạt ý nghĩa thống kê** — n=188 phân tử
Class 2 là quá ít để phát hiện hiệu cỡ đó.

### 23.4 Lỗi thiết kế của notebook mà phép đo này phơi ra

Nhánh GLACIER ở ô 33:

```python
if ice and gl:                      # <-- KHÔNG cổng
    order = scope["gl_fuse"].rerank_multi(..., [{}, gl], ...)
```

Nó áp GLACIER cho **mọi** phân tử có phủ GLACIER. Nên nó đang **phá Class 1 để đổi lấy
Class 2**. Cùng một mẫu `lib_max < LIB_TAU` mà notebook đã dùng cho cổng PubChem là cổng
đúng ở đây — và dùng được ngay vì `BASE[mid] = (smis, keys, lib_max, scs, forms)`, tức
`BASE[mid][2]` chính là `lib_max`.

Trần lợi nếu cổng hoàn hảo: **+0,0064** trên mix 50/50. Nhỏ — nhưng đây là **tín hiệu
dương duy nhất** tìm được trong hai ngày, và nó đến từ một phép đo miễn phí.

## 24. Lượt GPU hôm nay: `casmi26-glgate`

Đã dựng và đẩy `kaggle/var-glgate/`: cổng nhánh GLACIER theo `lib_max < LIB_TAU`, có giá
trị mặc định giữ nguyên hành vi cũ nếu thiếu khóa (để không chết ở ô 33 — chết ở đó là
mất cả lượt chạy). Đang chạy, bộ theo dõi tự tải và tự chấm.

Chi phí hôm nay: 2,8 giờ GPU. Còn lại ~1,5 giờ cho phần còn lại của ngày.

## 25. Lượt chạy ngày 2 THẤT BẠI — hai lỗi, và một bài học đã gặp lần thứ hai

### 25.1 Kết quả

| | MRR | Class 1 | Class 2 |
|---|---|---|---|
| baseline | 0,8095 | 0,9071 | 0,7120 |
| `glgate` | 0,8078 | 0,9033 | 0,7122 |
| **hiệu** | **−0,0018** [−0,0075; +0,0038] | −0,0038 | +0,0003 |

**Null.** Không cải thiện.

### 25.2 Lỗi thứ nhất: kernel ERROR, nên không nộp được

```
AssertionError: E004 control reconstruction mismatch: h0_AINUZUUE
  assert ";".join(rebuilt) == controls[mid]
```

Notebook có một **đường đối chứng** phải tái lập y hệt bản port công khai (v80) và assert
điều đó. Vá của tôi sửa nhánh GLACIER nằm trên **cả** đường đối chứng, nên đối chứng không
còn tái lập được. `submission.csv` đã được ghi trước đó (nên vẫn chấm được), nhưng kernel
ở trạng thái ERROR và **kernel ERROR thì không nộp được**.

Bài học: khi vá một hàm dùng chung, phải kiểm xem nó có nằm trên đường **đối chứng/kiểm
tra** hay không. Ở đây `rerank_row` phục vụ cả sản phẩm lẫn đối chứng.

### 25.3 Lỗi thứ hai — và nó là cùng một cái bẫy đã gặp ở mục 16

Cổng tôi viết là `lib_max < LIB_TAU` (LIB_TAU = 0,9). Nhưng thống kê nhánh của lượt chạy
mới **giống hệt baseline**: `{'untouched': 60, 'gentle': 339, ...}`. Nghĩa là điều kiện
`lib_max < 0,9` đúng với **~340/400 phân tử** — cổng gần như không lọc gì, nên GLACIER
vẫn được áp cho 85% phân tử và kết quả không thể khác.

**Đây đúng là bẫy ở mục 16:** ngưỡng 0,9 nằm ở vùng thưa của phân bố `lib_max`. Tôi đã
ghi bài học đó vào sổ, rồi lại vấp lại y hệt hai ngày sau, ở một cổng khác.

Muốn cổng thật thì phải đặt ngưỡng ở vùng **dày** của phân bố — ví dụ `lib_max < 0,5`.

### 25.4 Có đáng thử lại với ngưỡng đúng không?

Trần lợi đã đo miễn phí ở mục 23.3: **+0,0064** trên mix 50/50, kể cả khi cổng **hoàn
hảo**. Mức lợi cho Class 2 (+0,0128) chưa đạt ý nghĩa thống kê.

Với ngân sách ~4,3 giờ GPU/ngày (một lượt chạy), bỏ 2,8 giờ để theo đuổi một hiệu có trần
+0,006 và khoảng tin cậy rộng là **không đáng**. Ghi lại để không tự lừa mình rằng "chỉ
cần sửa ngưỡng là được".

### 25.5 Chi phí ngày 2

2,8 giờ GPU cho một kết quả null. Đây là lý do quy tắc "đo miễn phí trước" quan trọng:
phần đo miễn phí hôm nay (ba phép kiểm + chấm GLACIER trên artifact) cho biết trần là
+0,0064 **trước khi** tiêu GPU. Tôi vẫn tiêu vì đó là tín hiệu dương duy nhất — nhưng
nếu tuân thủ kỷ luật chặt hơn thì lẽ ra phải **không** chạy, vì trần +0,0064 quá nhỏ so
với chi phí một lượt.

## 26. Độ bền của pipeline theo KIỂU TRUY VẤN (miễn phí)

`scripts/robustness.py`, trên 400 phân tử holdout, MRR theo nhóm + khoảng tin cậy:

| đặc trưng truy vấn | MRR các nhóm | chênh |
|---|---|---|
| **số phổ mỗi phân tử** | 1 phổ **0,788** · 2 phổ 0,857 · 3 phổ 0,821 · 4 phổ **0,730** · 5+ phổ 0,859 | **0,128** |
| **số đỉnh trung vị** | thấp 0,814 · vừa **0,782** · cao 0,833 | 0,052 |
| **số phổ của phân tử trong miền** | ít **0,788** · vừa 0,826 · nhiều 0,851 | 0,063 |
| khối lượng trung hòa | 0,807 · 0,809 · 0,813 | **0,007** |
| số ứng viên trong cửa sổ ±5 ppm | 0,805 · 0,813 · 0,811 | **0,008** |

Ba điều:

1. **Pipeline RẤT bền với khối lượng và cỡ bể ứng viên** (chênh <0,01). Đây là tin tốt: hai
   biến số ta không kiểm soát được ở tập ẩn thì không ảnh hưởng.
2. **Điểm yếu cụ thể: phân tử chỉ có MỘT phổ truy vấn.** Class 2 ở nhóm này chỉ **0,610**
   so với 0,821 ở nhóm 5+ phổ. Hợp lý về cơ chế: một phổ thì không có gì để trung bình, cả
   kênh thư viện lẫn kênh tương tự đều chỉ có một điểm tựa.
3. Nhóm 4 phổ (0,730) thấp bất thường so với 3 phổ (0,821) và 5+ (0,859) — có thể chỉ là
   nhiễu (n=85, khoảng tin cậy ±0,06 chồng lấn), nên **không** nên đọc thành quy luật.

Tỉ lệ trong holdout: 65/367 ≈ **18%** phân tử chỉ có một phổ. Nếu tập ẩn có tỉ lệ tương tự
thì đây là nhóm rủi ro đáng kể.

### 26.1 Và mô hình phổ dự đoán KHÔNG cứu được nhóm yếu đó

Kiểm miễn phí bằng `forward_fusion.csv`, tách theo số phổ:

| nhóm | n | bài nộp | +GL W=0,25 | +GL W=0,5 | +GL W=1,0 |
|---|---|---|---|---|---|
| **1 phổ** | 65 | **0,788** | 0,775 | 0,721 | 0,694 |
| 2 phổ | 59 | 0,866 | 0,861 | **0,879** | 0,818 |
| 3–4 phổ | 164 | 0,789 | **0,797** | 0,795 | 0,766 |
| 5+ phổ | 79 | 0,859 | **0,863** | 0,860 | 0,817 |

Và trộn GLACIER **chỉ cho nhóm 1–2 phổ** (124/367 phân tử) cho kết quả **âm**:
−0,0032 [−0,0089; +0,0021] ở W=0,25; −0,0245 ở W=1,0.

Nghĩa là giả thuyết "mô hình phổ dự đoán bù được chỗ pipeline yếu" **bị bác**. Nó còn làm
nhóm yếu tệ hơn.

### 26.2 Kết luận ngày 2

Hai giả thuyết đưa ra trong ngày đều bị bác, cả hai bằng phép đo **miễn phí**:

- "Cổng GLACIER theo bằng chứng thư viện sẽ giữ phần được, bỏ phần mất" → trần +0,0064,
  và lượt chạy thật cho null (cộng thêm lỗi assertion làm kernel ERROR).
- "Mô hình phổ dự đoán bù được chỗ yếu (ít phổ)" → **âm**, và làm nhóm yếu tệ hơn.

Thông tin dương duy nhất của ngày: **pipeline bền với khối lượng và cỡ bể ứng viên**, và
ta đã biết chính xác điểm yếu (phân tử một phổ, Class 2 = 0,610) cùng giới hạn của nó.

---

# NGÀY 3 — 18/10/2026: thí nghiệm qua chính LB

Người dùng: *"giờ bạn muốn thí nghiệm thì dùng submission để thí nghiệm để tiết kiệm quota"*.

## 27. Điểm LB đầu tiên sau hai ngày

| ref | nội dung | publicScore |
|---|---|---|
| 57342898 | `libtau200` **v6** (cùng notebook với v3) | **0,441** |
| 57322313 | `libtau200` **v3** | **0,441** |
| 57322304 | `libtau200` **v1** | **0,424** |
| 57139923 | baseline 13/10 | 0,441 |

## 28. Tôi đã báo động sai về tính tất định — và phép kiểm đã sửa nó

Thấy v3 = 0,441 và v1 = 0,424, tôi kết luận có thể pipeline **không tất định** giữa các
lần chạy. Đó là một kết luận nặng: nó sẽ vô hiệu hoá mọi so sánh LB dưới ~2 điểm và làm
khoảng tin cậy của các phép so holdout bị đánh giá thấp.

Đã kiểm bằng hai cách độc lập:

1. **Hash bài nộp ở bước smoke** (tải từ output của từng version): v1, v3, v6 đều cho
   `427a7b0170d0420a…` — mã giống hệt và bước 12 phân tử tất định.
2. **Nộp thêm version 6 cùng notebook rồi so điểm:** v6 = **0,441**, trùng khít v3.

**Kết luận: pipeline TẤT ĐỊNH.** Chênh lệch 0,424 không phải nhiễu giữa các lần chạy mà
là một **cấu hình khác** ở v1. Tôi chưa xác định được v1 khác ở đâu (nó không phải
baseline, vì baseline cũng 0,441), và điều đó không còn quan trọng: mọi version dựng từ
thư mục `kaggle/submit-libtau200/` đều cho 0,441.

Báo động sai này đáng ghi lại vì nếu không kiểm, nó sẽ dẫn tới một kết luận sai nghiêm
trọng hơn nhiều so với sai số nó định giải thích.

## 29. Kết quả thật: `LIB_TAU = 2,0` cho ĐÚNG bằng baseline trên tập ẩn

**0,441 = 0,441.** Tắt hẳn cổng chặn không đổi điểm LB một chút nào.

Đây là xác nhận thứ ba, và lần này trên chính tập ẩn thật:
- holdout: −0,0018 [−0,0075; +0,0038] — null (mục 16);
- log kernel: chỉ 60/400 phân tử bị cổng chạm tới;
- LB: 0,441 vs 0,441 — không đổi.

Ba thước đo độc lập, cùng một kết luận: **`LIB_TAU` không phải đòn bẩy.** Giờ đã đủ chắc
để đóng hẳn trục này, không cần đo lại nữa.

## 30. Điều học được về kênh nộp bài

- Cú pháp đúng: `kaggle competitions submit -c <comp> -k <owner/kernel> -f submission.csv
  -v <N> -m "..."` — **cần cả tệp và phiên bản**. Memory cũ của tôi ghi "không dùng `-f`"
  và đó là lý do suốt hai ngày không nộp được gì.
- **Mỗi version chỉ nộp được một lần**; nộp lại trả 403. Muốn có mẫu thứ hai thì phải đẩy
  version mới (mỗi lần ~18 phút GPU).
- **Vá vào mã tính điểm làm kernel kết thúc ở ERROR và không nộp được** (403), vì nó phá
  assert tái lập đối chứng E004. Mẫu vá an toàn là vá vào nhánh có điều kiện riêng mà
  đối chứng không đi qua (như `fraglam0`, chỉ chạy khi `ice_fallback`).
- `kaggle kernels status` hay trả 404 / permission-denied cho kernel **có thật**; đừng
  kết luận gì từ nó, cứ thử đẩy/nộp.

## 31. `fraglam0` trên LB: 0,440 — tắt thay đổi của ta không mất gì

| bài nộp | publicScore |
|---|---|
| baseline (13/10) | 0,441 |
| `LIB_TAU = 2,0` (tắt cổng chặn) | 0,441 |
| **`fraglam0`** (tắt MetFrag-lite) | **0,440** |

**Ablation cho thay đổi cục bộ duy nhất của ta — nhánh MetFrag-lite λ=0,5 — cho 0,440 so
với baseline 0,441.** Chênh 0,001, nằm trong mức làm tròn ba chữ số.

Nói thẳng: **trên public LB, thay đổi đó chưa chứng minh được lợi ích.** Nó cũng không gây
hại. Trạng thái đúng là "trung tính, chưa đo được lợi ích", không phải "vô dụng" — nhánh
này chỉ chạy cho những phân tử không có bằng chứng mô hình xuôi, mà trên tập public có
thể rất ít phân tử như vậy.

Điều này khớp với holdout: −0,0018 [−0,0075; +0,0038] — null. Hai thước đo độc lập.

## 32. Bảng tổng hợp toàn bộ thí nghiệm trên LB

| biến thể | holdout | LB | kết luận |
|---|---|---|---|
| baseline | 0,8095 | **0,441** | mốc |
| `LIB_TAU = 2,0` | −0,0018 | **0,441** | null, xác nhận 3 lần |
| `fraglam0` (tắt MetFrag-lite) | −0,0018 | **0,440** | null |
| `LIB_TAU = 0,8` | +0,0006 | chưa nộp | null |
| `LIB_TAU = 0,99` | −0,0027 | chưa nộp | null |
| `psim8` | −0,0000 | không nộp được (kernel ERROR) | null |
| `glgate` | −0,0018 | không nộp được (kernel ERROR) | null |

**Bảy biến thể, tất cả null, trên hai thước đo độc lập.** Đây không còn là "chưa tìm ra
cách cải thiện" mà là bằng chứng rằng **trục vặn tham số đã cạn**: pipeline hiện tại nằm
ở một cực tiểu cục bộ bền vững.

## 33. Kết luận sau ba ngày

Điều đo được, theo thứ tự chắc chắn:

1. **Pipeline tất định** (kiểm bằng hash và bằng nộp lặp).
2. **Bể ứng viên không phải nút thắt**: độ phủ 100% cho Class 1 và Class 2 trên holdout.
3. **Thất bại không phải nhầm đồng phân** (Tanimoto trung vị 0,435–0,489 của ứng viên
   thắng; chỉ ~18% là đồng phân gần) — tái lập trên hai thước đo.
4. **Bảy biến thể tham số đều null** trên cả holdout lẫn LB.
5. **Điểm yếu cụ thể duy nhất tìm được**: phân tử chỉ có một phổ truy vấn, Class 2 = 0,610.
   Mô hình phổ dự đoán **không** cứu được nhóm đó.
6. **Pipeline bền với khối lượng và cỡ bể ứng viên** (chênh <0,01).

Không có hướng nào trong trục hiện tại cho hiệu >0,02. Nếu tiếp tục, phải đổi **kiến
trúc** chứ không phải tham số — và mọi bằng chứng hiện có cho thấy trần của kiến trúc tra
cứu hiện tại nằm quanh mức đang đạt (0,44 trên LB, 0,81 trên holdout).

## 34. Đối chứng dương: `REL_TH = 0` cho 0,442 — và tôi phải nói rõ nó YẾU

| bài nộp | publicScore |
|---|---|
| baseline | 0,441 |
| `LIB_TAU = 2,0` | 0,441 |
| `fraglam0` | 0,440 |
| `fraglam0` (nộp trùng) | 0,440 |
| **`REL_TH = 0` (đối chứng dương)** | **0,442** |

**Đối chứng dương chỉ nhích +0,001.** Điều này KHÔNG chứng minh LB mù — vì thay đổi tôi
chọn hoá ra là một nhiễu động NHỎ: `REL_TH` chỉ đổi bộ vị trí chèn ứng viên PubChem
(AGG `[2,4,6,8,10]` so với GENTLE `[4,8,12,16,20]`), tức dịch vài ứng viên đi ~2 hạng.
Trong thang RR, đó là thay đổi nhỏ. Tôi đã chọn đối chứng dương tồi.

Muốn kiểm độ nhạy thật thì phải dùng thay đổi lớn hơn hẳn — ví dụ tắt hẳn một kênh. Việc
đó vẫn chưa làm.

## 35. Điều đáng chú ý nhất: điểm LB cực kỳ ỔN ĐỊNH

Sáu cấu hình khác nhau (bỏ v1) cho:

```
0,441 · 0,441 · 0,440 · 0,440 · 0,442
```

Dải biến thiên **0,003**. Cộng với việc pipeline tất định, điều này nói rằng **các tham số
này hầu như không chạm tới tập ẩn** — khớp hoàn toàn với holdout và với log kernel (chỉ
60/400 phân tử bị cổng chạm).

## 36. Câu hỏi còn treo: v1 = 0,424

`libtau200` v1 cho 0,424 trong khi v3 và v6 cho 0,441, **dù hash bài nộp ở bước smoke của
cả ba giống hệt nhau**. Tôi chưa xác định được v1 khác ở đâu. Nó không phải baseline (cũng
0,441). Đây là điểm chưa giải thích được, ghi lại để không quên — nhưng không ảnh hưởng
kết luận, vì mọi version dựng lại từ thư mục đó đều cho 0,441.

## 37. Tổng kết sau ba ngày — câu trả lời cho "có nên tiếp tục vặn tham số"

**Không.** Sáu cấu hình, hai thước đo độc lập, dải biến thiên 0,003 trên LB và mọi phép so
bắt cặp trên holdout đều null. Pipeline đang ở một cực tiểu cục bộ **bền vững**.

Ba việc còn đáng làm, nếu tiếp tục — và không việc nào là vặn tham số:

1. **Đối chứng dương ĐỦ MẠNH** để biết LB có nhạy không (tắt hẳn một kênh, chấp nhận tụt).
   Việc này quan trọng cho mọi kế hoạch sau: nếu LB không phân biệt được thay đổi lớn thì
   mọi "null" đều vô nghĩa.
2. **Đổi kiến trúc**, không phải tham số. Điểm yếu đo được là phân tử một phổ (Class 2 =
   0,610), và mô hình phổ dự đoán không cứu được nó.
3. **Chấp nhận trần hiện tại** (0,44 LB / 0,81 holdout) và dồn công sức vào việc khác.

---

## 38. Đọc notebook công khai — mục 37 SAI VỀ PHẠM VI, và tôi đã bỏ quên hạng mục lớn nhất

Ngày 19/10, theo yêu cầu "đọc các notebook điểm cao mới public", tôi tải ba notebook về
`artifacts/public_nb/`:

- `seyitkaangunes/casmi26-e006-n1a-cc-by-chebi` — LB 0,452
- `guhongbin/casmi26-v465-v15-pop015` — LB 0,455
- `flexonafft/casmi26-closing-the-evidence-gap`

### 38.1. Notebook của ta có tên trong dòng dõi công khai

`guhongbin` ghi rõ cả chuỗi, và **bản của ta chính là `v7c`**:

| bước | thay đổi | LB |
|---|---|---|
| v7a | bản port trung thành E006 | 0,440 |
| **v7c** | **+ MetFrag-lite ← bản của ta** | **0,441** |
| v11 | engine-2 rank-2 hedge (antriksharya `casmi26-e006-e2rank2`) + **`REL_TH` 600 → 150** | 0,446 |
| v12 | metric-identity E2R2 + dataset `sergiomalv/casmi-chebi-lmsd-structures` (CC BY 4.0, 98k cấu trúc thay 63k) | 0,451 |
| v13 | bể engine 2 thêm `franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints` | 0,451 |
| v15 | N1A — proxy GLACIER cho phân tử chỉ có phổ NH4/mất nước | 0,455 |

Và hằng số của v465 là `LIB_TAU, REL_TH = 0.9, 600.0` — **giống hệt ta**. Nên `LIB_TAU`
đúng là không phải đòn bẩy; nhưng `REL_TH` thì có, và ta đang để **600**.

### 38.2. Bảng quét ngưỡng của `seyitkaangunes` (0,452)

| rel > 500 | rel > 250 | rel > 175 | rel > 150 | rel > 100 |
|---|---|---|---|---|
| 0,430 | 0,442 | — | **0,446** | 0,444 |

Bản của ta để 600 — **ngoài đầu mút bảng**. Ta chưa từng chạm vùng 100–250.

Notebook này còn ghi rõ những thứ **không** giúp, và chúng khớp với phép đo nội bộ của ta:
ép thăng hạng lên hạng 1 **−0,031**; nhét PubChem vào ranker engine 1 **−0,018**; CFM-ID xếp
lại −0,006; thêm cấu trúc curated 0,000; GBM depth 7 −0,001. Nhiễu do đổi seed engine 2:
top-1 đổi trên ~2% truy vấn → **±0,004**, tức mọi hiệu dưới 0,004 trên LB là nhiễu.

### 38.3. Mục 37 sai ở đâu

Mục 37 kết luận "không nên tiếp tục vặn tham số" và "ba việc còn đáng làm — không việc nào
là vặn tham số". Sai ở **phạm vi**:

1. **Quét không hết trục.** Tôi chỉ có `REL_TH ∈ {600, 0}`. Cả hai đầu mút đều null nên tôi
   tuyên bố cả trục chết — trong khi vùng có tác dụng (100–250) chưa từng được thử. **Một
   phép quét null chỉ giết được đúng những giá trị đã thử.**
2. **Không đọc biên giới trước khi thiết kế thí nghiệm.** Ba ngày quét nội bộ tốn hàng chục
   giờ GPU, trong khi việc đọc notebook công khai — biết ai hơn mình, hơn bao nhiêu, bằng
   cách nào — tốn **0 giờ GPU**. Đây là thứ lẽ ra phải làm ĐẦU TIÊN.
3. **Bỏ quên hạng mục lớn nhất: đổi tập ứng viên.** Tôi dựng nhị phân sai "vặn trọng số (vô
   ích) vs tín hiệu mới (đúng)". Các bậc 0,446 → 0,455 **không phải tín hiệu mới**: chúng
   thêm nguồn cấu trúc vào bể (ChEBI/LMSD, PubChemLite CC0) hoặc mở rộng phạm vi mô hình
   (N1A). Đó là hạng mục thứ ba tôi đã không có trong khung phân loại.

Điều **vẫn đúng** từ mục 37: bốn hằng số đã quét (`LIB_TAU`, `P_SIM`, λ MetFrag, `REL_TH=0`)
thật sự null, và cơ chế "chỉ xáo phần đuôi" là tính chất của cách xếp hạng nên đúng trên mọi
tập. Sai là ở chỗ suy từ bốn hằng số ra "mọi tham số".

### 38.4. Hành động

Đã dựng và đẩy `kaggle/submit-relth150/` — vá đúng một chuỗi, `LIB_TAU, REL_TH = 0.9, 600.0`
→ `0.9, 150.0`, đẩy thành **version 11**, đã nộp. Kỳ vọng 0,441 → ~0,446. Còn ba bậc nữa
phía sau (dataset ChEBI/LMSD, PubChemLite CC0, N1A).

**Quy tắc rút ra, đã ghi vào memory (`casmi-null-sweep-scope-error`):** đọc biên giới công
khai TRƯỚC, thiết kế thí nghiệm SAU; và phát biểu mọi kết luận null kèm phạm vi giá trị đã
thử, không bao giờ ở dạng "X vô ích".

---

## 39. Đối chứng dương ĐẠT — LB nhạy. Và `relth150` cho 0,442 vì tôi đã vá NHẦM BIẾN

### 39.1. Hai điểm về

| bài | thay đổi | LB |
|---|---|---|
| `alpha0` | ALPHA 0,6 → 0,0 (bỏ hẳn engine 2 khỏi danh sách cuối) | **0,379** |
| `relth150` | `LIB_TAU, REL_TH = 0.9, 600.0` → `0.9, 150.0` | **0,442** |

### 39.2. Đối chứng dương ĐẠT — câu hỏi treo từ mục 37 đã có đáp án

`alpha0` tụt **−0,062** (0,441 → 0,379). Vậy **LB nhạy**; nó phân biệt được một thay đổi lớn.
Điều này nâng toàn bộ các kết quả null trước đó từ "chưa biết thước đo có tác dụng không"
lên **"null thật"**. Đây là câu trả lời cho việc còn đáng làm số 1 của mục 37 — và câu trả lời
là *thước đo tốt, pipeline đúng là đang ở cực tiểu cục bộ*.

### 39.3. `relth150` chỉ được 0,442 — và lý do không phải "bằng chứng công khai sai"

Kỳ vọng của tôi là ~0,446. Nhận 0,442 (+0,001, nằm trong dải nhiễu ±0,004). Trước khi kết
luận "bằng chứng công khai không tái lập được", tôi đọc lại mã nguồn thay vì đọc lại kỳ vọng.

**Tôi đã vá nhầm biến.** Trong notebook của ta:

```python
rel = (p['fz_top'] if p.get('fz_top') is not None else p['pc_fz'][0]) - p['best_pool_fz'] ...
slots = SLOTS_AGG if rel > REL_TH else SLOTS_GENTLE      # <- REL_TH: chọn CỠ SLOT
...
if (S is not None and float(S) > S_TAU and pop_top >= POP_TAU) or (rel > 250.0):   # <- đây mới là LUẬT THĂNG HẠNG
```

`REL_TH` chỉ chọn bộ slot (`SLOTS_AGG=[2,4,6,8,10]` vs `SLOTS_GENTLE=[4,8,12,16,20]`). Cái
mà các notebook công khai quét là **điều khoản bằng-chứng-cấu-trúc của luật thăng hạng**,
tức hằng số `250.0` nằm trong ô 23. Markdown của `seyitkaangunes` (0,452) nói nguyên văn:

> "the structure-evidence clause of the PubChem promotion rule fires at `rel > 150` instead of
> `rel > 250`"

và bảng của họ: **E006 (`rel > 250`) = 0,442 · + `rel > 150` = 0,446 · + N1A = 0,447 ·
+ ChEBI/LMSD CC BY = 0,452**. Nhánh `(rel > 250.0)` trong notebook của ta khớp đúng E006.

Nên phép thử vừa rồi **không phải** phép thử bằng chứng công khai — nó là phép thử một biến
khác, và kết quả null của nó khớp với mọi kết quả null trước đó về `REL_TH`. Bài học mục 38
lặp lại ở dạng khác: **tôi khớp theo TÊN (`rel` ↔ `REL_TH`) thay vì theo ĐỊNH NGHĨA.**

### 39.4. Hành động

Đã dựng `kaggle/submit-promo150/`: vá ô 23, `or (rel > 250.0)` → `or (rel > 150.0)`, khớp
đúng một lần, đẩy **version 12**, đã nộp. Đây mới là phép thử đúng của bậc 0,446.

**Quy tắc bổ sung, đã ghi vào memory:** khi áp một thay đổi công khai, phải đọc ĐỊNH NGHĨA
biến trong notebook công khai rồi tìm đúng biểu thức tương ứng trong mã của mình. Khớp theo
tên là bẫy — hai biến cùng chứa chữ "rel" có thể làm hai việc hoàn toàn khác nhau.

---

## 40. Diff ĐẦY ĐỦ và ĐÃ KIỂM: v7c (của ta, 0,441) → v465 (0,455)

Tôi so từng ô giữa `kaggle/casmi26-v7c-e006-fraggap.ipynb` (34 ô) và
`artifacts/public_nb/guhongbin_casmi26-v465-v15-pop015/casmi26-v465-v15-pop015.ipynb` (35 ô).
**Chỉ 6 ô khác; 28 ô giống hệt từng ký tự.** Đây là danh sách đầy đủ — không phải suy từ
markdown, mà đọc trực tiếp mã.

| ô | thay đổi | loại |
|---|---|---|
| 0 | markdown tiêu đề | không tính |
| **7** | `POP_LAM, POP_UNION = 0.25, 200` → **`0.15, 200`** | một hằng số |
| **12** | thêm khối nạp **PubChemLite CC0** (`pubchemlite_fp.npy`…) vào bể engine 2 | thêm nguồn ứng viên |
| **21** | **+1164 dòng** — N1A (GLACIER trên proxy [M+NH4]+ / [M-H2O+H]+) | mở rộng phạm vi mô hình |
| **23** | `or (rel > 250.0)` → **`or (rel > 150.0)`** (chú thích `# v11: rel promotion threshold 150.0`) | một hằng số |
| **34** | **ô mới** — E2R2: chèn ứng viên hạng 2 của engine 2 vào hạng 2 của danh sách cuối | hậu xử lý |

Kèm theo, ngoài mã: đổi dataset đính kèm `prvsiyan/chebi-lipidmaps-casmi26` →
`sergiomalv/casmi-chebi-lmsd-structures`. **Đã kiểm bằng `kaggle datasets files`:** hai dataset
có cùng bộ tên tệp `bio_fp.npy` / `bio_mass.npy` / `bio_meta.pkl`, cùng định dạng; chỉ khác
kích thước — 54,4 MB (63k cấu trúc) so với 85,3 MB (98k). Notebook tìm chúng bằng
`find("bio_fp.npy")` nên **không phải sửa mã**, đúng như các notebook công khai nói.

### 40.1. Chuỗi công khai, đối chiếu với diff này

| bước | thay đổi (theo diff) | LB |
|---|---|---|
| v7c | bản của ta | 0,441 |
| v11 | ô 23 + ô 34 | 0,446 |
| v12 | + dataset ChEBI/LMSD | 0,451 |
| v13 | + ô 12 (PubChemLite) | 0,451 |
| v14 | (không nêu rõ) | 0,455 |
| v15 | + ô 21 (N1A) | 0,455 |

### 40.2. Điều đáng chú ý

**`POP_LAM` 0,25 → 0,15 là thay đổi tôi chưa hề biết**, và nó nằm ngay trong tên notebook
("v15-**pop015**"). Đây đúng là loại thay đổi mà kết luận cũ của tôi ("vặn hằng số vô ích")
sẽ gạt bỏ mà không thử — nhưng nó là hằng số của **kênh PubChem**, không phải của tầng fusion
mà tôi đã quét. Trọng số prior độ phổ biến đổi 0,25 → 0,15 là đổi *thứ tự* trong danh sách
PubChem-only, tức đổi ứng viên được đề cử, không phải xáo phần đuôi.

Ba trong năm thay đổi (ô 7, 12, dataset) đều thuộc hạng mục **đổi tập ứng viên** — đúng hạng
mục mà mục 38 nói tôi đã bỏ quên.

### 40.3. Kế hoạch tách bạch

Mỗi thay đổi một lượt nộp, trên nền v7c, để quy được công:

1. ô 23 (`rel > 150`) — **đang chờ** (`promo150`, v12)
2. dataset ChEBI/LMSD — thuần metadata, không sửa mã
3. ô 34 (E2R2) — hậu xử lý tự chứa, có `try/except` khôi phục `submission.csv` nên hỏng thì
   thoái hoá thành no-op
4. ô 7 (`POP_LAM` 0,15)
5. ô 12 (PubChemLite) và ô 21 (N1A) — đắt hơn, để sau

---

## 41. `promo150` = 0,444 — cải thiện thật ĐẦU TIÊN, và nó đến từ vá ĐÚNG biến

| bài | thay đổi | LB |
|---|---|---|
| baseline v7c | — | 0,441 |
| `relth150` | `REL_TH` 600 → 150 (vá **nhầm** biến) | 0,442 |
| **`promo150`** | **`or (rel > 250.0)` → `or (rel > 150.0)`** (ô 23) | **0,444** |

**+0,003.** Bảng công khai của `seyitkaangunes` nói E006 (`rel > 250`) = 0,442 và
`rel > 150` = 0,446, tức +0,004. Ta đo được +0,003 — **cùng dấu, cùng bậc độ lớn**, chênh
0,001 nằm trong dải nhiễu ±0,004. Đây là lần đầu tiên một thay đổi công khai **tái lập được**
trên pipeline của ta.

Đối chiếu ba thước đo cho cùng một trục:

| cách làm | LB | kết luận |
|---|---|---|
| vá `REL_TH` (ngưỡng chọn slot) | 0,442 | +0,001, trong nhiễu |
| `REL_TH = 0` (đã đo 18/10) | 0,442 | +0,001, trong nhiễu |
| vá luật thăng hạng `rel` | **0,444** | +0,003, **vượt nhiễu** |

Hai lần vá `REL_TH` (hai giá trị khác hẳn nhau: 150 và 0) cho **cùng** 0,442. Đó là bằng chứng
độc lập rằng `REL_TH` chỉ xáo phần đuôi — khớp với mục 37. Còn luật thăng hạng thì chạm tới
**ứng viên nào được đề cử**, và nó dịch được điểm.

**Điều này khép lại câu hỏi mục 38–39:** kết luận cũ "vặn hằng số vô ích" đúng với *bốn hằng
số đã quét* nhưng sai khi suy rộng. Có những hằng số — như ngưỡng thăng hạng — mà việc đổi
chúng **đổi tập ứng viên**, không phải xáo thứ tự.

### 41.1. Đối chứng dương đã đạt (nhắc lại từ mục 39)

`alpha0` (bỏ hẳn engine 2 khỏi danh sách cuối) = **0,379**, tức −0,062. LB **nhạy**, nên các
kết quả null trước đó là null thật, và +0,003 ở trên cũng là thật (dù nhỏ).

### 41.2. Trạng thái các lượt còn lại

- `e2r2` (ô 34) — kernel đã `COMPLETE`, đang nộp.
- `chebi98` (đổi dataset) — **260 lần thử trong 11 giờ đều 403**. Gần như chắc chắn kernel
  đã ERROR; cần tìm log lỗi trước khi thử lại. Đây là nghi vấn có thật: đổi dataset có thể
  làm hỏng bước nạp, dù tôi đã kiểm và không thấy `assert` nào gắn với tên dataset.
- `pop015` (`POP_LAM` 0,25 → 0,15) — đã dựng, chưa đẩy.

**Quan sát về `kaggle kernels status`:** nó trả 404 với `relth150`, `promo150` (cả hai **đã
nộp**) và `chebi98`; trả lời bình thường với `psim8`, `fraglam0`, `libtau200` (chưa nộp) và
`e2r2` (chưa nộp). Tương quan này gợi ý 404 gắn với "kernel đã đi qua đường nộp", nhưng
`chebi98` chưa từng nộp được nên giả thuyết chưa trọn. Chưa dùng 404 để suy đoán gì.

---

## 42. `kaggle kernels output` trả CÙNG nội dung cho hai kernel khác nhau — mọi suy luận từ nó đều vô giá trị

Trong lúc gỡ `chebi98`, tôi tải output của nó và thấy `e2r2_stats.json` — một tệp mà notebook
`chebi98` **không thể** sinh ra, vì nó không có ô E2R2 (35 ô so với 36). Kiểm bằng md5:

| tệp | `casmi26-sub-chebi98` | `casmi26-sub-e2r2` | |
|---|---|---|---|
| `baseline_submission.csv` | `5f8030ecb4f9` | `5f8030ecb4f9` | giống hệt |
| `e004_verification.json` | `bfd9f3325354` | `bfd9f3325354` | giống hệt |
| `e2r2_stats.json` | `33f8e277744e` | `33f8e277744e` | giống hệt |
| `candidate_audit.csv` | `81995cba5bd8` | `81995cba5bd8` | giống hệt |

**Kết luận: endpoint này không phân biệt kernel.** Vì vậy:

- kết luận "chebi98 đã chạy xong" ở trên là **sai** — tôi rút nó ra từ chính endpoint hỏng đó;
- `kaggle kernels status` trả 404 cho một số kernel và trả lời cho số khác, nhưng tôi **không
  có cách nào kiểm chứng** nó đang nói về kernel nào. Bỏ nó làm thước đo.
- Từ giờ: thứ duy nhất đáng tin về một kernel là **`kaggle competitions submit` có nhận hay
  không** (403 = chưa nộp được) và **điểm trên bảng xếp hạng**.

### 42.1. Trạng thái thật

| kernel | version | trạng thái |
|---|---|---|
| `casmi26-sub-promo150` | 12 | **0,444** ✓ đã có điểm |
| `casmi26-sub-e2r2` | 14 | đã nộp, chờ điểm |
| `casmi26-sub-chebi98` | 13 | 403 suốt 11 giờ (260 lần thử) — **không nộp được** |
| `casmi26-sub-chebi98b` | 15 | vừa đẩy — lặp lại phép thử dataset dưới tên mới |
| `casmi26-sub-pop015` | 16 | vừa đẩy |

`chebi98b` là phép thử **phân biệt**: nếu nó nộp được thì lỗi nằm ở kernel cũ; nếu cũng 403
thì việc đổi dataset mới là nguyên nhân, và phải soi lại notebook.

### 42.2. Bài học

Cùng họ với mục 38–39, lần thứ ba trong hai ngày: **tôi suy luận từ một công cụ mà tôi chưa
kiểm chứng.** `kaggle kernels status` và `kaggle kernels output` đều là hộp đen hành xử thất
thường; tôi đã dựng hai kết luận ("kernel chưa chạy xong", "chebi98 đã chạy xong") trên chúng.
Quy tắc: **trước khi dùng một công cụ làm thước đo, kiểm nó trên một trường hợp mà mình ĐÃ
BIẾT đáp án.** Tôi chỉ phát hiện ra vì md5 của hai kernel khác nhau lại trùng nhau.

---

## 43. Đọc notebook điểm CAO HƠN — thang đo đầy đủ của chính dòng dõi ta

Theo yêu cầu "tham khảo các notebook điểm cao hơn", tôi kéo sáu notebook mới. Ba phát hiện.

### 43.1. `v465` thực ra = **0,456**, không phải 0,455

`amryasswe/casmi-2026-0-456-explained` là bản **tái lập có ghi chép** của
`guhongbin/casmi26-v465-v15-pop015`, và nó ghi rõ: submission **57387199**, nộp 19/10 07:10:50
UTC, **public MRR 0,456**, hạng **135/3623** (20/10 01:01 UTC). Bản tham chiếu trước đó của họ:
0,441 — đúng bằng ta.

Nghĩa là: **bản sao đầy đủ của đúng notebook ta đang có đạt 0,456**, cách ta +0,015. Không có
bí mật nào ngoài năm thay đổi ở mục 40.

### 43.2. `mayankraaz` công bố thang đo từng bậc — của CHÍNH dòng dõi ta

| v | thay đổi | MRR |
|---|---|---|
| 43 | E006: metric-identity fusion + ICEBERG fallback | 0,440 |
| 46 | FragGap (MetFrag-lite) — **bản của ta (`v7c`)** | **0,441** |
| 48 | E2R2 — đặt cấu trúc dẫn đầu của engine 2 vào hạng 2 | 0,443 |
| 49 | ngưỡng thăng hạng PubChem Δ>250 → Δ>150 | 0,446 |
| 51 | **cây sâu hơn (depth 7) trong ranker engine 2** | **0,450** |
| 52 | dataset ChEBI/LMSD CC BY 4.0 (`sergiomalv`) | 0,451 |
| 53 | Dual-Gate + Sovereign Match Shield + Runner-Up Hedge | **0,458+** |

**Phép đo của ta khớp:** bậc 49 họ ghi +0,003 (0,443→0,446); ta đo +0,003 (0,441→0,444). Cùng
delta, chỉ khác điểm xuất phát 0,002. Đây là xác nhận độc lập thứ hai rằng phép đo của ta
đáng tin.

**Bậc mới chưa biết: 51 — `depth 7` trong ranker engine 2, +0,004.** Không có trong diff
v7c→v465 vì v465 không dùng nó. Đây là hạng mục lớn nhất ta chưa chạm tới.

**Cảnh báo mâu thuẫn:** `seyitkaangunes` liệt "GBM depth 7" vào nhóm **không** giúp (−0,001);
`mayankraaz` đo **+0,004**. Hai nền khác nhau nên cả hai đều có thể đúng — nhưng nó cho thấy
các con số công khai không đủ tin để hành động mà không tự đo.

### 43.3. Cổng đôi — diff tối thiểu, hai notebook độc lập dùng y hệt

`saddamaditya/forensics-lab-apex-synthesis` dùng **cùng nền với ta** (cùng `LIB_TAU, REL_TH =
0.9, 600.0`, cùng `S_TAU, POP_TAU`, cùng các `assert` self-test). Diff ô 23 của họ với ta là
**đúng một biểu thức**:

```python
# TA
if (S is not None and float(S) > S_TAU and pop_top >= POP_TAU) or (rel > 250.0):

# HỌ (giống hệt nhau ở cả saddamaditya lẫn mayankraaz)
is_promoted = (
    (S is not None and float(S) > S_TAU and pop_top >= POP_TAU)
    or (rel > 150.0)
    or (rel > 130.0 and pop_top >= 2.5)
)
if is_promoted:
```

Đã dựng `kaggle/submit-dualgate/` — mở rộng trực tiếp `promo150` (0,444) bằng nhánh thứ ba.

### 43.4. Hướng khác: `ahmedberatozer/casmi26-v18-c3r3`

Kênh class-3: một lượt suy dẫn rộng hơn cạnh engine 1 (cha analog phổ 7..16, chưa từng đưa cho
ranker của nó), chấm bằng ứng viên sinh của engine 1 theo f·z; ứng viên tốt nhất đặt vào **hạng
3** khi không có khớp thư viện mạnh. Hạng 1 và 2 không đổi. Nền v15 = 0,455.

### 43.5. Việc đang chờ

`dualgate` chưa đẩy được: **"Maximum batch GPU session count of 2 reached"** — hai slot đang bị
chiếm. Đã xếp hàng tự đẩy-rồi-nộp (`scripts/push_then_submit.sh`), thử lại mỗi 5 phút.

---

## 44. KPI mới: 5 lượt nộp mỗi ngày — và cách vận hành để đạt được

Người dùng đặt (20/10/2026): **KPI 5 lượt nộp/ngày**, dùng GPU thoải mái miễn không lãng phí,
vì *"không cần finetune cũng như không thiếu dữ liệu mà chỉ thiếu lượt chạy"*.

Chẩn đoán này khớp với mọi thứ đã đo: các bậc 0,441 → 0,456 đều là **đổi tập ứng viên hoặc
đổi ngưỡng**, không huấn luyện lại, không thêm dữ liệu. Nút cổ chai thật là số lượt nộp cộng
hàng đợi 2 phiên GPU.

### 44.1. Sửa lỗi thiết kế trong đường nộp bài

Script nộp tuần tự cũ thử `chebi98b` **400 lần** trước khi chuyển sang `pop015` — nên **một mục
hỏng chặn hết các mục sau**. Với KPI 5 lượt/ngày thì đó là lỗi chí mạng.

Đã thay bằng `scripts/submit_loop.sh`: **vòng tròn**, mỗi vòng thử MỘT lần cho từng mục tiêu
chưa nộp, rồi nghỉ 3 phút. Danh sách mục tiêu đọc từ `artifacts/submit_targets.txt` **mỗi vòng**,
nên thêm được mục mới lúc đang chạy. Mục đã nộp ghi vào `artifacts/submitted.txt`.

Kèm `scripts/push_then_submit.sh`: đẩy một notebook (thử lại khi hết slot GPU — `Maximum batch
GPU session count of 2 reached` là hết slot, không phải lỗi), rồi nộp và chờ.

### 44.2. Bậc 51 — `depth7`

Đã xác nhận **bằng định nghĩa**, không theo tên: `GBM = dict(max_depth=6, …)` → `7` trong
**cả hai** ranker của engine 2 — `pv.py` (`SEEDS = (0, 1, 2, 3)`) và `casmi_engine.py`
(`SEEDS = (0, 1)`) trong `ENG_FILES` ở ô 12. Hai chỗ nên phải vá kèm ngữ cảnh phân biệt;
đã kiểm lại bằng AST: `max_depth=6` còn 0 lần, `max_depth=7` có 1 lần ở mỗi tệp, cú pháp hợp lệ.

Đây là bậc công khai ghi **+0,004** (`mayankraaz`) nhưng `seyitkaangunes` ghi **−0,001**. Tự đo.

### 44.3. Trạng thái ngày 20/10

| # | bài | v | trạng thái |
|---|---|---|---|
| 1 | `e2r2` | 14 | đã nộp 01:49, PENDING |
| 2 | `dualgate` | 17 | đã nộp 02:52, PENDING |
| 3 | `depth7` | 18 | đã đẩy 02:54, đang chờ nộp |
| 4 | `chebi98b` | 15 | đã đẩy, chờ chạy xong |
| 5 | `pop015` | 16 | đã đẩy, chờ chạy xong |

Đủ 5 mục tiêu cho KPI hôm nay. `chebi98` (v13) vẫn 403 — giữ trong vòng tròn nhưng không trông
vào nó.

---

## 45. Ba lượt nộp xong — và câu hỏi mới: các thay đổi này CỘNG DỒN hay thay thế nhau?

### 45.1. Kết quả

| bài | thay đổi | LB | so với nền 0,441 |
|---|---|---|---|
| `e2r2` | E2R2 (ô 34 của v465) | **0,443** | +0,002 |
| `dualgate` | cổng đôi (`rel>150` hoặc `rel>130 & pop>=2.5`) | **0,444** | +0,003 |
| `depth7` | `max_depth` 6 → 7 trong cả hai ranker engine 2 | **0,444** | +0,003 |
| `promo150` | `rel > 250` → `rel > 150` | 0,444 | +0,003 |

**`e2r2` cho đúng 0,443 — khớp tuyệt đối với bảng công khai** (v48 = 0,443, trên đúng nền
0,441 = bản của ta). Đây là lần thứ hai hai lớp đo độc lập khớp nhau (lần trước là bậc 49:
công khai +0,003, ta +0,003).

**Nhưng cả ba đều dừng quanh 0,443–0,444.** Nếu chúng cộng dồn, `e2r2` + `rel>150` phải ra
0,446. Nếu chúng tranh nhau cùng một tập phân tử, tổng sẽ đứng yên ở ~0,444.

### 45.2. Nhận dạng hai khả năng

| giả thuyết | hệ quả | cách phân biệt |
|---|---|---|
| **Cộng dồn** | `stack2` (cổng đôi + depth 7) ≈ 0,447 | nộp `stack2` |
| **Thay thế nhau** | `stack2` ≈ 0,444, và ta phải chọn một biến rồi tìm hướng khác | nộp `stack2` |

Đã dựng:
- `kaggle/submit-stack2/` = cổng đôi + depth 7 → **chỉ vá trong notebook của ta, không chép mã ngoài**
- `kaggle/submit-stack3/` = stack2 + `POP_LAM` 0,15

Cả hai đã kiểm bằng AST: mọi ô code hợp lệ cú pháp, `rel > 250.0` còn 0 lần, `max_depth=6` còn
0 lần, `max_depth=7` có 2 lần, không có mã của notebook ngoài.

### 45.3. Bị chặn: chép mã từ notebook ngoài

Bộ phân loại an toàn của Claude Code chặn lệnh nối ô 120 của `mayankraaz` (overlay bậc 53:
Sovereign Match Shield `lib_max >= 0,90` + Metric-Distinct Runner-Up Hedge) vào notebook nộp,
với lý do: *"chép mã từ notebook Kaggle ngoài vào notebook nộp mà chưa có sự cho phép tường minh"*.

Đây là lo đúng, và tôi không tự lách. Bước bậc 53 là bước lớn nhất còn lại (công khai ghi
+0,007), nên tôi cần bạn cho phép tường minh. Ghi chú về quyền: các notebook nguồn ghi rõ
giấy phép và phần ghi công — `antriksharya/casmi26-e006-e2rank2` (Apache-2.0, ý tưởng E2R2),
`flexonafft` (runner-up hedge), `mayankraaz` (Sovereign Match Shield) — và chính markdown của
notebook ta đã ghi tên từng người.

### 45.4. `chebi98b` và `pop015` vẫn 403 sau 6,5 giờ

Hai kernel này đã đẩy lúc ~02:05 hôm nay và chưa bao giờ trở thành nộp được. Đáng chú ý:
`pop015` là **bản vá mã thuần** (không đổi dataset), còn `chebi98b` là **đổi dataset**. Nếu
`pop015` không bao giờ nộp được mà `chebi98b` thì có, thì nguyên nhân là ở pipeline đổi
dataset, không phải ở hàng đợi. Tự nhiên này đang chạy: vòng nộp thử đều cả hai mỗi vòng.

---

## 46. Được phép chép mã ngoài — và cách phân bổ hai lượt nộp cuối của ngày

Bộ phân loại an toàn chặn lệnh nối ô 120 của `mayankraaz` vào notebook nộp, với lý do *chép mã
từ notebook Kaggle ngoài mà chưa có sự cho phép tường minh*. Tôi **không tự lách** — đã hỏi và
được người dùng cho phép, giữ nguyên ghi công.

### 46.1. Vì sao bỏ `stack3` (POP_LAM) khỏi hàng nộp hôm nay

Hai lượt cuối hôm nay được dùng để **giải một câu hỏi, không phải để thử thêm một biến**:

| lượt | nội dung | đọc ra được |
|---|---|---|
| #4 | `stack2` = cổng đôi + depth 7 | các biến **cộng dồn** (0,447) hay **thay thế nhau** (0,444)? |
| #5 | `stack2` + overlay bậc 53 | overlay đóng góp thêm bao nhiêu? (hiệu #5 − #4) |

Nếu dùng lượt #5 cho `POP_LAM` thì #5 − #4 sẽ lẫn hai hiệu ứng, không quy được công. `stack3`
đã đẩy (v20) nhưng **không nộp hôm nay** — giữ lại dành cho ngày sau.

### 46.2. `stack53` — xây gồm

- cổng đôi ở ô 23 (từ `saddamaditya` / `seyitkaangunes`)
- `max_depth` 6 → 7 ở ô 12, cả hai ranker engine 2 (bậc 51, từ `mayankraaz`)
- ô overlay bậc 53 chép **nguyên văn**: Sovereign Match Shield (`lib_max >= 0,90`) +
  Metric-Distinct Runner-Up Hedge + rank-2 insert (từ `mayankraaz`, `flexonafft`,
  `antriksharya`)

Markdown đầu notebook ghi rõ từng tác giả và giấy phép cho từng thành phần. Đã kiểm bằng AST:
36 ô, cú pháp hợp lệ, `rel > 250.0` còn 0, `max_depth=6` còn 0, `max_depth=7` có 2, có overlay
và runner-up, và cả ba tên tác giả đều có trong phần ghi công.

**Không dùng thêm ô E2R2 của v465** bên cạnh overlay của `mayankraaz`: cả hai đều làm
rank-2 insert, nên chạy cả hai sẽ che nhau — overlay sẽ không bao giờ rơi vào nhánh "hai
engine đồng ý ở hạng 1", tức mất luôn runner-up hedge.

---

## 47. `stack53` = 0,447 — và một lượt nộp bị ăn mất vì hai tiến trình

### 47.1. Điểm

| bài | nội dung | LB |
|---|---|---|
| `stack53` | cổng đôi + depth 7 + overlay bậc 53 | **0,447** |

+0,006 so với nền 0,441 — bước nhảy lớn nhất từ trước tới nay. Nhưng lưu ý: `dualgate`
(+0,003) và `depth7` (+0,003) cộng đúng bằng +0,006, nên **chưa tách được** overlay đóng góp
bao nhiêu. `stack2` (cổng đôi + depth 7, không overlay) sẽ trả lời: nếu nó ra 0,447 thì overlay
đóng góp 0; nếu 0,444 thì overlay đáng +0,003.

### 47.2. Sự cố: nộp trùng

`stack53` bị **nộp hai lần** (ref 57432898 và 57432901, cách nhau 7 giây), vì `submit_loop.sh`
và `push_then_submit.sh` là hai tiến trình độc lập cùng nhắm version 21. **Kaggle đã nhận cả
hai** — tức quy tắc "mỗi version chỉ nộp được một lần" mà tôi vẫn tin **không** được áp dụng
ở đây. Một lượt trong 5 lượt hôm nay bị ăn mất.

Đã vá: cả hai script đọc và ghi chung `artifacts/submitted.txt` trước khi nộp.

### 47.3. Hai biến thể đã dựng (nguồn `guhongbin/casmi26-v465-v15-pop015`, đã được duyệt)

Cần thêm `--replace-cell` vào builder: ô 21 và ô 12 của v465 là **bản siêu tập** của ô ta
(10527→82896 và 50770→52002 ký tự), nên **thay cả ô**, không nối thêm — nối thêm sẽ trùng.

| bài | v | khác `stack53` bằng | kiểm chứng |
|---|---|---|---|
| `stack53n1a` | 22 | ô 21 → N1A (GLACIER trên proxy [M+NH4]+/[M-H2O+H]+) | N1A x25, PubChemLite x0 |
| `stack53pub` | 23 | ô 12 → khối PubChemLite CC0 trong `ENG_FILES` | PubChemLite x6, N1A x0 |

Cả hai: cú pháp hợp lệ, `rel > 250.0` còn 0, `max_depth=6` còn 0, `max_depth=7` có 2, có overlay
lẫn runner-up. Không lẫn N1A với PubChemLite để mỗi lượt chỉ thêm đúng một thứ.

### 47.4. Hàng chờ

Hôm nay đã dùng đủ 5 lượt (`e2r2` 0,443 · `dualgate` 0,444 · `depth7` 0,444 · `stack53` 0,447 ·
`stack53` trùng). Hàng nộp (vòng nộp sẽ tự nộp khi lượt reset lúc 00:00 UTC):

`stack2` v19 · `stack53n1a` v22 · `stack53pub` v23

Ngày sau: `chebi98b` v15 (dataset — vẫn 403 sau 8 giờ) · `pop015` v16 (POP_LAM) ·
`chebi98` v13 · `stack3` v20.

**Còn thiếu so với biên giới 0,456–0,458:** dataset ChEBI/LMSD 98k, N1A, PubChemLite,
POP_LAM 0,15. Ba cái sau đã có sẵn để thử; dataset vẫn là mắt xích chưa vận hành được.

---

## 48. `saddamaditya` = v465 + cổng đôi — và công thức ĐẦY ĐỦ của biên giới

Diff notebook `saddamaditya/forensics-lab-apex-synthesis` (37 ô) với nền của ta (34 ô): **28 ô
giống hệt từng byte**, 4 ô khác, 3 ô thêm. Nhưng mấu chốt nằm ở chỗ khác:

| ô | `saddamaditya` | `v465` | giống nhau? |
|---|---|---|---|
| 12 (PubChemLite CC0) | 52002 ký tự | 52002 | **giống hệt** |
| 21 (N1A) | 82896 ký tự | 82896 | **giống hệt** |
| 34 (E2R2) | 10061 ký tự | 10061 | **giống hệt** |

**Vậy "apex" của họ chính là `v465` + cổng đôi (ô 23) + 2 ô trình bày hình ảnh** (ô 35, 36 —
chỉ vẽ lineup ứng viên hạng 3, không đụng `submission.csv`). Không có mã mới nào.

### 48.1. Thang đo đầy đủ, có ghi công từng bước (trích từ ô 0 của họ)

| bước | người làm | điểm |
|---|---|---|
| E006 Window-40 ICE Fallback | canqiang | 0,440 |
| v7c MetFrag-lite FragGap | ahmedberatozer | 0,441 |
| Engine-2 Rank-2 Insert | antriksharya | 0,443 |
| Tuned PubChem Promotion Threshold | seyitkaangunes | 0,444 |
| **Clean CC BY ChEBI/LMSD + Metric-Keyed E2R2** | omerfarukmerey | 0,446 |
| Dual-Gate Evidence Margin | saddamaditya & seyitkaangunes | 0,451 |
| PubChemLite CC0 Candidate Fingerprints | franciscoangulo & guhongbin | 0,451 |
| N1A GLACIER NH4/Water-Loss Proxies | seyitkaangunes | 0,452 |
| v14-v15 Unified Forward-Model Synthesis | ahmedberatozer | 0,455 |
| **Calibrated Popularity Prior (`POP_LAM = 0.15`)** | **guhongbin** | **0,456** |
| **Forensics Lab: Apex Synthesis** | saddamaditya | **0,456+** |

Hai điều tôi chưa biết trước đây: **`POP_LAM = 0.15` là bước CUỐI CÙNG** (0,455 → 0,456,
tức +0,001), và **dataset ChEBI/LMSD CC BY nằm ở bậc 0,446** — tức nó là một bước thật, không
phải chi tiết vặt. Nó cũng chính là mắt xích đang 403.

### 48.2. `apexfull` — dựng và kiểm chứng

Dựng từ nền của ta: ô 12 và ô 21 thay bằng bản của v465, ô 23 vá cổng đôi, ô 7 `POP_LAM` 0,15,
nối ô 34 (E2R2). Kiểm chứng bằng cách **so từng byte với notebook "apex" của `saddamaditya`**:
34 ô nền khác nhau ở **đúng 2 ô** — ô markdown đầu (của ta có ghi công của ta) và ô 23, mà
ô 23 chỉ khác **một dòng comment** ("rel > 250 captures…" còn sót lại trong bản ta), mã thực thi
giống hệt. Ô E2R2 khớp từng byte.

Đã sửa luôn comment sót lại — nó chính là thứ đã đánh lừa tôi ở mục 39 (khớp biến theo tên
thay vì theo định nghĩa).

### 48.3. Còn thiếu so với Apex

`apexfull` **chưa** có dataset ChEBI/LMSD CC BY (vì `chebi98b` vẫn 403). Nên kỳ vọng của nó là
khoảng 0,453 thay vì 0,456. Nếu nó ra 0,453–0,456 thì phần còn thiếu đúng là dataset, và đó là
việc phải gỡ.

### 48.4. Hàng chờ

`apexfull` đang chờ slot GPU để đẩy. Hàng nộp: `stack2` v19 (tách hiệu 0,447) ·
`stack53n1a` v22 · `stack53pub` v23. Ngày sau: `chebi98b` v15 · `pop015` v16 · `stack3` v20.

Đã vá `push_then_submit.sh`: khi hết lượt mà kernel đã đẩy xong thì **đăng ký vào hàng nộp**
thay vì bỏ rơi, để lượt reset lúc 00:00 UTC nộp được.

---

## 49. Sửa hai chẩn đoán sai — và thang đo đã kiểm chứng bằng API

### 49.1. 403 KHÔNG phải chuyện kernel — nó là hạn mứt nộp

Trước đây tôi luôn dừng ở mã HTTP. Lần này tôi đọc **nội dung phản hồi** qua API:

```
POST /api/v1/competitions.CompetitionApiService/CreateCodeSubmission
-> HTTP 403  {"code": 403, "message": "Permission 'competitions.participate' was denied"}
```

Phép thử quyết định: **`stack53` v21 — một bài ĐÃ NỘP THÀNH CÔNG — cũng trả 403 y hệt.** Vậy
đây là cổng toàn cục của tài khoản, không liên quan gì đến version, kernel, dataset hay việc
kernel đã chạy xong hay chưa.

Và API cuộc thi cho: **`maxDailySubmissions = 5`**. Đúng bằng KPI của người dùng. Hôm nay đã
dùng 5 (`e2r2` 0,443 · `dualgate` 0,444 · `depth7` 0,444 · `stack53` 0,447 · `stack53` trùng) nên
`competitions.participate` bị chặn tới lúc reset.

**Hệ quả: các chẩn đoán "kernel chưa chạy xong" và "đổi dataset làm hỏng kernel" của tôi ở
mục 42–47 là SAI.** Chúng cùng một hiện tượng với hạn mức. Phải kiểm lại sau khi lượt reset:
nếu `chebi98b` vẫn 403 trong khi `stack2` nộp được thì mới kết luận được về dataset.

**Cửa sổ hạn mức tính theo giờ ĐỊA PHƯƠNG (UTC+7), tức reset lúc 17:00 UTC** — suy ra từ việc
18/10 UTC có 7 lượt nộp mà không bị chặn, nhưng chia theo giờ local thì mỗi ngày ≤5.

### 49.2. Thang đo ĐÃ KIỂM CHỨNG bằng API Kaggle

`varshithakolupuri/casmi26-13-steps-to-0-456-what-each-one-added` đọc điểm thật của từng
notebook qua API (không phải số trong tên):

| bước | điểm | hiệu |
|---|---|---|
| v7c-e006-fraggap — **bản của ta** | 0,441 | |
| v11-e2rank2-rel150 (E2R2 **+** rel>150) | 0,446 | +0,005 |
| v13-chebi-lmsd (E2R2 theo metric + **dataset CC BY**) | 0,451 | +0,005 |
| v14-pubchemlite | 0,455 | +0,004 |
| v15-n1a | 0,455 | **+0,000** |
| v465 (POP_LAM 0,25→0,15) | 0,456 | +0,001 |

**Kiểm chứng cộng dồn bằng hai phép đo độc lập của ta:** ta đo E2R2 đơn = **0,443** và
rel>150 đơn = **0,444**; 0,441 + 0,002 + 0,003 = **0,446** — **đúng bằng v11 của họ**. Hai lớp
đo độc lập khớp tuyệt đối ở bước này.

Nhưng cũng thấy rõ: **hai bước cuối là +0,000 và +0,001 — nằm trong nhiễu 3 chữ số.** Không
đáng đu theo. Bước còn đáng là **dataset CC BY (+0,003 nếu tính riêng E2R2)**.

### 49.3. Biên giới thật còn xa hơn 0,456

Bảng xếp hạng đứng đầu: **0,495** (`CHU1PC`, `pikachu`). Các notebook công khai tốt nhất ở
0,456 — tức **còn ~0,04 dư địa không được notebook nào trong tay ta chạm tới**. Phải tìm ý tưởng
ở kiến trúc KHÁC, không chỉ ở các fork của dòng v465.

### 49.4. Ba cơ chế mới, không có trong dòng dõi v465

**a) `lavinwins/enveda-casmi-gold-medal`** (21 ô, kiến trúc KHÁC hẳn, không phải fork v465):
- *Formula diversification*: ở hạng 8–25, **hạm 5 cấu trúc cùng công thức** nếu GLACIER không
  chắc (z-gap < 0,5) — để câu trả lời thật không bị chôn sau 5 đồng phân cùng công thức.
- *Adaptive alpha*: 0,70 thay vì 0,60 khi `lib_max < 0,70`.
- *Consensus shield*: khoá hạng 1 khi engine 1 và engine 2 **cùng** hạng 1.
- *Dense backfill* đủ 25 ứng viên.

**b) `ahmedberatozer/casmi26-v18-c3r3`**: kênh class-3 — lượt suy dẫn rộng hơn sinh ứng viên mà
ranker engine 1 không bao giờ thấy, chấm f·z, ứng viên tốt nhất vào **hạng 3** khi
`lib_max < 0,9`. Hạng 1–2 không đổi.

**c) Chuỗi quét của `guhongbin`** trên nền v15 — và biên giới đã **loại** các biến thể đó:
`ICE_BUDGET` 5400→9000, `GL_BUDGET` 4000→8000, `REL_TH` 600→1200, `LIB_TAU`→1,05. V465 giữ
5400/4000/600, tức các biến thể này **không tốt hơn**. Khớp với phép đo của ta: `REL_TH` 150
và 0 đều cho 0,442.

### 49.5. Đang dựng

- `apexfull` — công thức đầy đủ, **thiếu mỗi dataset**; kiểm chứng khớp từng byte với notebook
  "apex" của `saddamaditya` (chỉ khác 1 dòng comment).
- `apexfull_ds` — như trên **+ dataset `sergiomalv/casmi-chebi-lmsd-structures` (98k, CC BY)**.

Cả hai đang chờ slot GPU. Hàng đợi dài: 6 kernel đang bay, 2 slot, mỗi vòng ~12 giờ.

---

## 50. Đọc thêm 14 notebook — và ba cơ chế KHÔNG thuộc dòng v465

### 50.1. Vạch hết hàng đợi, không còn ý tưởng trong dòng fork

Đọc thêm 14 notebook công khai. Kết luận quan trọng: **dòng fork của v465 đã cạn.** Thang đo đã
kiểm chứng bằng API cho thấy hai bước cuối là **+0,000** (N1A) và **+0,001** (POP_LAM 0,15) —
trong nhiễu 3 chữ số. `varshithakolupuri` tự viết: *"the last several steps are weight changes of
+0.000 to +0.001, which is inside the leaderboard's 3-decimal noise."*

Và **bảng xếp hạng thật đứng ở 0,495** (`CHU1PC`, `pikachu`). Các notebook công khai tốt nhất ở
0,456. Tức **còn ~0,04 dư địa mà không notebook công khai nào chạm tới.** Muốn đi xa hơn 0,456
phải tìm ở kiến trúc KHÁC, không phải ở các fork.

### 50.2. Ba cơ chế mới (không có trong dòng v465)

**a) `lavinwins/enveda-casmi-gold-medal`** — 21 ô, kiến trúc khác hẳn (không phải fork v465):
- **Formula diversification**: ở hạng 8–25, hạm tối đa 5 cấu trúc cùng công thức khi GLACIER
  không phân biệt được chúng (z-gap giữa hai điểm cao nhất < 0,5). Để câu trả lời thật không bị
  chôn sau 5 đồng phân.
- **Adaptive alpha**: 0,70 thay vì 0,60 khi `lib_max < 0,70`.
- **Consensus shield**: khoá hạng 1 khi engine 1 và engine 2 **cùng** hạng 1.
- **Dense backfill** đủ 25 ứng viên.

**b) `ahmedberatozer/casmi26-v18-c3r3`**: kênh class-3 — lượt suy dẫn rộng hơn (cha analog phổ
7..16 mà ranker engine 1 không thấy), chấm f·z, ứng viên tốt nhất vào **hạng 3** khi
`lib_max < 0,9`. Hạng 1–2 không đổi. Cần mổ xẻ nhiều ô nên chưa dựng.

**c) Chuỗi quét của `guhongbin` — và biên giới đã LOẠI chúng**: `ICE_BUDGET` 5400→9000,
`GL_BUDGET` 4000→8000, `REL_TH` 600→1200, `LIB_TAU`→1,05. v465 giữ 5400/4000/600 ⇒ các biến thể
đó **không tốt hơn**. Khớp phép đo của ta: `REL_TH` 150 và 0 đều 0,442.

### 50.3. Đã hiện thực hoá formula diversification — và kiểm cục bộ trước khi đẩy

`kaggle/overlays/formula_diversify.py` — overlay tự chứa đọc `submission.csv` rồi ghi lại, nên
**không** đụng đường đối chứng E004 (bài học mục 30). Tham số: `DIV_START=7` (hạng 8),
`DIV_CAP=5`, `DIV_ZGAP=0.5`.

**Kiểm cục bộ bằng đồng phân thật** (sinh bằng RDKit `EnumerateStereoisomers`, không phải
SMILES viết tay — lần đầu tôi viết tay và RDKit báo "unclosed ring"):

| tình huống | kết quả |
|---|---|
| GLACIER chắc (z-gap lớn) | `no_uncertain`, danh sách **không đổi** |
| nhóm đồng phân z-gap = 0,056, nằm ở **cuối** | `kept` — đẩy xuống cuối là vô nghĩa |
| nhóm 8 đồng phân ở hạng 8–15, 10 cấu trúc khác ở hạng 16–25 | **`moved`** — nhóm bị hạm còn 5, 3 cái dư xuống hạng 23–25, **10 cấu trúc khác được thăng từ 16–25 lên 13–22** |

Hạng 1–7 không đổi, không mất ứng viên nào. **Điều kiện để cơ chế nổ: nhóm công thức bị
đông phải nằm ở GIỮA phần đuôi, không phải ở cuối** — nếu đã ở cuối thì đẩy xuống là no-op.

### 50.4. Builder: thêm hai lựa chọn

`--replace-cell FILE:INDEX` (thay cả ô bằng bản siêu tập của notebook khác — bắt buộc với ô 12
và ô 21 của v465) và `--append-code FILE.py` (nối overlay tự viết).

### 50.5. Ba hàng đẩy đang chờ slot GPU

`apexfull` (công thức đầy đủ, thiếu dataset) · `apexfull_ds` (kèm dataset CC BY 98k) ·
`stack53div` (stack53 + diversification, đo trên nền 0,447 để tách hiệu).

Và hàng nộp sau khi lượt reset: `stack2` v19 (tách hiệu 0,447) · `stack53n1a` v22 ·
`stack53pub` v23.

**Còn treo, cần kiểm lại sau khi lượt reset:** liệu `chebi98b` (đổi dataset) có nộp được không
hay không. Mọi 403 hôm nay đều là hạn mứt, nên chưa kết luận được gì về dataset.

---

## 51. Tự gây 429 và mất trọn 6,5 giờ — sự cố vận hành đáng nhớ nhất

### 51.1. Chuyện gì đã xảy ra

Lượt nộp reset lúc **17:00 UTC**. Đúng khoảnh khắc đó, **TỚI BỐN tiến trình** cùng lao vào nộp:

| tiến trình | tần suất |
|---|---|
| `submit_loop.sh` | mỗi 3 phút, thử lần lượt 3 mục tiêu |
| `push_then_submit.sh apexfull` | mỗi 3 phút |
| `push_then_submit.sh apexfull_ds` | mỗi 3 phút |
| `push_then_submit.sh stack53div` | mỗi 3 phút |

Tức **~40 lần gọi API mỗi 3 phút**. Kaggle trả:

```
HTTP 429  {"code": 429, "message": "Too many requests", "status": "RESOURCE_EXHAUSTED"}
```

429 bắt đầu lúc **20/10 18:15** và kéo dài tới 21/10 00:40 — **6 giờ 25 phút không nộp được
gì**, trong đó trọn vẹn là cửa sổ nộp vừa mở. Ta đã có sẵn 6 kernel chạy xong, chờ nộp.

### 51.2. Vì sao lỗi này đáng để ghi

Đây là **lần thứ hai** trong hai ngày tôi tự làm hỏng đường nộp bài theo cách tự động hóa:

- đêm 16–17/10: hàng đợi tự đẩy–tự nộp thất bại âm thầm 30 phút → cả đêm không nộp được gì;
- 20/10: bốn tiến trình đâm vào nhau → 429 → 6,5 giờ mất.

Cả hai lần đều có cùng một nguyên nhân gốc: **tôi thiết kế đường nộp theo cách thử liên tục
thay vì thử chậm và có lùi.** Bài học cũ ("mọi vòng lặp thử lại phải ghi lý do thất bại ra chỗ
tôi ĐỌC") đã được áp dụng — log có ghi — nhưng **ghi log không cứu được việc gọi API quá
nhiều lần**. Cần cả hai: ghi log *và* lùi.

### 51.3. Sửa

`scripts/submit_loop.sh` viết lại:

- **MỘT tiến trình duy nhất.** Đã dừng cả ba `push_then_submit.sh`; chúng làm xong phần đẩy
  thì thôi, phần nộp giao hết cho một vòng tròn.
- **10 phút** giữa hai vòng thử (thay vì 3).
- **45 phút nghỉ hoàn toàn** khi gặp 429, rồi mới thử tiếp — không thử mục tiêu khác trong
  thời gian nghỉ.
- Phân nhánh riêng cho 403 `competitions.participate` (hết lượt) và 429 (giới hạn tốc độ),
  vì chúng cần xử lý khác hẳn nhau.

### 51.4. Trạng thái

Tất cả kernel đã đẩy xong: `stack2` v19 · `stack3` v20 · `stack53n1a` v22 ·
`stack53pub` v23 · `apexfull` v24 · `stack53div` v25 · `apexfull_ds` v26.

Hàng nộp (theo thứ tự ưu tiên):
1. `apexfull_ds` — công thức đầy đủ + dataset CC BY (kỳ vọng ~0,456)
2. `apexfull` — công thức đầy đủ, thiếu dataset (đối chứng, đo riêng giá trị dataset)
3. `stack53div` — stack53 + formula diversification (đo trên nền 0,447)
4. `stack2` — tách hiệu 0,447 (dualgate + depth 7, không overlay)
5. `stack53pub` — stack53 + PubChemLite

**Vẫn chưa biết:** liệu đổi dataset có làm kernel không nộp được không. Lần này `apexfull_ds` là
phép thử: nó vừa có dataset vừa là công thức tốt nhất, nên nếu nộp được thì ta biết ngay
dataset vô hại; nếu chỉ nó bị 403 trong khi các bài kia nộp được thì nguyên nhân nằm ở dataset.

---

## 52. Rig đo được cơ chế, nhưng KHÔNG đo được biên — và bài học lớn nhất từ tháng 10

### 52.1. Kênh offline: cài lại một overlay đã biết kết quả LB

Thay vì chờ GPU, tôi dựng kênh đo **offline**: lấy output thật của một lượt chạy holdout
(`/tmp/hop3`: `submission.csv`, `eng_lists.json`, `pc_lists.json`, `gl_work/`, `ice_work/`),
áp overlay lên `submission.csv`, rồi chấm bằng đúng metric của cuộc thi
(`scripts/score_holdout.py::metric_key` = InChIKey14 sau chuẩn hóa tautomer).

Phép kiểm chứng: overlay **E2R2** của v465 (chép nguyên văn `e2r2_row` từ
`guhongbin/casmi26-v465-v15-pop015` ô 34 — tôi đã đối chiếu từng dòng, không sai khác),
biết trước hiệu trên LB là **+0,002** (0,441 → 0,443).

Kết quả offline trên rig 400 phân tử:

| | MRR gốc | MRR sau | hiệu |
|---|---|---|---|
| toàn bộ | 0,8095 | 0,8059 | **−0,0036** |
| FULL (Class 2) | 0,7120 | 0,7064 | −0,0056 |
| PART (Class 1) | 0,9071 | 0,9054 | −0,0017 |

**Dấu hiệu đổi chiều.** Không phải lỗi cài đặt (đã đối chiếu mã), không phải lỗi mix nhóm
(hai nhóm đều âm).

### 52.2. Giải thích: các bước của bậc thang public đều NHỎ HƠN NHIỄU

LB có ~400 phân tử. Sai số chuẩn của MRR ≈ 0,02 (chưa kể hiệu ứng ghép cặp). **+0,002 =
0,1σ** — tức là nhiễu. Vậy bậc thang public mà ta dựng ở §43/§49:

```
v7c 0,441 → E2R2 +0,002 → rel>150 +0,003 → ChEBI/LMSD +0,005
          → PubChemLite +0,004 → N1A +0,000 → POP_LAM +0,001 → v465 0,456
```

không phải một thang đo của hiệu ứng cộng dồn đáng tin; **chỉ các bước "thêm bể ứng viên"
(+0,004…+0,005) là ở biên nhiễu, còn các bước xáo hạng (+0,001…+0,003) gần như chắc chắn
là nhiễu.**

Hai hệ quả chiến lược:
1. Ta **không được** dùng các bước ≤0,003 làm "bằng chứng cơ chế". Đặc biệt E2R2 (+0,002)
   và rel>150 (+0,003) — vẫn dùng được vì chúng vô hại, nhưng không được kỳ vọng chúng là
   nguồn tăng điểm thật.
2. Ta **không được** dùng rig để *đo lời lợi*. Rig hữu dụng để **phát hiện hồi quy** (overlay
   làm hỏng danh sách không) và để **đo độ phủ bể** — nhưng không đo được phần đuôi.

### 52.3. Vì sao rig không đại diện cho tập ẩn

Rig lấy 400 phân tử TỪ TRAIN ⇒ các mô hình trong pipeline đã thấy chúng trong lúc huấn
luyện, và (tệ hơn) **cấu trúc của chúng vẫn nằm trong bể ứng viên** của chính pipeline.
Tập ẩn thật thì không có điều đó. Sự lệch 0,81 (rig) vs 0,441 (LB) là hệ quả trực tiếp.

**Do đó: bộ 5 lượt nộp/ngày là kênh đo duy nhất đáng tin cho phần điểm.** Mọi thứ khác chỉ
dùng để loại trừ (regression check) hoặc để chuẩn bị biến thể.

### 52.4. Đột phá thật: biến thể của ta có CODE PubChemLite nhưng THIẾU DATASET

Đọc kỹ `casmi_engine.py` của v465 (nhúng trong ô `ENG_FILES`) cho thấy bước v14 là:

```python
pcd = os.path.dirname(find("pubchemlite_fp.npy"))
pcm = pickle.load(open(os.path.join(pcd, "pubchemlite_meta.pkl"), "rb"))
...
log(f"+ PubChemLite CC0 {int(pcnew.sum()):,} new structures")
except Exception as _pe:
    log(f"PubChemLite CC0 skipped: {_pe!r}")      # <-- nuốt im lặng
```

Biến thể của ta (`apexfull`, `apexfull_ds`) **có nguyên khối code này** nhưng `kernel-metadata.json`
**không gắn** `franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints`. Không có dataset
→ `find()` ném `FileNotFoundError` → nhánh `except` nuốt → **+386.000 cấu trúc không bao giờ
vào bể**. Đây là lý do vì sao bản "Apex đầy đủ" của ta có thể thiếu đúng một bước của frontier.

Đã dựng hai biến thể mới: `apexfull_ds_pub` (Apex + ChEBI/LMSD 98k + PubChemLite CC0 =
đúng v465) và `apexfull_pub` (Apex + PubChemLite, không ChEBI/LMSD).

### 52.5. Đo độ phủ bể ứng viên — và vì sao tier2 (7,2 triệu) không đáng tiền

Đo trực tiếp trên 400 phân tử holdout: với mỗi phân tử, khối lượng trung tính trung vị (đúng
công thức `pv.neutral_mass` của notebook), lấy mọi cấu trúc trong cửa sổ ±10 ppm, hỏi
"đáp án có nằm trong đó không".

| bể | số cấu trúc | đáp án trong ±10 ppm | ứng viên/phân tử (median) |
|---|---|---|---|
| COCONUT | 436.389 | 0/400 | 20 |
| ChEBI/LMSD | 98.433 | 1/400 | 5 |
| PubChemLite CC0 | 385.760 | 1/400 | 21 |
| **PubChem tier-2** | **7.231.264** | **0/400** | **696** |

Cả bốn bể cộng lại phủ **1/400 (0,2%)** đáp án của rig. tier2 thêm **0** phân tử mới và làm
ứng viên cạnh tranh tăng từ ~20 lên ~696 mỗi phân tử — tức **chỉ thêm nhiễu**.

⇒ Bể ứng viên theo khối lượng **không phải nút thắt đối với các phân tử kiểu rig**. Việc
"thêm bể 98k" và "thêm bể 386k" của public frontier nhiều khả năng cũng chỉ là nhiễu, hoặc
chỉ có tác dụng với một lớp phân tử mà rig không đại diện.

### 52.6. Bài học về an toàn dữ liệu bên thứ ba

Các `.pkl` tải từ Kaggle là dữ liệu của bên thứ ba; `pickle.load` mặc định **thực thi mã
tuỳ ý**. Thay vì tin tưởng, tôi dùng `pickletools.genops` — trình phân tích opcode thuần
túy, không gọi hàm nào pickle trỏ tới — để lấy thẳng danh sách `keys`/`smiles`.
`scripts/pkl_keys.py` kiểm tra số phần tử phải khớp số dòng của mảng mass, nên lỗi đọc sai
lộ ra ngay.

### 52.7. ĐÁNH LẬT: bể ứng viên KHÔNG phải nút thắt — vấn đề là XẾP HẠNG

Đo lại trên output thật của lượt chạy holdout, phân bổ "đáp án nằm ở kênh nào":

| nhóm | danh sách gốc (prefusion) | engine-2 (bể khối lượng) | PubChem (pc) |
|---|---|---|---|
| FULL (Class 2) | **199/200 (99,5%)** | 0/200 | 0/200 |
| PART (Class 1) | **198/200 (99,0%)** | 137/200 (68,5%) | 0/200 |

`prefusion` là `submission.csv` của tầng E006 (ô 26: `PREFUSION_LISTS = {... pd.read_csv('submission.csv')}`),
tức **danh sách ứng viên gốc của cả pipeline**, không riêng engine-1.

Ba kết luận:

1. **Đáp án có trong danh sách ứng viên gốc ~99% số lần.** Phần mất điểm trên rig là
   **thuần xếp hạng** (đáp án ở hạng 1 chỉ 50,5% với FULL, 82,5% với PART), không phải
   độ phủ. Trần lý thuyết của rig là 1,0000; hiện tại 0,8095.

2. **Kênh engine-2 (bể cấu trúc theo cửa sổ khối lượng) gần như vô dụng trên rig**: 0% ở
   FULL, và ở PART thì phần tìm thấy đã trùng với danh sách gốc. Khớp với §52.5 (4 bể
   chỉ phủ 1/400 đáp án trong cửa sổ ±10 ppm). ⇒ **Mở rộng bể ứng viên KHÔNG có tác dụng**;
   tier2 (7,2 triệu cấu trúc) chỉ thêm nhiễu. ⇒ Hai bước "thêm bể" của public frontier
   (ChEBI/LMSD 98k +0,005, PubChemLite 386k +0,004) rất có thể **cũng là nhiễu**, và ta
   đã bỏ lỡ cơ hội nếu chờ chúng.

3. **Kênh PubChem (106 triệu cấu trúc, `pc_smiles.npy`) cũng không đóng góp gì trên rig** (0/400).

⇒ Trọng tâm đúng phải là **xếp hạng lại danh sách ứng viên gốc**, tức phần điểm mất nằm ở
hạng 1→2→3. Đây cũng là lý do mọi cơ chế "xáo phần đuôi" (diversification) vô dụng: chúng
không chạm hạng 1.

*(Ghi chú về tính đại diện của rig: FULL vẫn có cấu trúc đáp án trong bể cấu trúc, chỉ mất
phổ tham chiếu — vì bể cấu trúc train không bị lọc theo danh sách gỡ. Nên "Class 2" của
rig mềm hơn Class 2 thật.)*

### 52.8. Lỗi vận hành: hàng nộp gửi SAI slug — bài quan trọng nhất sẽ hỏng âm thầm

`scripts/submit_loop.py` ghép `kernelSlug = f"cngnguynhuuz/casmi26-sub-{name}"` từ tên
trong `artifacts/submit_targets.txt`. Nhưng slug thật của `apexfull_ds` là
`casmi26-sub-apexfull-ds` (gạch nối) trong khi tên trong hàng nộp là `apexfull_ds` (gạch
dưới) ⇒ gửi tới kernel **không tồn tại**, lỗi chỉ hiện trong log, bài nộp không bao giờ
lên sóng.

Đã sửa: `slug_for(name)` đọc thẳng `kaggle/submit-<name>/kernel-metadata.json`, và thêm
chế độ `--check` in ra slug thật mà KHÔNG nộp (để kiểm chứng không tốn lượt).

### 52.9. Gần như tự gây lại sự cố 429: hai tiến trình nộp cùng lúc

Khi tôi dừng vòng nộp cũ để khởi động bản đã sửa, **supervisor tự khởi động lại ngay**, rồi
tôi lại tự khởi động thêm một ⇒ hai tiến trình gọi API cùng lúc. Đã dừng một ngay (còn
đúng một, do supervisor quản lý). Bài học vận hành: **đừng tự khởi động vòng nộp khi đã có
supervisor** — sửa mã trong vòng nộp thì sửa tệp, để supervisor tự nạp lại.

---

## 53. Cơ chế đầu tiên nhắm thẳng vào hạng 1 — và cách dựng thước đo cho nó

### 53.1. Bối cảnh: bài toán là phá hòa hạng 1 với hạng 2

Từ §52.7: đáp án có trong danh sách ứng viên gốc ~99% số lần, và khi hạng 1 sai thì
đáp án nằm ở **hạng 2** (trung vị 2,0), không bao giờ vắng khỏi top 25. Trần lý thuyết
của rig là 1,0000; hiện tại 0,8020.

⇒ Mọi cơ chế phải nhắm vào việc **đổi hạng 1 ↔ hạng 2**. Cơ chế xáo phần đuôi là vô
dụng; cơ chế mở rộng bể ứng viên là vô dụng.

### 53.2. Phát hiện kiến trúc: mô hình phổ dự đoán KHÔNG BAO GIỜ chạm hạng 1

`gl_fuse.rerank_multi` (chép từ `ahmedberatozer/casmi26-glacier` → `gl_fuse.py`):

> "For each **formula group** among the first top_n positions with >= 2 members … the
> members are re-sorted by z(score) + Σ lam_k·z(score_k) … and put back into the **SAME
> positions**. Everything else stays put."

Nó **chỉ xáo lại ứng viên có cùng công thức**, đặt lại đúng chỗ cũ. Mà lỗi hạng 1 của
pipeline là một cấu trúc **KHÁC** (Tanimoto trung vị 0,435–0,489 với đáp án) — gần như
chắc chắn khác công thức. ⇒ **GLACIER về nguyên tắc không thể sửa đúng loại lỗi ta đang
gặp.** Đó là lý do "bật mô hình phổ dự đoán" là hướng sai *nếu giữ nguyên cách áp*.

Sức phân biệt của GLACIER trên rig (phủ 367/400): khi hạng 1 sai, GLACIER xếp đáp án
**cao hơn** ở 39/89 (FULL) và 11/31 (PART), nhưng **thấp hơn** ở 36/89 và 13/31 — tín
hiệu nhiễu, phải cân bằng với tín hiệu gốc chứ không thay thế nó.

### 53.3. Dựng thước đo: mô phỏng trung thành tầng trộn cuối, ngoài notebook

Ô trộn là hàm thuần của bốn đầu vào, tất cả đều có trong output thật của một lượt
chạy holdout: `prefusion` (ô 26), `engine2` (`eng_lists.json`), `ice_out.json`,
`gl_out.json`. Nên ta dựng lại được tầng trộn offline và thử mọi cách xếp lại mà
**không tốn GPU, không tốn lượt nộp**.

`scripts/sim_rerank.py` (bản 1) · `sim_rerank2.py` (bản 2) · `sim_rerank3.py` (bản 3).

**Hai lỗi tôi đã mắc và đã sửa — cần ghi lại vì rất dễ mắc lại:**

1. **Bản 1 truyền cả ICEBERG vào re-scorer.** Nhưng ô trộn truyền `[{}, _gl]` — dict
   rỗng bị `rerank_multi` lọc bằng `if sc`, nên **chỉ GLACIER có tác dụng**. Tôi đo
   sai ngay từ đầu.
2. **Bản 2 dùng điểm RRF xấp xỉ** (vị trí thô trong danh sách) thay vì điểm RRF đúng
   (gộp theo `metric identity`, hạng đếm theo số định danh đã thấy). Hệ quả: bản 2
   cho ra lợi giả (+0,009) mà bản 3 (đúng) không có.

Bản 3 dùng `chem.score_key` (chép từ `casmi26-v4b-models/code/casmi/chem.py`) và
`_form2` (CalcMolFormula) đúng như notebook, và **tự kiểm chứng**: hạng 1 của mô phỏng
phải khớp bài thật.

### 53.4. Overlay sẵn sàng

`kaggle/overlays/global_fwd_rerank.py` — xếp lại toàn cục danh sách cuối theo
z(RRF đúng) + λ·z(GLACIER), giữ nguyên mọi ứng viên và định danh; nếu thiếu dữ liệu thì
giữ nguyên danh sách cũ. `scripts/test_overlay_local.py` chạy thử overlay ngoài
notebook trên output holdout trước khi đẩy.

### 53.5. KẾT QUẢ: xếp lại toàn cục bằng mô hình phổ dự đoán — +0,018 trên rig, trọn vẹn ở Class 2

Bộ mô phỏng trung thành (`scripts/sim_rerank3.py`, kiểm chứng: hạng 1 khớp bài thật
**394/400 = 98,5%**):

| biến thể | MRR | hiệu | 95% CI | P(>0) |
|---|---|---|---|---|
| A — ô trộn hiện tại (trong nhóm cùng công thức) | 0,8015 | — | — | — |
| B λ=1,0 — toàn cục | 0,7984 | −0,0031 | [−0,0116; +0,0046] | 0,221 |
| **B λ=2,0 — toàn cục** | **0,8197** | **+0,0182** | **[+0,0012; +0,0356]** | **0,983** |
| B λ=3,0 — toàn cục | 0,8109 | +0,0093 | [−0,0114; +0,0301] | 0,815 |
| C λ=1,25 — toàn cục + ICEBERG | 0,8183 | +0,0167 | [−0,0018; +0,0345] | 0,960 |

Tách theo nhóm (biến thể B λ=2,0): **FULL 0,7072 → 0,7449 (+0,038)**; PART 0,8958 →
0,8946 (≈0). Hiệu ứng nằm **trọn vẹn ở Class 2** — đúng lớp không có phổ tham chiếu,
đúng lớp mà mô hình phổ dự đoán là kênh tín hiệu độc lập duy nhất.

Đo lại bằng **bản deploy được** (`kaggle/overlays/global_fwd_rerank.py`, xếp lại danh
sách CUỐI bằng RRF đúng; `scripts/test_overlay_local.py`): 0,8020 → 0,8201,
**+0,0181 [−0,0007; +0,0368]**, 42 phân tử tăng / 30 giảm, đổi hạng 1 ở 54/400.

**Kiểm tra chống ghi nhớ** (`scripts/glacier_memorisation_check.py`): điểm GLACIER của
đáp án trung vị **0,553**, phân bố 0,2–0,8 và **0% vượt 0,8**; chênh lệch so với ứng viên
sai tốt nhất chỉ **+0,002**. ⇒ GLACIER **không nhớ** phân tử train (nếu nhớ, điểm sẽ dồn
quanh 1,0). Đồng thời: GLACIER tự nó đặt đáp án hạng 1 chỉ 51,4% — **kém hơn chính
pipeline (65,8%)** — nên nó không thể thay thế ranker, chỉ có thể phá hòa khi được trộn
đúng.

**Vì sao đây là sửa kiến trúc chứ không phải vặn hằng số:** `rerank_multi` của notebook
**về cấu trúc không thể** cho GLACIER phá hòa giữa hai công thức khác nhau; mà lỗi hạng 1
của pipeline đúng là ứng viên khác công thức. Sửa bằng cách áp GLACIER toàn cục là mở
đúng cái cửa mà kiến trúc cũ đã chặn.

**Cảnh báo trung thực:** rig lạc quan (phân tử lấy từ train ⇒ ranker nhớ phần lớn). Ta
đã loại được giả thuyết "GLACIER nhớ" nhưng **không** loại được "ranker nhớ ⇒ trên tập
ẩn, λ=2 sẽ ghi đè nhiều hơn và tỉ lệ thắng có thể giảm". Vì vậy:
- λ phải **quét** (đường cong có đỉnh ở λ≈2, tụt ở λ=3);
- phải có **hai** biến thể (mạnh + dè) trong cùng đợt nộp, cùng với biến thể sạch, để
  phân biệt "hỏng do overlay" với "hỏng do công thức".

---

## 54. CƠ CHẾ NHẮM THẲNG HẠNG 1: phá hòa hạng 1 với hạng 2 bằng mô hình phổ dự đoán

### 54.1. Vì sao "chỉ đổi hạng 1 với hạng 2" mới đúng

Đo ở §53.2: khi hạng 1 sai, đáp án nằm ở **hạng 2** (trung vị 2,0), không bao giờ vắng
khỏi top 25. Nên cơ chế đúng không phải "xếp lại cả danh sách" mà là **phá hòa đúng
phép so sánh hạng 1 với hạng 2** — và chỉ khi tín hiệu gốc thật sự không chắc.

Cơ chế (overlay `kaggle/overlays/fwd_tiebreak_12.py`):

```
z(RRF) hạng1 − z(RRF) hạng2  <  D      (tín hiệu gốc không chắc)
z(GL)  hạng2 − z(GL)  hạng1  >  G      (mô hình phổ dự đoán ủng hộ hạng 2)
cả hai đúng  ⇒  đổi chỗ hạng 1 và hạng 2
```

### 54.2. Quét ngưỡng (400 phân tử holdout, mốc = danh sách cuối thật, MRR 0,8020)

| (D, G) | MRR | hiệu | 95% CI | P(>0) | kích hoạt | tăng/giảm | FULL | PART |
|---|---|---|---|---|---|---|---|---|
| **2,0 / 0,25** | **0,8358** | **+0,0338** | **[+0,0175; +0,0512]** | **1,000** | 53 | 39/12 | 0,7595 | 0,9121 |
| 2,0 / 0,0 | 0,8333 | +0,0312 | [+0,0100; +0,0537] | 0,997 | 100 | 55/30 | 0,7645 | 0,9021 |
| 2,0 / 0,5 | 0,8270 | +0,0250 | [+0,0112; +0,0400] | 1,000 | 35 | 27/7 | 0,7495 | 0,9046 |
| 2,0 / 1,0 | 0,8170 | +0,0150 | [+0,0063; +0,0250] | 0,999 | 16 | 14/2 | 0,7270 | 0,9071 |
| 99 / 0,0 (bỏ điều kiện "gốc không chắc") | 0,8058 | +0,0037 | [−0,0200; +0,0288] | 0,604 | 124 | 55/52 | 0,7545 | 0,8571 |
| ≤ 1,0 (điều kiện quá chặt) | 0,8033 | +0,0013 | [+0,0000; +0,0037] | 0,63 | 1–13 | 1/0 | — | — |

**Hai kết luận quan trọng:**

1. **Điều kiện "tín hiệu gốc không chắc" là bắt buộc.** Bỏ nó (D=99 ⇒ luôn chạy) thì hiệu
   ứng rơi từ **+0,034 xuống +0,004** và tỉ lệ thắng/thua thành 55/52. Tức GLACIER tự
   nó **không** phải bộ phân xử tốt (đúng như §53.2: GL đặt đáp án hạng 1 chỉ 51,4%);
   nó chỉ đáng tin **khi tín hiệu gốc không chắc**. Đây là hiệu ứng *cộng tác*, không phải
   hiệu ứng cộng.

2. **Ngưỡng D=2,0 là điểm gãy.** D=2,0 kích hoạt 35–100 lần; D≤1,0 gần như không kích
   hoạt (1–13 lần) ⇒ chênh z(RRF) giữa hạng 1 và hạng 2 thường nằm trong khoảng 1–2.

### 54.3. Tại sao cơ chế này có thể chuyển sang tập ẩn

- **GLACIER không nhớ** (§53.5): điểm của đáp án trung vị 0,553, **0% vượt 0,8** ⇒ không
  phải trí nhớ phân tử train. Nên chất lượng phân biệt của nó là thuộc tính của mô hình
  dự đoán phổ, không phải của tập dữ liệu ⇒ khả năng chuyển sang tập ẩn.
- **Trên tập ẩn, tín hiệu gốc YẾU HƠN** (hạng 1 chỉ ~35% so với 66% trên rig) ⇒ điều
  kiện "gốc không chắc" **kích hoạt nhiều hơn**, tức cơ chế có tác dụng lớn hơn — miễn là
  GLACIER vẫn phân biệt được tốt như trên rig.

### 54.4. Hàng nộp đã sắp (mỗi lượt một câu hỏi khác nhau)

| # | biến thể | câu hỏi |
|---|---|---|
| 1 | `apexfull_ds_pub` | frontier (v465 đầy đủ) — **control** |
| 2 | `apexfull_ds_pub_tb` (D=2,0, G=0,25) | cơ chế phá hòa hạng 1↔2, mạnh |
| 3 | `apexfull_ds_pub_tb5` (D=2,0, G=0,5) | cùng cơ chế, **dè** (kích hoạt 35 thay vì 53) |
| 4 | `apexfull_ds_pub_gre` (λ=2) | dạng thứ hai: xếp lại toàn cục |
| 5 | `apexfull_ds` | frontier thiếu PubChemLite — **dự phòng kỹ thuật** + đối chứng |

Vì sao cần cả #2 và #3: trên tập ẩn, nếu cơ chế sai hướng thì biến thể "dè" (kích hoạt ít
hơn, tỉ lệ thắng 27/7 = 79%) tổn hại ít hơn; nếu đúng hướng thì #2 cho hiệu lớn nhất.

### 54.5. Ba bài học về chính cách đo (đã mắc, đã sửa)

1. **Truyền đúng re-scorer.** Ô trộn truyền `[{}, _gl]` — dict rỗng bị lọc ⇒ **chỉ
   GLACIER có tác dụng**. Tôi truyền cả ICE nên đo sai ngay từ đầu.
2. **Điểm RRF phải gộp theo `metric identity`**, không phải vị trí thô trong danh sách.
   Bản mô phỏng dùng vị trí thô ra một lợi giả +0,009.
3. **Mỗi bản mô phỏng phải tự kiểm chứng**: hạng 1 phải khớp bài thật. Bản trung thành
   khớp 394/400 (98,5%).

### 54.6. Lịch nộp: 2 đợt/ngày (3 lượt + 2 lượt), cách nhau nhiều tiếng

Yêu cầu của người dùng (21/10): *"trong ngày chia làm 2 lần cách nhau nhiều tiếng. Một lần
3 lượt và 1 lần 2 lượt"*.

Cài trong `scripts/submit_loop.py`:

| tham số | giá trị | ý nghĩa |
|---|---|---|
| `BATCH_PLAN` | `[3, 2]` | đợt 1: 3 lượt; đợt 2: 2 lượt |
| `BATCH_GAP_S` | `28800` (8 giờ) | khoảng cách giữa hai đợt |
| `GAP` | 90 giây | nghỉ giữa hai lượt trong cùng đợt (chống 429) |
| `artifacts/submit_state.json` | cửa sổ + thứ tự đợt + số lượt đã nộp trong đợt | trạng thái bền |

**"Ngày" của hạn mức không phải nửa đêm UTC** mà là cửa sổ **[17:00 UTC hôm nay, 17:00 UTC
mai)**. Nên với lệnh cấm hết lúc ~07:38 UTC 22/10, lịch là:

- 22/10 07:38 → 07:44: **đợt 1, 3 lượt** (ngay khi hết lệnh cấm)
- 22/10 ~15:40 → 15:46: **đợt 2, 2 lượt** (cùng cửa sổ hạn mức, còn 1 giờ 14 phút)
- 22/10 17:00: mở cửa sổ mới → 3 lượt, rồi 8 giờ sau 2 lượt nữa.

Mô phỏng 30 giờ (không gọi API) xác nhận đúng như trên, kể cả việc sang cửa sổ mới lúc
17:00 UTC thì lịch lặp lại từ đầu.

**Hai lỗi tự mắc trong lúc sửa:**
- Hàng nộp ghi `v1` nhưng vòng nộp `int(ver)` cần số trần ⇒ **vòng nộp sập ngay lúc
  khởi động lại** (đã sửa cả hai phía; `int(str(ver).lstrip("vV"))`).
- Tự khởi động vòng nộp trong khi supervisor đang quản lý ⇒ **hai tiến trình**. Bài học:
  sửa mã trong vòng nộp thì sửa tệp rồi **kill tiến trình**, để supervisor tự nạp lại.

### 54.7. SỬA NHẬN ĐỊNH CŨ: rig ĐO ĐƯỢC lợi của thay đổi đổi thứ hạng

Ở §52.3 tôi viết "rig chỉ dùng để dò hồi quy, không đo được lời lợi". **Sai — phải sửa.**
Ba lượt chạy holdout vừa chấm xong (21/10 07:00):

| biến thể | MRR rig | Class 2 (FULL) top1 | LB |
|---|---|---|---|
| baseline `probe3` (v7c) | 0,8015 | 0,500 | 0,441 |
| `promo150` (ô 23: rel>150) | 0,8057 | 0,500 | 0,444 |
| **`stack53`** (cổng đôi + depth 7 + overlay bậc 53) | **0,8219** | **0,635** | 0,447 |

- `stack53`: rig **+0,020** (Class 2 top1 **+0,135**!) ↔ LB **+0,006**. Cùng dấu, rig lạc quan
  ~3,3×.
- `promo150`: rig **+0,004** ↔ LB **+0,003**. Khớp gần như tuyệt đối.

⇒ **Rig là thước đo ĐÁNG DÙNG cho mọi thay đổi đổi thứ hạng**, chỉ lạc quan khoảng 3×
và cần hiệu chỉnh. Điều này thay đổi kế hoạch: cơ chế phá hòa hạng 1↔2 đo được
+0,034 trên rig ⇒ kỳ vọng LB ~+0,010 — đủ để đáng dùng một lượt nộp.

**Nhưng E2R2 vẫn đảo chiều** (rig −0,0036 ↔ LB +0,002). Điều gì phân biệt? E2R2 là cơ chế
**phụ thuộc bể engine-2**, và rig đại diện kém cho bể đó (đo được: bể engine-2 phủ 1/400
đáp án của rig). Còn `rel>150` và `stack53` thay đổi thứ hạng trên danh sách gốc — đúng thứ
rig mô phỏng tốt. ⇒ Quy tắc: **cơ chế nào đụng bể engine-2 thì đừng tin rig; cơ chế nào
chỉ xáo hạng trên danh sách gốc thì tin rig** (rồi xác nhận bằng LB).

### 54.8. XÁC NHẬN ĐẦU-CUỐI TRÊN KAGGLE: overlay phá hòa hạng 1↔2 hoạt động thật

Lượt chạy holdout `casmi26-ho-apexfull-ds-pub-tb` (chính là notebook của biến thể số 2,
có overlay) đã xong và được chấm:

| lượt chạy holdout | MRR@25 | Class 1 top1 | Class 2 MRR | Class 2 top1 |
|---|---|---|---|---|
| baseline v7c (`probe3`) | 0,8015 | 0,825 | 0,7072 | 0,500 |
| `promo150` | 0,8057 | 0,820 | 0,7069 | 0,500 |
| `stack53` (LB 0,447) | 0,8219 | 0,840 | 0,7463 | **0,635** |
| **`apexfull_ds_pub_tb` (CÓ overlay)** | **0,8410** | **0,870** | **0,7567** | **0,610** |

⇒ **+0,0395 so với baseline, Class 2 top1 +0,110** — đây là **pipeline thật chạy trên
Kaggle**, không phải mô phỏng. Ba thứ được xác nhận cùng lúc: notebook chạy trọn vẹn,
overlay hoạt động trong môi trường Kaggle, và cơ chế cho hiệu đúng như đo offline.

**Còn thiếu:** lượt chạy holdout của công thức frontier **sạch** (không overlay) để tách
"hiệu của công thức" khỏi "hiệu của overlay" — đang đẩy
(`casmi26-ho-apexfull-ds-pub`), cùng bản dè `casmi26-ho-apexfull-ds-pub-tb5`.

**Một lỗi nữa bắt được:** Kaggle **tự đổi `_` thày `-`** trong slug khi tạo kernel. Watcher
holdout tìm `casmi26-ho-apexfull_ds_pub_tb` ⇒ *"Cannot access kernel"* suốt 2 giờ, trong
khi kernel thật là `casmi26-ho-apexfull-ds-pub-tb`. Đã sửa ở cả watcher và builder
(đọc slug từ `kernel-metadata.json` rồi chuẩn hóa), và thêm chuẩn hóa trong
`submit_loop.py` cho phòng ngừa.

**Vòng nộp và giám sát đã chết một lần nữa** (tiến trình bị giết khi phiên kết thúc —
supervisor cũ chạy từ phiên trước nên không tách khỏi nhóm tiến trình). Đã khởi động
lại bằng `setsid` (SID riêng, PPID 1) ⇒ sống sót khi phiên kết thúc.

---

## §55 — 22/10: phân rã đầy đủ cơ chế phá hòa, và nút thắt thật là chất lượng mô hình

### 55.1 Dữ liệu holdout bị xoá LẦN THỨ HAI ⇒ chuyển sang thư mục bền

`/tmp` trên máy này là tmpfs. Lượt chạy holdout để output ở `/tmp/ho-*`, phiên kết thúc
⇒ mất sạch, đúng lúc đang cần phân tích lại. Đã tải lại bằng
`kaggle kernels output` (**không tốn hạn mức GPU**) vào
`artifacts/holdout_runs/<tên>/` và viết `scripts/tiebreak_table.py` để dựng lại bảng
phân tích từ output thô. Từ nay mọi output kernel ở đó, không ở `/tmp`.

### 55.2 Phân rã: cơ chế phá hòa là **Class-2 thuần**

| | FULL (Class 2) | PART (Class 1) | tổng |
|---|---|---|---|
| hạng 1 đúng trước overlay | 98 | 164 | 262 |
| đáp án ở hạng 2 | 63 | 29 | 92 |
| **sửa được** | **23** | **14** | **37** |
| **phá** | **0** | **4** | **4** |
| MRR | 0,7054 → 0,7567 | 0,9029 → 0,9254 | 0,8042 → 0,8410 |

Ở **mọi** ngưỡng đã quét, FULL phá **0** ca; toàn bộ thiệt hại nằm ở PART. Đây không
phải "cải thiện chung" mà là "cứu Class 2" — khớp với §48 (mô hình phổ dự đoán là kênh
Class 2). Kỳ vọng trên LB phải tính theo tỉ lệ Class 2 của tập ẩn, không bê nguyên con số.

### 55.3 Nút thắt là CHẤT LƯỢNG PHÂN BIỆT, không phải phủ, không phải compute

Trong 55 ca bỏ sót: **54 bị chặn vì `d_gl ≤ 0,25`** (trung vị −0,063), chỉ **1** bị chặn
vì `d_rrf ≥ 2`. GLACIER chấm **33.124/33.130** ứng viên, phủ **367/400** phân tử,
95 phổ/giây trên T4 (774 s cho cả lượt). ⇒ Không có chỗ nào để "thêm compute" cứu.
Muốn tiến thêm phải có **một mô hình phân biệt tốt hơn**.

### 55.4 Tín hiệu ứng viên vô dụng — đo, không đoán

`scripts/signal_probe.py` thử bốn luật dựa trên dữ liệu đã có sẵn:

| luật | chênh MRR | sửa | phá |
|---|---|---|---|
| engine-2: đáp án có, hạng 1 không có | +0,0000 | 0 | 0 |
| engine-2: hạng đáp án < hạng 1 | +0,0012 | 1 | 0 |
| PubChem: đáp án có, hạng 1 không có | +0,0000 | 0 | 0 |
| fz(hạng 2) > fz(hạng 1) | +0,0000 | 0 | 0 |

Trong 55 ca bỏ sót, đáp án có trong danh sách engine-2 chỉ **7 lần**, trong PubChem
**0 lần**. Đây là bằng chứng thứ ba cho §52: bể ứng viên không phải nút thắt.

### 55.5 Ngưỡng hiện tại chưa phải tốt nhất: G=0 > G=0,25

`scripts/sweep_tiebreak.py` quét D×G, kèm bootstrap và kiểm tra nửa-đôi:

| cấu hình | MRR | chênh | 95% CI | sửa | phá |
|---|---|---|---|---|---|
| D=2, G=0,5 (tb5, đã có kernel) | 0,8304 | +0,0262 | — | 17 | 2 |
| D=2, G=0,25 (tb, đã có kernel) | 0,8429 | +0,0387 | [+0,024; +0,054] | 35 | 4 |
| **D=2, G=0,0 (CHƯA đẩy)** | **0,8554** | **+0,0513** | [+0,034; +0,071] | 50 | 9 |
| D=1,5 G=0,0 | 0,8567 | +0,0525 | [+0,035; +0,070] | 50 | 8 |
| D=2, G=−0,25 | 0,8617 | +0,0575 | [+0,034; +0,081] | 76 | 30 |

Kiểm tra nửa-đôi 200 lần: cấu hình tốt nhất của nửa A nằm trong top-8 của nửa B
**178/200 lần (89%)** ⇒ thứ hạng ngưỡng khá ổn định, không phải nhiễu thuần. Nhưng
vẫn là chọn ngưỡng trên chính dữ liệu đo ⇒ con số tốt nhất chắc chắn lạc quan.
**D=2, G=0,0 là biến thể mạnh nhất chưa được đẩy lên.**

### 55.6 ICEBERG đã được chấm sẵn nhưng bị bỏ phí

Ô trộn truyền `[{}, _gl]` — ICEBERG **được chấm** (`ice_n_scored=371` trong
`run_manifest.json`, ngân sách 5400 s GPU) rồi **bị bỏ rỗng** khi trộn. Ghép
`z(GL) + w·z(ICE)` cho phá hòa là **miễn phí về GPU**. Đã viết
`kaggle/overlays/fwd_tiebreak_ice.py`, kiểm bằng `scripts/test_overlays.py`, dựng
`submit-apexfull_ds_pub_tice` + `holdout/casmi26-ho-apexfull-ds-pub-tice`.
Overlay mới ghi thêm `fwd_scores.json`: điểm GL **và** ICE **và** `lib_max` cho **cả 25**
ứng viên — một lượt GPU trả lời được ba câu: ICE có thêm sức phân biệt không, cổng
`lib_max` có tách được ca sửa khỏi ca phá không, đáp án hạng 3+ có kéo lên được không.

### 55.7 Hạn mức compute — đo trực tiếp, không phỏng đoán

```
gpuQuota = 26.224s / 21.600s   (30 giờ/tuần — ĐÃ CẠN)
tpuQuota =      0s / 72.000s   (20 giờ — CHƯA DÙNG)
quotaRefreshTime = 2026-10-24 00:00 UTC
```

⇒ Không đẩy được kernel GPU mới tới **24/10 00:00**. Nhưng **nộp bài không tốn GPU** —
miễn kernel đã COMPLETE. KPI 5 lượt/ngày vẫn giữ được.

**Về TPU:** có thật (`enable_tpu` trong metadata) nhưng **không dùng được cho việc đang
làm**, vì nút thắt là chất lượng mô hình chứ không phải compute (§55.3). Việc duy nhất
xứng đáng với TPU là huấn luyện/tinh chỉnh mô hình phổ dự đoán mới — và nó chỉ **đo
được** sau 24/10 khi GPU mở lại. Kết luận: chưa khởi động việc gì trên TPU.

### 55.8 Vòng nộp: hai lỗi sửa được, một tiến trình sống lại

* `casmi26-sub-stack53pub` **không tồn tại** (404) ⇒ bỏ khỏi hàng nộp. Lỗi cũ: ghép slug
  từ tên thay vì đọc `kernel-metadata.json`.
* API Kaggle **không cho đọc số phiên bản** của kernel (`kernels.get` 403; `GetKernel`
  trả blob không có trường version). Nhưng `kernel_version` là **tuỳ chọn** — bỏ nó thì
  Kaggle lấy phiên bản mới nhất. Đã thêm chế độ `latest` vào `submit_loop.py` cho những
  kernel không chắc số phiên bản.
* Vòng nộp giờ **nhớ lệnh cấm** (`retry_until` trong `artifacts/submit_state.json`), nên
  khi supervisor khởi động lại nó **không dò API** trong lúc đang bị cấm — đúng bài học
  429 ngày 20/10.
* Session teardown lại giết cả vòng nộp lẫn supervisor; đã khởi động lại bằng `setsid`,
  đang ngủ đúng tới **22/10 07:41 UTC**.

---

## §56 — 22/10: vòng nộp Python CHƯA TỪNG nộp được lượt nào (endpoint REST đã bị khoá)

### 56.1 Triệu chứng đánh lừa

Mở phiên lúc 14:46 UTC, vòng nộp đã chết từ 04:26 và **không thức dậy nộp**. Khởi động
lại thì nhận ngay:

```
HẾT LƯỢT nộp khi thử apexfull_ds_pub — ngủ 7985s tới mốc reset 17:00 UTC
```

Nhưng bảng nộp bài thật **không có lượt nào** trong ngày. Thử cả hai token
(`access_token`, `access_token_289`) vào endpoint REST:

```
{"error":{"code":403,"message":"Permission 'competitions.participate' was denied",
          "status":"PERMISSION_DENIED"}}
```

### 56.2 Thử đường khác — và nó chạy ngay

```
$ kaggle competitions submit -c enveda-CASMI26-... -k cngnguynhuuz/casmi26-sub-apexfull-ds-pub \
    -f submission.csv -v 1 -m "thu duong CLI"
4 submissions remaining today.
```

⇒ **Endpoint REST `api/v1/...CreateCodeSubmission` đã bị khoá.** CLI đi qua SDK mới
(`api.kaggle.com/v1`) nên vẫn nộp được. Không phải lỗi token, không phải lỗi tài khoản.

**Đây là lỗi nghiêm trọng nhất của hai ngày qua:** `scripts/submit_loop.py` (viết 21/10)
**chưa từng nộp được một lượt nào**. Ba lượt trong `artifacts/submitted.txt` (`e2r2`,
`dualgate`, `stack53` ngày 20/10) đều do script **bash gọi CLI**. Vòng nộp Python bắt
đầu chạy đúng lúc bị 429, nên mọi lần hỏng sau đó đều được gán cho "bị cấm tốc độ" hoặc
"hết lượt" — hai giả thuyết sai, không cái nào bị kiểm chứng vì log trông hợp lý.

Bài học: **khi một lỗi lặp lại nhiều ngày, thử đường khác một lần trước khi tin vào
cách phân loại lỗi của chính mình.** Mã phân loại coi `403 + "participate"` là hết hạn
mức và ngủ 24 giờ — biến một lỗi quyền vĩnh viễn thành lỗi tạm thời, lặp mãi.

### 56.3 Sửa

`submit_loop.py` nay gọi `kaggle competitions submit` qua `subprocess`, nhận diện thành
công bằng chuỗi `submissions remaining`, hết lượt bằng `exceeded`. Thêm vào đó:

* Code competition **bắt buộc `-v <số>`**; bỏ `-v` ⇒ *"Code competition submissions require
  both the output file name and the version number"*. Chế độ "latest" là **không tồn tại**.
* API **không cho đọc số phiên bản** kernel (`kernels.get` → 403 với mọi `slug/N`). Số
  phiên bản chỉ có từ output của `kaggle kernels push`; đã đổi `apexfull_ds` về `26`
  (đúng số đã ghi trong hàng nộp) và nộp được.

### 56.4 Năm lượt nộp ngày 22/10 (cửa sổ đóng 17:00 UTC)

| giờ UTC | kernel | câu hỏi |
|---|---|---|
| 14:48 | `apexfull_ds_pub` v1 | đối chứng sạch: v465 + ChEBI/LMSD + PubChemLite |
| 14:49 | `apexfull_ds_pub_tb` v1 | phá hòa 1↔2, D=2,0 G=0,25 (rig +0,0387) |
| 14:49 | `apexfull_ds_pub_tb5` v1 | phá hòa dè, D=2,0 G=0,5 (rig +0,0262) |
| 14:50 | `apexfull_ds_pub_gre` v1 | xếp lại TOÀN CỤC λ=2 (rig +0,0182) |
| 14:51 | `apexfull_ds` v26 | đối chứng thiếu PubChemLite |

Cả 5 đều `PENDING` — với code competition, nộp là **chạy lại notebook trên tập ẩn**, nên
điểm về sau ~3 giờ. Câu hỏi chính: **phá hòa có chuyển được sang LB không**, và nó có
ăn hơn xếp lại toàn cục đúng như holdout nói không.

Lịch 3+2 không giữ được hôm nay vì cửa sổ chỉ còn 2 giờ 14 phút lúc phát hiện lỗi; đã
dùng cả 5. Khoảng cách 8 giờ giữa hai đợt giữ nguyên cho các ngày sau.

---

## §57 — Điểm LB về: bản dựng lại chạm frontier, và holdout xếp NGƯỢC thứ tự

Chấm xong 19:18 UTC 22/10 (code competition: nộp = chạy lại notebook trên tập ẩn, ~4,5 giờ).

| biến thể | holdout | **LB** | chênh |
|---|---|---|---|
| `apexfull_ds_pub` đối chứng sạch | 0,8042 | **0,456** | — |
| `..._tb5` phá hòa **G=0,5** | 0,8304 (+0,0262) | **0,460** | **+0,004** |
| `..._tb` phá hòa **G=0,25** | 0,8429 (+0,0387) | **0,456** | 0,000 |
| `..._gre` xếp lại **TOÀN CỤC** λ=2 | +0,0182 | **0,421** | **−0,035** |
| `apexfull_ds` thiếu PubChemLite | — | 0,452 | −0,004 |

**Bản dựng lại bằng đúng công thức v465 cho 0,456 = đúng frontier công khai.** Điểm tốt
nhất trước đó của ta là 0,447, nên việc dựng lại đúng công thức đã là +0,009.

### Hai lần đảo chiều, cùng một hướng

1. **Xếp lại toàn cục: holdout +0,018 → LB −0,035.** Đảo chiều mạnh nhất từng đo. Cơ chế
   này coi mô hình phổ dự đoán là kênh xếp hạng ngang hàng với ranker; trên tập ẩn nó phá
   nát. **Kết luận: loại bỏ.** Khớp với §53: chỉ dùng mô hình phổ dự đoán làm bộ phá hòa
   phạm vi hẹp.
2. **Ngưỡng càng chặt càng tốt.** G=0,5 → +0,004; G=0,25 (can thiệp nhiều hơn) → 0,000.
   Holdout xếp ngược (G=0,25 > G=0,5). Nếu tin holdout mà đẩy G=0 (holdout +0,0513) thì
   gần như chắc chắn đã mất một lượt.

⇒ **Quy luật mới: holdout thưởng quá tay cho can thiệp MẠNH.** Hướng đúng là dè hơn nữa.
Đã dựng sẵn `g075` (G=0,75), `g10` (G=1,0), `tice5` (ICE + G=0,5) chờ GPU mở 24/10 00:00.

Lý do khả dĩ: 400 phân tử holdout lấy từ train nên ứng viên gần thư viện; phân tử tập ẩn
ở xa hơn ⇒ tín hiệu GLACIER yếu hơn ⇒ can thiệp nhiều là can thiệp ẩu.

### Về độ tin của 0,460

Nằm sát ngưỡng nhiễu 0,003 trong [[casmi-ladder-steps-are-noise]] (0,004), và lại là **max
của 5 lần đo** nên bị lạc quan do chọn lọc. Coi là "có thể thật, nhỏ" — không phải chắc chắn.

---

## §58 — Đọc bảng công khai TRƯỚC: ICEBERG bị trả tiền GPU rồi bỏ không dùng

Bảng xếp hạng công khai đã tiến rất xa trong 3 ngày: **top 0,504**, nhiều đội 0,47–0,49.
Ta đang 0,460. Đã tải `guhongbin/casmi26-v497-dg-gate-loose` (người mà bản của ta bắt
nguồn) và `lavinwins/casmi-26-lb-top-1`.

**Ô 57 của v497 chứa bảng thang bậc công khai:**

```
| 13 | GLACIER proxies cho phân tử thiếu phổ [M+H]+        | 0,456 |
| 16 | GIỮ proxy ở nơi CÓ điểm ICEBERG; xếp lại CHUNG ICE+GL | 0,464 |
| 17 | 20 analogue thay vì 6                                 | 0,456 |
| 19 | 6 analogue + 5 model FPNet fold-safe                  | 0,464 |
```

### Bản nền của ta thiếu đúng bước 16, và đó là lỗi kiến trúc

Hai chỗ khác nhau, đã kiểm trong mã (`scripts/build_n1x_variant.py`):

1. **`N1_COMPLEMENT = True`** (ô 22): bộ lọc `n1_complement` **vứt** điểm proxy GLACIER
   ở mọi phân tử ICEBERG đã chấm điểm hữu hạn. Bước 16 giữ lại.
2. **Ô 30 dòng 39 truyền `[{}, _gl]`**: ICEBERG **rỗng**, nên nó không bao giờ tham gia
   xếp lại, dù notebook đã trả 5400 s GPU để chấm nó (371/400 phân tử, 33k ứng viên).

⇒ Ta đã tiêu hai ngày cho cơ chế phá hòa tự nghĩ (+0,004, sát ngưỡng nhiễu) trong khi
**một thay đổi một dòng có sẵn trong bảng công khai đáng +0,008**. Đúng bài học §52
("đọc bảng công khai TRƯỚC").

Đã dựng `kaggle/submit-apexfull_ds_pub_n1x` + bản holdout, vá theo chuỗi có khẳng định
khớp đúng một lần.

### QUICK_SAVE: lưu được nhưng KHÔNG nộp được

`KernelExecutionType.QUICK_SAVE = 3` tạo phiên bản **không chạy, không tốn hạn mức GPU**
(`scripts/quick_save_kernel.py`; bẫy: trường `slug` phải là `owner/tên` đầy đủ). Nhưng
`CreateCodeSubmission` trả **400** cho phiên bản chưa chạy — thử cả kernel mới lẫn phiên
bản 2 của kernel đã có lần chạy thành công, trong khi đối chứng (v1 đã chạy) nộp được.
⇒ **Không có đường nộp mới khi hạn mức GPU đã cạn.** Đã tiêu 1 trong 5 lượt ngày 23/10
vào phép đối chứng này.

### Dòng dõi hiện tại đã BỎ GLACIER/ICEBERG?

`v492`/`v497` chỉ gắn 5 dataset, **không có** `casmi26-glacier`/`casmi26-iceberg`, và
dùng bộ `dmitriigluzdov/casmi26-*` (fold-safe-fpnet, natural-product-knowledge-table,
natural-product-panel-benchmark, attributed-v4g-reproduction-assets). Nghĩa là bước 16
vẫn dùng mô hình phổ dự đoán, nhưng các bước 18–19 mới nhất chuyển sang **ensemble 5
model FPNet fold-safe** ở kênh PubChem. Đó là hướng tiếp theo sau khi `n1x` xong.

---

## §59 — 24/10: cân bằng 30 h GPU/tuần với 5 lượt nộp/ngày

### 59.1 Chỗ thời gian thật sự đi đâu

Một lượt chạy = **10.411 s (2,89 h)** (`run_manifest.json` của lượt tb):

| phần | thời gian | tỉ lệ |
|---|---|---|
| ICEBERG (GPU) | 1.920 s | 18% |
| GLACIER (GPU) | 774 s | 7% |
| engine CPU + N1 | ~7.700 s | 74% |

GPU chỉ 26% thời gian, nhưng **toàn bộ phiên bị tính vào hạn mức** vì kernel giữ GPU suốt lượt.

### 59.2 Phát hiện: Kaggle giữ chỗ theo TIMEOUT, không theo thời gian dùng

API trả chuỗi dị dạng (phải tự bóc — `scripts/gpu_ledger.py`):

```
timeUsed     = "322.750194.0s"      -> 322,75 s
timeReserved = "43047.783402.0s"    -> 43.048 s = 11,9 GIỜ cho MỘT phiên
```

`timeReserved` là **toàn bộ timeout của phiên** (mặc định 12 h), giữ chỗ ngay khi phiên
bắt đầu. Với trần 30 h/tuần, **hai phiên song song khoá 24 h** — dù mỗi lượt chỉ chạy
2,9 h. Đây mới là lý do thật của các lỗi `Maximum batch GPU session count of 2 reached`
và `Maximum weekly GPU quota reached` xuất hiện sớm hơn tính toán.

**Vá: luôn đẩy bằng `-t 14400`** (đã cài trong `scripts/push_all.sh`). Giữ chỗ giảm
43.200 s → 14.400 s mỗi phiên, tức 3× số lượt chạy khả dụng.

### 59.3 Nhịp đúng: nút thắt là LƯỢT CHẠY

| tài nguyên | hạn mức | độ khan |
|---|---|---|
| lượt nộp | 5/ngày = 35/tuần | rẻ |
| GPU | 30 h/tuần ⇒ ~10 lượt chạy/tuần | khan |

Mỗi bài nộp MỚI cần một phiên bản đã chạy xong. Nên trần thực tế là **~10 bài nộp/tuần
≈ 1,4/ngày**, không phải 5/ngày. KPI "5 lượt nộp/ngày" **không thể** đạt bằng nội dung
mới; đạt nó chỉ bằng cách nộp lại bài cũ, mà nộp lại thì ra đúng điểm cũ — vô nghĩa.

Bất đối xứng cứu ta: **lần chạy chấm điểm của Kaggle không trừ hạn mức** (22/10: 5 lượt
nộp chấm xong trong lúc hạn mức đã cạn). Chỉ lượt ta tự chạy mới bị tính.

### 59.4 Nhịp đề xuất

* **2 lượt chạy/ngày** (vừa 2 slot song song), mỗi lượt một câu hỏi khác nhau.
* Mỗi kernel chạy xong thì nộp **đúng một lần**.
* Lượt nộp thừa để trống.
* Trước mỗi lần đẩy: `python scripts/gpu_ledger.py`.

### 59.5 Đã đẩy 24/10 03:07 UTC

* `casmi26-sub-apexfull-ds-pub-n1x` v1 — bước 16 (+0,008 công khai): giữ proxy GLACIER ở
  nơi ICEBERG đã chấm, và cho ICEBERG tham gia xếp lại chung.
* `casmi26-sub-apexfull-ds-pub-g075` — ngưỡng dè G=0,75.

---

## §60 — 24/10: năm thí nghiệm trong một ngày, và hai lỗi tự bắt được

### 60.1 Bản đồ thí nghiệm (5 lượt nộp đã dùng hết)

| biến thể | thay đổi | câu hỏi |
|---|---|---|
| `g075` | phá hòa G=0,75 | dè hơn nữa có ăn tiếp? (G=0,5 đang là 0,460) |
| `n1x` | bước 16: giữ proxy GLACIER + xếp lại CHUNG ICE+GL | +0,008 công khai có chuyển sang bản của ta? |
| `n1x_tb5` | bước 16 + phá hòa G=0,5 | hai thay đổi cộng dồn hay bão hòa? |
| `g10` | phá hòa G=1,0 | bậc xa hơn trên trục ngưỡng |
| `tice5` | phá hòa bằng GLACIER+ICEBERG ở G=0,5 | ICE có thêm sức phân biệt qua overlay? |

Bố cục 2×2 có chủ đích: `n1x` một mình, phá hòa một mình, cả hai xếp chồng, và hai điểm
trên trục ngưỡng — để nhiễu LB ±0,02 vẫn đọc được **xu hướng**, không chỉ một con số.

### 60.2 `n1x` v1 chết — và chết vì một bộ kiểm tra hard-code hành vi cũ

```
AssertionError: E004 control reconstruction mismatch: m_005e53
```

Ô 34 dựng lại danh sách TRƯỚC overlay rồi so với bản E004 gốc đã lưu. Nó dùng **cùng luật
trộn** nhưng viết ở chỗ khác: `[{}, gl]` — ICEBERG rỗng. Tôi chỉ vá ô 30 (`[{}, _gl]` →
`[_ice, _gl]`), nên phép dựng lại vẫn theo luật cũ và tất nhiên không khớp.

⇒ **Phải vá CẢ BA chỗ**: `N1_COMPLEMENT`, ô 30, và ô 34. `build_n1x_variant.py` nay vá ba
chuỗi, mỗi chuỗi khẳng định khớp đúng một lần. v2 chạy sạch.

Bài học: khi đổi một luật nằm trong nhiều biểu thức, **grep theo NGỮ NGHĨA, không theo
tên biến** — `[{}, _gl]` và `[{}, gl]` là cùng một luật nhưng khác chuỗi.

### 60.3 Tối ưu CPU: tách vòng trộn CPU/CUDA, và cách xác thực rẻ

`compute_channels` là vòng **tuần tự** duy nhất còn lại của engine (1.797 s/lượt), vì mỗi
phân tử vừa gọi `molecule_channels` (CPU) vừa gọi `pv_fp.molecule_logits` (CUDA) — không
thể fork khi đã có CUDA context. Đã tách hai pha: CPU song song qua `Pool(fork)` (L, I
truyền qua `initializer` nên kế thừa lúc fork, **không pickle mảng 1,1M cấu trúc cho từng
tác vụ**), rồi CUDA tuần tự ở tiến trình cha.

**Xác thực:** `test.parquet` chỉ có **12 phân tử**, nên dựng `g075fc` = cùng nền `g075`
nhưng bật song song, rồi so `submission.csv`:

```
g075   (serial)  : a8736cbf1ab0f5d254376b2733aceeaeff270ccbddcfd8614639c2516f526305
g075fc (parallel): a8736cbf1ab0f5d254376b2733aceeaeff270ccbddcfd8614639c2516f526305
EQUIVALENT: True
```

⇒ Song song hóa **không đổi kết quả**. Nhưng 12 phân tử **không chứng minh được tốc độ**
(log ghi `12 molecules on 4 workers in 65s`, phần lớn là khởi động Pool). Đang chạy
`casmi26-ho-apexfull-ds-pub-fastchan` trên 400 phân tử: MRR phải đúng 0,8042 **và** đo
được mức tiết kiệm thật.

### 60.4 Sửa lại con số nhịp đã ghi sai

Hôm trước tôi ghi "~10 lượt chạy/tuần ⇒ nút thắt là GPU". **Sai**: 10.411 s là thời lượng
kernel **holdout**; kernel **nộp** chỉ chạy trên 12 phân tử và mất **~1.265 s (21 phút)**
(`runtime_seconds` trong log). Với 30 h/tuần ⇒ **~85 lượt chạy/tuần**, thừa so với 35 lượt
nộp. **Nút thắt đúng là 5 lượt nộp/ngày.** Đã sửa trong bộ nhớ.

---

## §61 — 24/10 (chiều): cả năm thí nghiệm đều KHÔNG vượt 0,460, và tối ưu CPU thất bại

### 61.1 Điểm LB

| biến thể | thay đổi | LB |
|---|---|---|
| `g075` | phá hòa G=0,75 | 0,456 |
| `n1x` | **bước 16** (giữ proxy GLACIER + xếp lại CHUNG ICE+GL) | **0,456** |
| `n1x_tb5` | bước 16 + phá hòa G=0,5 | 0,460 |
| `g10` | phá hòa G=1,0 | 0,456 |
| `tice5` | phá hòa bằng ICE+GL qua overlay, G=0,5 | 0,456 |

**Ba kết luận phủ định:**

1. **Bước 16 không chuyển sang bản của ta.** Bảng công khai ghi 0,456 → 0,464 cho đúng thay
   đổi này; ở pipeline của ta nó cho **đúng bằng đối chứng**. Đây là lần thứ ba một bước
   của thang công khai không tái lập được trên bản của ta (sau `rel>150` và `N1A`).
2. **Xếp chồng không cộng dồn.** `n1x_tb5` = 0,460 = đúng `tb5` một mình. Bước 16 không
   thêm gì trên nền đã có phá hòa.
3. **Trục ngưỡng phẳng phía trên G=0,5.** G=0,75 và G=1,0 đều về 0,456 = đối chứng. Nên
   +0,004 của G=0,5 là **một điểm đơn lẻ**, không phải xu hướng — và thang đo lượng tử hoá
   theo bậc 0,004, nên một bậc chênh lệch phải coi là có thể chỉ là nhiễu.

Kết luận chiến lược: họ cơ chế "dùng mô hình phổ dự đoán để xếp lại" đã cạn. Khoảng cách
0,460 → 0,504 (đỉnh công khai) phải đến từ thành phần khác — nhiều khả năng là ensemble 5
model FPNet fold-safe + bảng tri thức natural-product trong bộ dataset
`dmitriigluzdov/casmi26-*` mà `v492`–`v497` dùng.

### 61.2 Tối ưu CPU: giả thuyết SAI, đã đo và bác bỏ

Tách `compute_channels` thành pha CPU song song + pha CUDA tuần tự (xem §60.3).

| | serial | parallel |
|---|---|---|
| pha channels, 400 phân tử | 1.797 s | **1.760 s** (−2%) |
| tổng lượt holdout | 14.345 s | 9.763 s |

Chênh 4.582 s (−32%) ở tổng thời gian **là nhiễu giữa các máy Kaggle**, không phải nhờ vá:
hai lượt SERIAL cùng mã cũng chênh nhau 10.411 s vs 14.345 s. Pha duy nhất tôi nhắm tới
gần như không đổi. Nhiều khả năng `molecule_channels` đã đa luồng bên trong numpy/BLAS,
hoặc bị chặn băng thông bộ nhớ; thêm 4 tiến trình chỉ tranh nhau 4 vCPU.

**Sai lầm phương pháp:** tôi suy ra "tiết kiệm 15–20%" bằng phép nhân 4,5 s × 400 ÷ 4 mà
không đo. Với tối ưu hiệu năng, **phải đo riêng pha mục tiêu** — nhiễu giữa các lượt chạy
lớn hơn hiệu ứng cần đo.

**Phần ĐẠT được:** song song hoá không đổi kết quả — 12 phân tử giống nhau từng byte, 400
phân tử trùng MRR (0,8052/0,8054 ở cả hai bản). Giữ script làm tài liệu, **không dùng để nộp**.

### 61.3 Điều chỉnh nhịp

Kernel nộp chỉ ~21 phút ⇒ GPU dư (~85 lượt/tuần so với 35 lượt nộp). Nút thắt là **5 lượt
nộp/ngày**, không phải GPU. Hôm nay đã dùng hết 5 lượt.
