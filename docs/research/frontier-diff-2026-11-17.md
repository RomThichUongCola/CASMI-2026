# Diff biên giới công khai 2026-11-17: preset giống hệt, thiếu đúng một tầng

Ngày 2026-11-17. Không tốn lượt GPU, không nộp bài. Mục đích: tìm xem cụm notebook công khai
đang ở 0,495–0,510 khác bản 0,492 của ta ở đâu.

## Vị trí đo được

| | |
|---|---|
| ta | **0,492** (`submit-lam35ctl`: base `fork-mathlete-492` + N-1c λ 0,35) |
| dẫn đầu LB | **0,549**, rồi 0,540 / 0,536 / 0,532 / 0,523 |
| khoảng cách | 0,057 ≈ 7 phân tử trên lát public (1 phân tử = 0,008) |
| quét LAM quanh 0,492 | đã bão hoà: 0,30→0,488; 0,325→0,488; 0,35→0,492; 0,375→0,490; 0,40→0,490; 0,45→0,486 |

## Cái giống hệt (đã kiểm từng byte)

So `kaggle/fork-mathlete-492/notebook.ipynb` với `gloriachen0816/casmi26-0510-trainret`
(0,510):

- **`CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)`** — giống hệt. `VARIANT = 'CUSTOM'` cả hai.
- **10 module pipeline pinned trùng SHA-256**: `bundle.py`, `consensus.py`, `export_evidence.py`,
  `features.py`, `model.py`, `neural_scores.py`, `outsiders.py`, `ranking.py`, `runner.py`,
  `submission.py`.
- **Cùng 10 dataset nguồn** (samartalwar, sanpier model v1, 5× dmitriigluzdov, takumuhata extlib,
  sanpier catalogue, `metric/rdkit-2026-3-3-wheel`) và cùng kernel source
  `popwenman/casmi26-scorer-train-v80`. GPU bật, internet tắt.
- Ô cấu hình còn lại (`MASS_LEAD_OFF/MASS_LIB_TAU`, `OUTSIDERS_PER_MOLECULE=20`,
  `RR8_LIB_TAU=0.9`, `ENABLE_K14_DEDUP`) trùng từng dòng — chỉ khác lỗi encoding trong comment
  của họ.

Hai bên còn dùng chung cách trộn neural: chạy scorer **hai lần** (public bundle + OURS) rồi
`0,5·z(public) + 0,5·z(ours)` theo nhóm `molecule_id`, cùng trộn `neural_cos`, `neural_fp`,
`neural_std`, và `neural_ok = ok_public & ok_ours`.

⇒ **Không có preset nào để chép.** Hướng "chép preset của họ" không tồn tại; quét thêm
`w_top/w_mid/rescue` là quét lại vùng đã đo.

## Cái khác: đúng một tầng

Danh mục ô của hai notebook (bỏ ô hình/trang trí) chỉ lệch ba chỗ:

| tầng | ta | họ |
|---|---|---|
| N-1c | λ 0,25 trong base (0,35 qua overlay riêng) | λ **0,35** trong base |
| APEX extlib (dual-band library, thăng hạng 1) | có | có |
| **Train-spectrum retrieval overlay** | **KHÔNG** | **có** (ô 26) |

Ô 26 của họ, nguyên văn phần đầu:

> For every test spectrum, retrieve the closest labelled spectra from the competition
> `train.parquet` (precursor within 12 ppm + 0.003 Da, same ion mode, sqrt-intensity cosine on
> 0.01 Da bins). High-confidence hits add the train structure to the candidate list:
> `cosine >= 0.97 -> promote to rank 1 (old rank 1 moves to rank 2)`;
> `cosine >= 0.90 -> insert at rank 2`; `cosine >= 0.80 -> insert at rank 4`.
> Capped by rows (1.2M) and wall-clock (2700 s); any exception or timeout leaves submission.csv
> untouched.

Đây là cơ chế **Class-1**: nếu phổ truy vấn khớp gần như tuyệt đối một phổ tham chiếu trong
`train.parquet`, cấu trúc của phổ đó là đáp án, và nó được đẩy thẳng lên hạng 1. Ta đã có kênh
thư viện (`LIB_TAU 0,9`) nhưng nó bỏ phiếu có trọng số, **không** thăng hạng 1 vô điều kiện ở
ngưỡng 0,97. Ta cũng đã thử *veto* hạng 1 theo mức giải thích mảnh (âm, −0,0023) — nhưng đó là
luật ngược lại: gỡ xuống, không phải đẩy lên.

## Một lần đọc sai đã sửa

Bản log tải về của notebook 0,510 cho thấy mọi tầng "off/skipped" (extlib 0 lệ phù hợp, N-1c 0
danh sách đổi, trainret skipped). Đó là **fast commit**: pipeline không chạy nên mọi tầng báo
off. Không được đọc log fast-commit như bằng chứng một tầng là no-op trên tập ẩn. Điểm 0,510 đến
từ lượt rerun chấm điểm, nơi các tầng có chạy.

## Việc tiếp theo, và cái bẫy phải tránh

Xây overlay này bằng builder (không sửa tay notebook), rồi **hiệu chuẩn offline trước khi nộp**.
Bẫy: mọi holdout dựng từ `train.parquet` đều rò rỉ cho luật này — phổ của chính đáp án nằm trong
bộ tham chiếu, cosine = 1,0, nên holdout sẽ báo "thắng" giả. Phép đo hợp lệ phải:

1. Bộ tham chiếu = toàn bộ `train.parquet` **trừ đúng hàng phổ của truy vấn** (giữ các phổ khác
   của cùng phân tử — đó chính là ca Class-1 thật, hai lần đo khác nhau của cùng chất).
2. Ưu tiên cặp khác instrument/CE để tránh đếm bản sao gần trùng.
3. Đo hai số: **precision tại cosine ≥ 0,97** (tỉ lệ top-1 khớp key14) và **phủ** (bao nhiêu phần
   trăm phổ có một phổ khác của cùng chất đạt ≥ 0,97). Precision phải ≥ 0,95 mới được thăng hạng
   1; nếu thấp hơn, hạ xuống mức chèn hạng 2.
4. Trên 400 phân tử visible: đo trực tiếp luật này (không cần đáp án) để biết nó chạm bao nhiêu
   phân tử — nhưng **không** dùng con số đó làm bằng chứng điểm, vì visible test là bản sao train.

Cổng đăng ký trước cho lượt nộp: precision ≥ 0,95 tại 0,97; chỉ nộp 1 biến thể; giữ 0,492 làm
bản ghim; nếu LB không tăng ≥ 0,008 thì bỏ, không quét ngưỡng trên LB.

## SỬA (cùng ngày): kết luận trên đã bị bác

Hai phép đo sau đó lật cả hai vế. Chi tiết ở `docs/trainret-calibration-2026-11-17.md`.

1. **Ô trainret của họ không chạy.** Trong nguồn công khai, dòng 123 của ô 26 đặt
   `def _insert(smis, new, idx):` ngay sau một comment trên **cùng một dòng**, nên hàm không
   bao giờ được định nghĩa; thân mồ côi của nó bị hút vào vòng thu thập truy vấn và đọc biến
   `new` chưa gán → `NameError` ngay dòng test đầu tiên → lớp `try/except` ngoài in traceback
   rồi để nguyên `submission.csv`. Lớp này đóng góp **0** vào 0,510. Vậy "tầng còn thiếu"
   không phải tầng này, và khoảng 0,492 so với 0,510 vẫn chưa có lời giải.
2. **Luật, nếu có chạy, là âm.** Hiệu chuẩn 20k truy vấn: precision tại 0,97 là 0,897
   [0,890; 0,904], tại 0,99 là 0,939 [0,931; 0,945] — không ngưỡng nào đạt cổng 0,95. Replay
   nguyên văn ô đó trên holdout 400 phân tử với hạng thật: MRR −0,0769 [−0,098; −0,058],
   **0 phân tử tốt lên, 65 xấu đi**. Lọc bỏ truy vấn dimer (tập ẩn không có dimer): −0,0050,
   vẫn 0 ca tốt lên.

Cổng đăng ký trước ở mục trên vì thế **trượt**, và phần "việc tiếp theo" ở trên (xây overlay)
bị huỷ. Không có preset nào để chép, không có tầng nào để thêm.
