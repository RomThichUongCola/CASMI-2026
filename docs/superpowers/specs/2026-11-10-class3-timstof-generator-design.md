# CASMI Class-3 generator cho hidden timsTOF

## 1. Mục tiêu

Xây một pipeline sinh và xếp hạng tối đa 25 SMILES cho mỗi truy vấn MS2
timsTOF, ưu tiên các trường hợp cấu trúc không có trong candidate pool của
cuộc thi (Class 3).

Thành công được đo bằng:

- Recall@25 và MRR trên một split timsTOF held-out theo `inchikey14`;
- chất lượng trên Class-3 proxy MassBank như stress test ngoài domain;
- tỷ lệ SMILES hợp lệ, mass error và độ đa dạng ứng viên;
- không dùng dữ liệu đánh giá để huấn luyện.

Không đặt mục tiêu huấn luyện một mô hình ngôn ngữ SMILES lớn từ đầu.

## 2. Ràng buộc dữ liệu đã đo

- Train gốc: 2.539.608 phổ, 275.810 cấu trúc, median 6 phổ/cấu trúc.
- Tập timsTOF: 1.154.969 phổ, 183.191 cấu trúc; test placeholder có 1.213
  phổ/400 molecule và toàn bộ là timsTOF.
- Train gần như không có multi-component SMILES; Class-3 proxy có 10/31.
- DreaMS probe dự đoán Morgan fingerprint chỉ đạt Tanimoto median `0,220`
  trên validation và `0,176` trên proxy.
- Trên 192 truy vấn timsTOF held-out, retrieval DreaMS có Tanimoto top-1
  median `0,206`, max top-25 median `0,449`, exact top-25 `0`.
- Cấu trúc proxy thường vẫn gần analog train: Tanimoto gần nhất median
  `0,50`, 12/31 đạt `>=0,7`.

## 3. Kiến trúc đề xuất

### 3.1 Chuẩn hóa dữ liệu

- Canonicalize SMILES bằng RDKit; giữ key14 của phân tử trung hòa.
- Tách multi-component thành các component và lưu quan hệ muối/ion.
- Gom nhiều phổ của cùng molecule; giữ `adduct`, `ion mode`, `CE` và
  `instrument` như metadata.
- Chia train/validation theo key, không chia theo dòng phổ.
- Với hidden timsTOF, ưu tiên train timsTOF; dữ liệu instrument khác chỉ dùng
  để tăng đa dạng encoder/ranker và phải được báo cáo riêng.

### 3.2 Candidate generator

Thay vì sinh SMILES tự do, tạo candidate theo ba tầng:

1. **Mass/formula retrieval**: lọc structure library theo neutral mass,
   adduct và formula candidates. Nguồn gồm train, COCONUT, FragHub structures
   và các thư viện external không trùng key đánh giá.
2. **Spectral analog retrieval**: dùng nhiều phổ của query để lấy top-k
   spectrum analog từ train, bỏ phổ của chính target khỏi reference.
3. **Analog editing**: từ các parent analog, sinh candidate bằng graph edits
   có kiểm soát:
   - thêm/bớt/sửa atom hoặc fragment;
   - thay đổi vòng, nhánh, liên kết đôi;
   - thêm hoặc bớt counter-ion cho trường hợp muối;
   - ràng buộc công thức/khối lượng sau mỗi edit.

Decoder SMILES chỉ là fallback cho residual set khi candidate generator không
tạo được cấu trúc gần mass/formula. Không dùng decoder này làm đường chính.

### 3.3 Encoder và scorer

- Dùng DreaMS như encoder frozen ban đầu để giữ chi phí thấp.
- Nếu cần fine-tune, dùng contrastive learning theo structure key:
  spectrum của cùng structure gần nhau, khác structure xa nhau.
- Scorer cuối kết hợp:
  - spectral similarity với nhiều CE/adduct;
  - fingerprint similarity từ FPNet hoặc model spectrum→fingerprint;
  - neutral mass/adduct consistency;
  - analog-parent rank và graph-edit cost;
  - forward-model score nếu có (ICEBERG/GLACIER).

Scorer phải trả về danh sách có thứ tự, tối đa 25 SMILES, không chỉ top-1.

## 4. Chia đánh giá

| Split | Mục đích | Không được dùng để train |
|---|---|---|
| timsTOF key holdout | mô phỏng hidden test | mọi key trong holdout |
| source holdout | kiểm tra domain shift | source bị giữ khỏi train |
| Class-3 proxy MassBank | stress test ngoài domain | toàn bộ proxy và key liên quan |
| salt/multi-component holdout | kiểm tra riêng muối | các structure có `.` trong holdout |

MassBank external chỉ được dùng làm candidate source khi đã loại tất cả key
đánh giá và báo cáo rõ mức overlap. Không được trộn proxy vào train.

## 5. Baseline và tiêu chí dừng

Baseline hiện có trên 31 proxy:

- analog/fingerprint channel: Recall@25 `0,161`, MRR `0,0664`;
- SMILES generator DreaMS: Recall@25 `0`, MRR `0`.

Một thay đổi chỉ được giữ nếu:

- Recall@25 tăng có ý nghĩa trên timsTOF key holdout;
- không làm giảm Recall@25 trên source holdout;
- mass error và valid-SMILES không xấu đi;
- kết quả tái lập được với seed cố định.

## 6. Thứ tự thực hiện

1. Dựng split timsTOF theo key và cache spectrum/embedding.
2. Đo candidate coverage của mass/formula + analog retrieval khi không có
   exact key.
3. Chạy analog editing trên top-k parent và đo Recall@25, MRR.
4. Thêm scorer học từ dữ liệu huấn luyện, không dùng proxy.
5. Chỉ khi residual coverage còn thấp mới thử graph/sequence generator.
6. Đóng gói thành overlay độc lập, có audit về input, candidate source và
   thời gian chạy.

## 7. Quyết định đã chốt

- Ưu tiên hidden timsTOF, không tối ưu chỉ để đẹp điểm proxy MassBank.
- Không huấn luyện thêm SMILES decoder thuần cho đến khi candidate/analog
  coverage được đo và chứng minh là nút thắt thực sự.
- Multi-component/salt phải là nhánh riêng, không trộn vào phân phối SMILES
  thông thường.

