# Bộ chọn phép sửa: đổi bài toán từ SINH sang CHỌN

Ngày 2026-11-16. Viết sau bốn can thiệp âm liên tiếp lên bộ sinh spectrum→SMILES.

> **KẾT QUẢ (cùng ngày):** phép kiểm phá bác ĐẠT, phép kiểm tín hiệu TRƯỢT — nhánh đã đóng.
> Đọc `docs/c3-edit-selector-result.md` trước khi làm tiếp bất cứ điều gì trong tài liệu này.

## Vì sao đổi cách đặt bài toán

Cả bốn can thiệp (điều kiện hoá bằng công thức, CFG, ràng buộc công thức lúc suy luận, ràng
buộc trong loss) đều thất bại cùng một dạng: bắt mô hình sinh ra **cả phân tử** từ phổ. Không
gian đầu ra ~10²⁰, phân phối `p(cấu trúc | phổ)` không biểu diễn nổi ở 8M tham số, nên nghiệm
tối ưu của CE là phân phối biên — bỏ điều kiện. Đo được: `CE_vô_điều_kiện < CE_có_điều_kiện` ở
cả 6 checkpoint, và khi bị buộc khớp công thức thì mô hình không tạo nổi phân tử hợp lệ nào
(`median_unique_keys = 0`).

Kênh sửa mảnh thì khác: nó không sinh, nó **thay một nhóm thế** trên một cấu trúc mẹ truy hồi
được. Đo trên timsTOF (đúng miền của tập ẩn, khác với proxy MassBank):

| seed | Recall@25 trước | sau khi mở rộng từ vựng |
|---|---|---|
| 0 | 26/192 | **41/192** |
| 1 | 12/192 | 19/192 |
| 2 | 18/192 | 32/192 |

Bản luật thử **mọi** phép sửa hợp lệ. Nên nút thắt là **chọn**, không phải sinh: trong 41 ca có
đáp án, thứ hạng còn kém (MRR 0,1112 trên split A). Đó là chỗ học được.

## Bài toán học

- **Đầu vào**: phổ truy vấn + cấu trúc mẹ (một trong 8 mẹ truy hồi được) + một phép sửa cụ thể.
- **Nhãn**: 1 nếu áp phép sửa lên mẹ cho ra đúng cấu trúc đích (so bằng InChIKey14 chuẩn hoá
  tautomer), 0 nếu không.
- **Đầu ra của mô hình**: một điểm số; xếp hạng các ứng viên theo điểm.

Không gian nhãn là **từ vựng phép sửa** đã khai thác (`scripts/mine_fragment_vocabulary.py`,
kết quả ở `artifacts/timstof_plus_massbank_fragment_vocabulary.json`), không phải 10²⁰ phân tử.
Đây là bài phân loại/xếp hạng — vừa sức với mô hình nhỏ.

## Dữ liệu huấn luyện

Từ `train.parquet` miền timsTOF, loại trừ mọi khoá đánh giá:
1. Lấy các cặp (mẹ, con) mà hiệu chỉnh là **đúng một phép sửa** trong từ vựng.
2. Với mỗi cặp, sinh âm bản: các phép sửa khác áp lên cùng mẹ, cùng cửa sổ khối lượng.
3. Đặc trưng cho mỗi (truy vấn, mẹ, phép sửa): cosine phổ giữa truy vấn và mẹ, Tanimoto giữa
   truy vấn và cấu trúc sau sửa (qua bộ dự đoán vân tay), sai khác khối lượng, số lần phép sửa
   xuất hiện trong gallery, hạng của mẹ, và điểm MetFrag-lite hiện có.

## Cổng đăng ký trước

Đo bắt cặp trên 192 truy vấn timsTOF seed 0, so với luật hiện tại (MRR 0,1112 trên split A):

| chỉ số | ngưỡng |
|---|---|
| MRR@25 | **≥ 0,1112 + 0,02**, CI 95% không vắt qua 0 |
| Recall@25 | **không giảm** so với 41/192 |
| seed 1 và 2 | cùng dấu |

Nếu không đạt, kết luận là "chọn bằng học không hơn chọn bằng luật ở quy mô này" và ghi lại.

## Điều sẽ bác bỏ hướng này

Nếu phân tích cho thấy phần lớn 41 ca trúng có **đúng một ứng viên** trong danh sách (không có
gì để chọn), thì trần của bộ chọn bằng trần của luật và không đáng làm. Kiểm tra này chạy trước,
trên CPU, không cần GPU — **đo trước khi train**, theo đúng luật của repo.
