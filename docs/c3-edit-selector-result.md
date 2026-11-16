# Bộ chọn phép sửa: phép kiểm phá bác ĐẠT, phép kiểm tín hiệu TRƯỢT

Ngày 2026-11-16. Đo trên ba split timsTOF key-disjoint, 192 truy vấn mỗi split, dùng artifact
có sẵn của kênh sửa-đoạn (`timstof_fragment_editing_adapter_*_top200_seed*.json`) và
`gen_train_timstof_30k_meta.parquet` cho phổ truy vấn. Không tốn lượt GPU nào.

## Phép kiểm phá bác: ĐẠT

`docs/c3-edit-selector.md` đặt điều kiện bác bỏ trước khi bỏ công dựng bộ chọn học được: nếu
phần lớn ca trúng chỉ có **một** ứng viên thì không có gì để chọn, và trần của bộ chọn bằng
trần của luật. Artifact có sẵn trường `generated_top25` — danh sách ứng viên đầy đủ của từng
truy vấn, kèm SMILES, score, support, steps — nên câu hỏi trả lời được ngay, không cần chạy lại.

| split | ca trúng | đang ở hạng 1 | ca chỉ có 1 ứng viên | ứng viên/ca trúng (trung vị) | trần chọn hoàn hảo |
|---|---:|---:|---:|---:|---:|
| seed 0 | 41 | 9 | 1 | 23 | 0,0968 → 0,2135 |
| seed 1 | 19 | 6 | 0 | 17 | 0,0466 → 0,0990 |
| seed 2 | 32 | 13 | 1 | 28 | 0,0956 → 0,1667 |

Phần lớn ca trúng nằm lẫn trong 17-28 ứng viên và **không** ở hạng 1. Có việc thật để chọn.

## Phép kiểm tín hiệu: TRƯỢT

Điều kiện cổng đã đăng ký trước: MRR vượt thứ tự hiện tại **cùng dấu trên seed 1 và seed 2**.
Không đặc trưng nào qua được. Delta MRR@25 so với thứ tự hiện tại:

| đặc trưng | seed 0 | seed 1 | seed 2 |
|---|---:|---:|---:|
| `support` giảm dần | +0,0118 | −0,0109 | −0,0162 |
| sai khối lượng tăng dần | −0,0158 | −0,0035 | −0,0130 |
| Tanimoto tới parent giảm dần | −0,0176 | −0,0042 | −0,0215 |
| `steps` tăng dần | 0,0000 | 0,0000 | 0,0000 |
| số parent có Tanimoto ≥ 0,3 (đồng thuận nguồn) | +0,0248 | +0,0084 | **−0,0074** |
| thành viên COCONUT / PubChemLite | 0,0000 | 0,0000 | 0,0000 |
| "độ thật": Tanimoto cao nhất tới 150k cấu trúc thật | −0,0069 | −0,0081 | −0,0219 |
| *cùng phép đo nhưng KHÔNG loại khoá truy vấn* | *+0,1167* | *+0,0524* | *+0,0632* |
| **điểm phổ (MetFrag-lite), nhóm proton hoá** | **+0,0214** | **+0,0024** | **−0,0375** |
| điểm phổ, toàn bộ | +0,0129 | +0,0017 | −0,0219 |
| điểm phổ, nhóm nhị phân (sau khi vá carrier) | +0,0045 | +0,0007 | −0,0013 |

Bản vá carrier nhị phân (`[2M+Na]+` v.v. trong `frag_rescore.CARRIERS`) đưa nhóm nhị phân từ
chỗ chấm ra 0,0 hoặc hằng số lên mức có phân biệt, và dịch delta từ +0,0016/+0,0004/−0,0079
thành +0,0045/+0,0007/−0,0013. Nó không đổi kết luận: seed 2 vẫn âm, và nhóm proton hoá —
nhóm duy nhất giống bộ test — không nhúc nhích.

`steps` bằng 0 tuyệt đối vì mọi ứng viên trong một danh sách gần như luôn cùng số bước, nên nó
là no-op chứ không phải một phép đo.

"Đồng thuận nguồn" — họ tín hiệu đã có thành tích trong repo (`class2_honest_mass_prior`) — là
ứng viên mạnh nhất trong tất cả: nó đếm bao nhiêu parent độc lập có cấu trúc gần ứng viên. Vẫn
đổi dấu ở seed 2. Thành viên thư viện bằng 0 tuyệt đối và không xếp hạng được gì, vì miền
timsTOF là thư viện sàng lọc tổng hợp gần như không có trong thư viện công khai (0,3% so với
9,3% của train toàn cục — xem `CLAUDE.md`).

Nhóm proton hoá được tách riêng vì bộ chấm `casmi.frag_rescore` chỉ được kiểm định trên adduct
proton hoá: `_carriers` ban đầu không có nhánh cho `[2M+Na]+`, `[2M+H]+`, `[2M-H]-`, mà đó là
**93/177** phổ seed 0. Đã vá, nhưng kể cả khi tách đúng nhóm, tín hiệu vẫn đổi dấu ở seed 2.

Lưu ý phạm vi: bộ test thật **không có** adduct nhị phân. Đo trên `data/raw/test.parquet`:
1213 dòng, 7 giá trị adduct, toàn đơn phân tử (79% `[M+H]+`, 16% `[M-H]-`), trong khi tập
timsTOF của train có 28,7% nhị phân. Nên **nhóm proton hoá mới là nhóm giống bộ test**, và vá
adduct nhị phân là sửa tính đúng đắn cho đo lường nội bộ, không phải một cải thiện LB.

Điều đáng chú ý nhất: **trần rất lớn** (seed 2: 0,1087 → 0,1893) nhưng điểm phổ lại *làm giảm*
MRR ở đó. Khoảng trống không phải chỗ thiếu phương pháp chấm, mà là chỗ niềm tin vào thứ tự
hiện tại đã cao hơn mọi tín hiệu rẻ tiền.

## Hai lỗi dụng cụ bắt được trong lúc đo

**1. Kernel numba nạp thất bại, im lặng tuyệt đối.** `fragment_levels` gọi kernel `njit(cache=True)`;
khi chạy `python scripts/x.py` mà **gốc repo** không có trên `sys.path`, numba không nạp lại
được module đã cache, `fragment_levels` trả `None` cho **mọi** ứng viên, mọi điểm thành `None`,
phép sắp xếp thành no-op, và bộ chọn phổ báo `delta = 0.0000` — đọc như "không có tác dụng".
Lần chạy đầu cho ra đúng con số đó. `scripts/eval_c3_edit_selector.py` giờ chèn cả gốc repo lẫn
`src/` vào `sys.path`, và cảnh báo cứng nếu mọi truy vấn có spread bằng 0.

**2. Split holdout lấy 192 khoá ĐẦU BẢNG CHỮ CÁI.** `scripts/build_timstof_holdout_keys.py`
lấy `pd.unique(subset["key"])` từ một parquet đã sắp theo khoá, rồi cắt `[:192]`. Kết quả: cả
192 truy vấn có khoá bắt đầu bằng `AAA…`, trong khi gallery trải đều A-Z. Hệ quả: sắp ứng viên
theo bảng chữ cái đưa đáp án lên hạng 1 ở **38/41** ca trúng, MRR 0,0968 → 0,2057, sát trần
0,2135 — trông như một phát hiện lớn nhưng hoàn toàn là artefact của cách cắt split. Bất kỳ phép
chọn nào dùng thứ tự từ điển của InChIKey đều sẽ "thắng" giả trên split này. Đổi lại, vì khoá
là hash nên tập truy vấn vẫn là một mẫu ngẫu nhiên theo phương diện hoá học; lỗi này làm hỏng
phép *chọn*, không làm hỏng phép *đo tỉ lệ*.

## Quyết định

Đóng nhánh bộ chọn phép sửa. Phép kiểm phá bác đạt nhưng không có tín hiệu nào — mô tả phân tử
hay bằng chứng phổ — vượt được thứ tự hiện tại với cùng dấu trên hai seed. Với 41/19/32 ca
trúng và hiệu ứng đổi dấu, một bộ chọn học được chỉ có thể khớp nhiễu.

Họ thứ tám — "độ thật", tức Tanimoto cao nhất tới 140k cấu trúc thật của chính miền này — là họ
đầu tiên không đổi dấu: âm ở cả ba seed. Nhưng nó âm vì một lý do có cấu trúc, và lý do đó đáng
nhớ hơn con số: ứng viên của kênh edit LÀ những phép sửa của cấu trúc trong gallery, nên chúng
thừa hưởng độ giống gallery; còn đáp án thì bị loại khỏi gallery theo thiết kế của split. Vì
vậy mọi tín hiệu kiểu "phân tử này có thật/giống thư viện không" đều nghiêng về phía SAI trong
một split key-disjoint. Đây là cùng một lý do làm thành viên COCONUT/PubChemLite trả về 0.

Lần đo đầu của họ này cho +0,1167 và suýt được ghi nhận là một phát hiện: Tanimoto của đáp án
bằng **1,000**, tức đáp án nằm sẵn trong gallery. Loại đúng 192 khoá truy vấn ra khỏi 150k cấu
trúc đảo dấu ngay thành −0,0069/−0,0081/−0,0219. Bất kỳ tín hiệu nào tính trên một thư viện cấu
trúc phải loại khoá truy vấn TRƯỚC khi đọc số, và phải in ra Tanimoto của đáp án như một phép
tự kiểm — nếu nó bằng 1,0 thì phép đo đang đọc chính đáp án.

Họ thứ chín, khác về LOẠI chứ không về đặc trưng: ràng buộc xuyên truy vấn (transductive). Một
cấu trúc lặp lại ở nhiều truy vấn là sản phẩm phụ của phép sửa; đáp án thì thuộc về đúng một
phân tử. Đo trên cả ba split: **100% ứng viên chỉ xuất hiện ở đúng một truy vấn**
(3029/3029, 2561/2561, 2956/2956), nên delta đúng bằng 0,0000 — phép sắp xếp là no-op. Không
phải nhiễu, mà là không có thông tin: mỗi ứng viên là phép sửa của một parent truy hồi riêng cho
một phổ riêng, nên các tập ứng viên rời nhau theo thiết kế.

Lần đo đầu của họ này cho delta bằng **đúng trần oracle** (0,2135/0,0990/0,1667) và suýt được ghi
nhận. Nguyên nhân: khóa sắp xếp có số hạng `df - (1 if key == truth else 0)` — tức dùng nhãn đáp
án. Một delta trùng khít trần oracle là dấu hiệu rò rỉ nhãn, không phải một phát hiện; hãy nghi
ngờ mọi kết quả bằng đúng cận trên.

Đừng dựng bộ chọn LTR trên các đặc trưng này. Nếu quay lại, điều kiện tiên quyết là một bộ chấm
phổ **đúng trên adduct nhị phân** và **phân biệt được giữa các công thức** — hai điều kiện mà
`casmi.frag_rescore` hiện không có, vì nó được thiết kế để tách đồng phân *trong cùng một công
thức*.

Tái lập: `.venv/bin/python scripts/eval_c3_edit_selector.py --report <artifact> --out <json>`.
Kết quả ở `artifacts/c3_edit_selector_seed{0,1,2}.json`.

## Số bước của đáp án: mọi ca trúng đều là MỘT phép sửa

Đếm `steps` và `method` của ứng viên trùng đáp án trong ba split:

| split | ca trúng | một bước | hai bước | cách `fragment` |
|---|---:|---:|---:|---:|
| seed 0 | 41 | **41** | 0 | 40 |
| seed 1 | 19 | **18** | 1 | 18 |
| seed 2 | 32 | **32** | 0 | 31 |

Đây là dữ kiện thiết kế quan trọng nhất còn lại, và nó giải thích vì sao copy/edit decoder
token-level thất bại: nó được tự do chép từ bất kỳ vị trí nào trên cả phân tử, trong khi cấu
trúc thật của đáp án là "**thay đúng một nhóm thế ở đúng một ngữ cảnh gắn**".

Hệ quả cho mô hình: không gian đầu ra không phải chuỗi SMILES, mà là một lựa chọn rời rạc
`(ngữ cảnh gắn, nhóm thế)` trong từ vựng đã khai mỏ. Đó là bài toán phân loại trên ~10³ lớp chứ
không phải sinh trên ~10²⁰ chuỗi, và nhãn dương có thật: khoảng 21% truy vấn có đáp án đạt được
bằng đúng một phép thay như vậy, tức hàng nghìn mẫu dương trên tập huấn luyện 30k — khác hẳn 92
mẫu dương mà chín họ đặc trưng thủ công phải làm việc với.

Khác biệt so với kênh từ vựng hiện có: kênh đó LIỆT KÊ mọi phép sửa rồi cần một bộ chọn; mô hình
dự đoán phép sửa phát ra phân phối xác suất trên chính không gian đó, nên thứ tự ứng viên là
đầu ra chứ không phải bước sau.
