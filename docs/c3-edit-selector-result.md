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
| **điểm phổ (MetFrag-lite), nhóm proton hoá** | **+0,0214** | **+0,0024** | **−0,0375** |
| điểm phổ, toàn bộ | +0,0114 | +0,0015 | −0,0247 |

`steps` bằng 0 tuyệt đối vì mọi ứng viên trong một danh sách gần như luôn cùng số bước, nên nó
là no-op chứ không phải một phép đo.

Nhóm proton hoá được tách riêng vì bộ chấm `casmi.frag_rescore` chỉ được kiểm định trên adduct
proton hoá: `_carriers` không có nhánh cho `[2M+Na]+`, `[2M+H]+`, `[2M-H]-`, mà đó là **93/177**
phổ seed 0. Trên các phổ đó bộ chấm chiếu sai khối lượng và mọi đỉnh trượt. Kể cả khi đã tách
đúng nhóm, tín hiệu vẫn đổi dấu ở seed 2.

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

Đừng dựng bộ chọn LTR trên các đặc trưng này. Nếu quay lại, điều kiện tiên quyết là một bộ chấm
phổ **đúng trên adduct nhị phân** và **phân biệt được giữa các công thức** — hai điều kiện mà
`casmi.frag_rescore` hiện không có, vì nó được thiết kế để tách đồng phân *trong cùng một công
thức*.

Tái lập: `.venv/bin/python scripts/eval_c3_edit_selector.py --report <artifact> --out <json>`.
Kết quả ở `artifacts/c3_edit_selector_seed{0,1,2}.json`.
