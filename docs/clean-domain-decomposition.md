# Điểm mất ở đâu: đo trên dữ liệu sạch

Ngày 2026-11-16. Vì `holdout_diag_400` đã đo được rò rỉ 385/400 = 96,2% (chỉ 15 phân tử sạch),
mọi con số "coverage = 1,0" trên holdout đó không nói gì về năng lực pipeline. Script này đo lại
trên dữ liệu key-sạch: `scripts/clean_domain_decomposition.py`.

## Kết quả

Bể ứng viên = lọc cửa sổ khối lượng ±10 ppm trên 30.000 cấu trúc timsTOF, chấm bằng cosine phổ
binned, 400 truy vấn:

| đại lượng | giá trị |
|---|---:|
| ứng viên mỗi truy vấn (trung vị) | 10 |
| đáp án trong danh sách | 400/400 |
| đáp án ở hạng 1 | **400/400** |
| MRR | **1,0000** |

Nghĩa là: khi cửa sổ khối lượng rộng 10 ppm, **cosine phổ thô đã phân biệt hoàn hảo**. Trong
điều kiện này, xếp hạng không phải chỗ mất điểm.

## Nhưng đây là phép đo hẹp

Bể chỉ 30k cấu trúc, nên cửa sổ khối lượng chỉ còn ~10 ứng viên. Bể thật của notebook là 270k,
tức cửa sổ dày hơn khoảng 10 lần. Phép đo này nói "phổ có sức phân biệt", không nói "xếp hạng
trong bể thật đã đủ tốt". Và nó dùng chính phổ của cấu trúc, cùng tiền xử lý, nên là self-test.

## Số −0,15 của lớp trộn là ảo ảnh — đã kiểm và bác

`overlay_effect` so `final` với `prefusion`, mà `prefusion` là nguồn bị rò rỉ nặng nhất. Kiểm
trực tiếp trên `per_molecule.csv`, tách theo tập sạch 15 phân tử:

| | tất cả 400 | 15 dòng sạch | 385 dòng rò rỉ |
|---|---:|---:|---:|
| `prefusion` | 0,9560 | **0,4611** | 0,9753 |
| `final` | 0,8052 | **0,7356** | 0,8079 |

Trên tập sạch, lớp trộn **tốt hơn 9/15 và tệ hơn 1/15** so với `prefusion`, và nâng MRR
0,4611 -> 0,7356. Nói cách khác: lớp trộn không hề vứt bỏ giá trị; nó đang *không tin* một nguồn
mà trên dữ liệu sạch chỉ đáng 0,46. Con số −0,15 xuất hiện vì `prefusion` đạt 0,98 nhờ chứa sẵn
cấu trúc đánh giá.

Hệ quả: **không có bằng chứng nào cho thấy lớp hợp nhất là chỗ mất điểm.** Chẩn đoán nêu ở lượt
trước là sai và đã bị chính phép kiểm này bác. Lưu ý 15 phân tử là quá ít để kết luận, nhưng
hướng thì rõ và cơ chế thì giải thích được.

## Ghi chú cũ (đã bị bác ở trên)

`holdout_diag_400/report.json` — dù rò rỉ — vẫn chứa một con số đáng chú ý:

    overlay_effect: mrr_before 0.956  ->  mrr_after 0.8052   (delta -0.1508, 127 dòng tệ đi)

Và `sources.base_tail` một mình cho MRR 0,98. Tức **lớp trộn/consensus hạ MRR khoảng 0,15 so
với nguồn tốt nhất của chính nó**. Cộng với việc phổ phân biệt hoàn hảo trong cửa sổ khối lượng,
chẩn đoán đổi: điểm mất nằm ở **lớp hợp nhất và xếp hạng cuối**, không phải ở sinh ứng viên.

Đây là chẩn đoán trên dữ liệu rò rỉ, nên phải đọc như một giả thuyết cần kiểm trên bể sạch, không
phải một kết luận.
