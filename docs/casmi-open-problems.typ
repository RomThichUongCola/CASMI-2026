#set document(title: "CASMI 2026 — Bản đồ vấn đề mở", author: "CASMI-2026")
#set page(paper: "a4", margin: (x: 2.0cm, y: 2.3cm), numbering: "1 / 1")
#set text(font: ("Liberation Serif", "Noto Sans"), size: 10pt, lang: "vi")
#show raw: set text(font: "DejaVu Sans Mono", size: 8.5pt)
#set par(justify: true, leading: 0.66em, spacing: 1.0em)
#show heading.where(level: 1): it => block(above: 1.5em, below: 0.7em)[
  #set text(size: 14.5pt, weight: "bold")
  #it
]
#show heading.where(level: 2): it => block(above: 1.1em, below: 0.5em)[
  #set text(size: 11.2pt, weight: "bold")
  #it
]
#show table: set text(size: 8.8pt)
#show figure: set block(breakable: true)

#align(center)[
  #text(size: 18pt, weight: "bold")[CASMI 2026 — Bản đồ vấn đề mở]
  #v(0.2em)
  #text(size: 9.5pt, style: "italic")[Danh sách các nghi ngờ chưa được kiểm chứng, xếp theo chi phí kiểm chứng]
]

= Cách đọc tài liệu này

Mỗi mục là một *nghi ngờ*, không phải một kết luận. Ba trạng thái:

#table(
  columns: (auto, 1fr),
  inset: 3.4pt, stroke: 0.4pt + luma(200),
  table.header([*Nhãn*], [*Nghĩa*]),
  [*Đã xác lập*], [Đã đo bằng thực nghiệm trên dữ liệu thật. Dùng được làm nền.],
  [*Nghi ngờ*], [Có bằng chứng gián tiếp nhưng chưa đo trực tiếp.],
  [*Đã bác bỏ*], [Đã thử và thất bại. Ghi lại để không thử lại.],
)

Chi phí xếp theo bốn tầng:

#table(
  columns: (auto, 1fr),
  inset: 3.4pt, stroke: 0.4pt + luma(200),
  table.header([*Tầng*], [*Nghĩa*]),
  [*T0*], [Đã biết, không tốn gì thêm.],
  [*T1*], [Thí nghiệm cục bộ trên CPU, ~10 phút.],
  [*T2*], [Cục bộ nhưng cần dựng lại chỉ mục hoặc thêm dữ liệu, 30–60 phút.],
  [*T3*], [Cần chạy notebook Kaggle và nộp bài: tốn 1 trong 4–5 lượt nộp mỗi ngày, cộng hạn mức GPU.],
  [*T4*], [Cần huấn luyện mô hình, giờ GPU.],
)

= Bảng tổng quan

#table(
  columns: (auto, 1fr, auto, auto),
  inset: 3.4pt, stroke: 0.4pt + luma(200),
  table.header([*Mã*], [*Vấn đề*], [*Nghi ngờ*], [*Chi phí*]),
  [A1], [Harness cục bộ có đại diện cho tập test ẩn không], [cao], [T1],
  [A2], [Bể ứng viên dựng từ train có phải lựa chọn đúng], [cao], [T2],
  [A3], [Notebook có thiên vị "max trên nhiều tham chiếu" như tôi không], [vừa], [T1],
  [A4], [Ưu tiên mềm theo năng lượng va chạm có giúp không], [vừa], [T1],
  [B1], [Chỉ mục thiếu cột `collision_energy_ev`], [đã xác nhận], [T2],
  [B2], [`precursor_error_ppm` lệch hệ thống 1,6 ppm], [đã xác nhận], [T2],
  [B3], [Thư viện RIKEN có 25% dòng không nhất quán], [đã xác nhận], [T1],
  [C1], [Tỷ lệ ba lớp trong tập test ẩn], [cao], [T3],
  [C2], [Ngưỡng cổng `lib_max` = 0,9 có đúng không], [vừa], [T3],
  [C3], [Trọng số trộn 1,0 / 0,6 và KRR = 3], [vừa], [T3],
  [C4], [Thay đổi v7c của bạn có tác dụng thật không], [vừa], [T3],
  [C5], [Còn stage nào âm thầm hỏng không], [vừa], [T3],
  [D1], [Class 3 chưa có gì chạm tới], [cao], [T4],
  [D2], [Mô hình chuyển đổi phổ theo CE], [vừa], [T4],
)

= Nhóm A — đo được cục bộ, chi phí thấp

== A1. Harness cục bộ có đại diện cho tập test ẩn? *(nghi ngờ cao, T1)*

*Vì sao nghi ngờ.* Harness lấy phân tử từ chính `train.parquet`, nên hai điều luôn đúng mà ở tập test ẩn thì không: đáp án *chắc chắn có* trong cơ sở dữ liệu ứng viên, và *họ hàng gần của nó chắc chắn có* trong thư viện tham chiếu. Dấu hiệu cảnh báo: MRR tổng ở tỷ lệ lớp cân bằng là 0,5296, *cao hơn cả đỉnh leaderboard 0,491*.

*Cách kiểm.* Dựng một harness khắc nghiệt hơn: loại cấu trúc đáp án khỏi cơ sở dữ liệu (Class 3 thật), và loại luôn mọi cấu trúc có Tanimoto > 0,6 với nó khỏi thư viện tham chiếu. Đo MRR sụp bao nhiêu.

*Nếu xác nhận.* Mọi con số cục bộ phải đọc là *cận trên*. Ưu tiên chuyển sang đo bằng leaderboard, và giảm đầu tư vào tinh chỉnh cục bộ.

== A2. Bể ứng viên dựng từ train có phải lựa chọn đúng? *(nghi ngờ cao, T2)*

*Vì sao nghi ngờ.* Cơ sở dữ liệu ứng viên hiện tại dựng từ train: 268.059 cấu trúc. Cuộc thi không bắt dùng cơ sở dữ liệu nào, và ứng viên tự nhiên là PubChem/COCONUT — lớn hơn hàng trăm lần. Bể hiện tại có trung vị 54 ứng viên ở 5 ppm; với PubChem sẽ là hàng trăm. Đó là *đổi hẳn bài toán xếp hạng*.

*Cách kiểm.* Thêm COCONUT (có bản công khai) làm nguồn ứng viên thứ hai, đo lại độ phủ và MRR trên cùng harness.

*Nếu xác nhận.* Đây là quyết định chiến lược lớn, và là đòn điều chỉnh duy nhất có thể thay đổi cả hai vế của MRR cùng lúc: bể nhỏ cho recall\@25 cao, bể lớn cho độ phủ cao.

== A3. Notebook có thiên vị "max trên nhiều tham chiếu" như tôi? *(nghi ngờ vừa, T1)*

*Vì sao nghi ngờ.* Đo được trên ranker của tôi: trong 67 ca thất bại, *62 ca* ứng viên thắng có *nhiều phổ tham chiếu hơn* đáp án (trung vị 4 so với 2). Sửa bằng cách đổi `max` sang trung bình cho *+0,0333 MRR*. Engine 1 của notebook dùng LightGBM trên bảng đặc trưng — chưa biết nó có đặc trưng "số phổ tham chiếu" và có bị thiên vị tương tự.

*Cách kiểm.* Đọc `casmi_engine.py` và các dataset gắn kèm, tìm cách gộp điểm thành điểm ứng viên. Không cần chạy gì.

*Nếu xác nhận.* Là một cải thiện *nhân bản được* vào notebook với chi phí sửa rất nhỏ.

== A4. Ưu tiên mềm theo năng lượng va chạm *(nghi ngờ vừa, T1)*

*Vì sao nghi ngờ.* Đo được: trong cùng adduct và cùng chế độ ion hóa, *cùng CE cho 0,8434* còn *khác CE cho 0,6826* — mất 0,16. Nhưng lọc cứng theo CE sẽ hỏng, vì trung vị mỗi cấu trúc chỉ có 2 phổ tham chiếu.

*Cách kiểm.* Cộng thêm điểm khi CE khớp thay vì loại bỏ khi không khớp. Quét trọng số.

*Phụ thuộc.* Cần B1 trước (chỉ mục hiện thiếu cột CE).

= Nhóm B — đã xác nhận là vấn đề, cần sửa

== B1. Chỉ mục thiếu cột `collision_energy_ev` *(đã xác nhận, T2)*

`spectra_meta.parquet` không có cột này, vì nó là cột dạng danh sách nên không nằm trong `SCALAR_COLS` mà bước dựng chỉ mục ghi ra. Mọi phép đo liên quan tới CE phải tạm dùng `collision_energy_orig` và tự phân tích. Dựng lại chỉ mục mất khoảng 13 phút.

== B2. `precursor_error_ppm` lệch hệ thống 1,6 ppm *(đã xác nhận, T2)*

Trên 94.110 dòng, giá trị tính lại chỉ khớp cột có sẵn trong *1%* trường hợp, lệch trung vị *1,6 ppm* — quy ra Da đúng cỡ *khối lượng electron*, tức cột này có thể đã tính bằng khối lượng nguyên tử H thay vì khối lượng proton. *Cần rà notebook xem có dùng cột này làm bộ lọc không.* Nếu có, nó đang lọc lệch 1,6 ppm.

== B3. Thư viện RIKEN có 25% dòng không nhất quán *(đã xác nhận, T1)*

Đo trên 2,18 triệu dòng: `enveda-180` và `pluskal_ms2` khớp *0,00%*, nhưng `riken` lệch *25,36%* giữa adduct, công thức và khối lượng. Toàn bộ train lệch 5,44%. *Cần đo:* loại RIKEN khỏi thư viện tham chiếu có cải thiện MRR không.

= Nhóm C — chỉ kiểm được bằng nộp leaderboard

== C1. Tỷ lệ ba lớp trong tập test ẩn *(nghi ngờ cao, T3)*

Ẩn số lớn nhất của bài toán, và *không đo trực tiếp được*. Ước lượng gián tiếp: nộp một bài chỉ dùng kênh Class 1, một bài chỉ dùng kênh Class 2, rồi giải ngược tỷ lệ từ hai điểm số. Mỗi bài tốn một lượt nộp.

== C2. Ngưỡng cổng `lib_max` = 0,9 *(nghi ngờ vừa, T3)*

Cổng này quyết định chuyển giữa chế độ Class 1 và Class 2. Đo được rằng *cùng chất khác điều kiện đo có thể chỉ đạt 0,74* — nên một ngưỡng cao có nguy cơ *loại bỏ đáp án đúng*. Nhưng `lib_max` là thang điểm riêng của notebook, không so trực tiếp được với cosine của tôi, nên phải quét bằng leaderboard: 0,7 / 0,8 / 0,9 / 0,95.

== C3. Trọng số trộn và KRR *(nghi ngờ vừa, T3)*

`fuse2` dùng trọng số 1,0 / 0,6 và `KRR = 3`. Chưa từng thấy ablation nào cho các giá trị này.

== C4. Thay đổi v7c của bạn có tác dụng thật? *(nghi ngờ vừa, T3)*

MetFrag-lite cho phân tử không có bằng chứng forward-model đưa 0,440 → 0,441 — *nằm trong nhiễu*. Cần nộp bản không có nó trên cùng nền để so. Trước đó nên đo: *nhóm mục tiêu đó lớn đến đâu?* Nếu chỉ vài phần trăm số phân tử thì dù có tác dụng cũng không nhìn thấy được.

== C5. Còn stage nào âm thầm hỏng? *(nghi ngờ vừa, T3)*

Notebook từng có lỗi kiểu này: ghi chú `b418/b419` nói stage health "giờ được GHI LẠI, không còn bị nuốt im lặng", và `b416` mô tả ICEBERG hỏng mà vẫn chạy tiếp. Cần đọc `run_manifest.json` của *lần chạy tính điểm thật* — không phải lần smoke 12 phân tử.

= Nhóm D — cần GPU

== D1. Class 3 chưa có gì chạm tới *(nghi ngờ cao, T4)*

Class 3 bằng *0 tuyệt đối* với mọi kênh tra cứu, vì đáp án không nằm trong bất kỳ danh sách ứng viên nào. Chỉ mô hình sinh cấu trúc mới chạm tới. Chưa biết Class 3 chiếm bao nhiêu phần trăm — và đó là câu hỏi phải trả lời *trước* khi đầu tư GPU.

== D2. Mô hình chuyển đổi phổ theo năng lượng va chạm *(nghi ngờ vừa, T4)*

Dữ liệu ghép đã đo: *183.431 cấu trúc* có ≥2 mức CE, *548.049 cặp* phổ cùng chất khác CE. Thừa để huấn luyện. Lợi tối đa *0,16* cosine. Nhưng xếp sau A4, vì A4 (ưu tiên mềm) thu hẹp phần lớn khoảng cách đó mà không cần huấn luyện.

= Đã bác bỏ — không thử lại

#table(
  columns: (1fr, auto, auto),
  inset: 3.4pt, stroke: 0.4pt + luma(200),
  table.header([*Giả thuyết*], [*Kết quả đo*], [*Kết luận*]),
  [Cắt bớt đỉnh yếu để so phần "khung xương bền vững"], [−0,0518 MRR], [Sai — đỉnh yếu mang thông tin],
  [Lọc phổ tham chiếu theo adduct khớp], [−0,0050 MRR], [Trung tính, nằm trong sai số],
  [Đưa thứ hạng thư viện phổ vào `fuse2`], [Class 2: 0,689 → 0,223], [Có hại — đáp án vắng mặt hệ thống ở kênh đó],
  [Dùng `test.parquet` để suy luận chiến lược], [1.213/1.213 phổ trùng khít train], [Vô nghĩa — là placeholder],
  [Hardcode `[M+H]+` cho mọi phổ], [21% phổ test sai adduct], [Sai — phải dùng cột `adduct` cho sẵn],
)

= Nền đã xác lập — dùng làm điểm tựa

#table(
  columns: (1fr, auto),
  inset: 3.4pt, stroke: 0.4pt + luma(200),
  table.header([*Sự kiện đã đo*], [*Giá trị*]),
  [`max` → trung bình khi gộp điểm ứng viên], [*+0,0333 MRR*],
  [Adduct là trục so sánh chi phối (khác adduct)], [mất *0,65* cosine],
  [Năng lượng va chạm là trục thứ hai (khác CE)], [mất *0,16* cosine],
  [Class 1 hỏng bao nhiêu], [*23,2%* không đạt hạng 1],
  [Trong số đó, do nhầm *đồng phân*], [*96,7%*],
  [Khoảng cách điểm trung vị khi thua], [*0,0408* cosine],
  [Điểm cao nhất của chất đúng so với chính nó], [trung vị *0,8171*],
  [Phân tử mà chất đúng chưa bao giờ vượt 0,80], [*44,6%*],
  [Bể ứng viên ở 5 ppm (CSDL 268k)], [trung vị *54*],
  [Độ phủ ở 5 ppm], [*100%*],
  [Số phổ test / số phân tử], [1.213 / *400*],
  [Nhãn adduct sai (toàn train)], [*0,15%*],
)

*Một kết luận xuyên suốt:* MRR phân rã thành *độ phủ × thứ hạng có điều kiện*, và hai vế phải đo riêng. Mọi cải thiện trong tài liệu này đều thuộc một trong hai vế — không có cái nào cải thiện cả hai.
