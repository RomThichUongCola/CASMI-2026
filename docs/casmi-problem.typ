#set document(title: "CASMI 2026 — Định nghĩa bài toán", author: "CASMI-2026")
#set page(paper: "a4", margin: (x: 2.2cm, y: 2.4cm), numbering: "1 / 1")
#set text(font: ("Liberation Serif", "Noto Sans"), size: 10.5pt, lang: "vi")
#show raw: set text(font: "DejaVu Sans Mono", size: 8.8pt)
#set par(justify: true, leading: 0.68em, spacing: 1.05em)
#show heading.where(level: 1): it => block(above: 1.5em, below: 0.75em)[
  #set text(size: 15pt, weight: "bold")
  #it
]
#show heading.where(level: 2): it => block(above: 1.15em, below: 0.55em)[
  #set text(size: 11.8pt, weight: "bold")
  #it
]
#show table: set text(size: 9.1pt)
#show figure: set block(breakable: true)

#align(center)[
  #text(size: 19pt, weight: "bold")[CASMI 2026 — Định nghĩa bài toán]
  #v(0.25em)
  #text(size: 10pt, style: "italic")[
    Kaggle: #raw("enveda-CASMI26-molecule-id-mass-spectra") — Enveda Biosciences
  ]
]

#v(0.6em)

= Phát biểu bài toán

Cho một tập phổ khối tandem (LC-MS/MS) đo trên *cùng một phân tử*, hãy đưa ra
một danh sách *có thứ tự gồm tối đa 25 cấu trúc phân tử* ứng viên, sao cho cấu
trúc đúng xuất hiện càng sớm càng tốt.

Đây là bài toán *nghịch đảo*: từ dấu vết phân mảnh suy ngược ra liên kết phân
tử. Không có lời giải giải tích; mọi phương pháp đều phải đưa ra phỏng đoán có
xếp hạng.

= Ký hiệu

$M$ — tập phân tử trong tập kiểm thử, $|M| approx 400$.

$S(m)$ — tập phổ của phân tử $m$, $|S(m)| in [1, 9]$.

$y(m)$ — cấu trúc đúng của $m$, biểu diễn bằng SMILES.

$hat(y)(m)$ — danh sách tối đa 25 SMILES có thứ tự mà hệ thống nộp cho $m$.

= INPUT

== Tập huấn luyện — `train.parquet`

Gồm nhãn đầy đủ. Kích thước: *2.539.608 phổ*, *275.810* giá trị
`inchikey14` phân biệt, *277.566* SMILES phân biệt (chênh lệch do các đồng
phân lập thể khác nhau cùng rút về một `inchikey14`).

#figure(
  table(
    columns: (auto, auto, 1fr),
    inset: 3.4pt,
    align: (left, left, left),
    stroke: 0.4pt + luma(200),
    table.header([*Cột*], [*Kiểu*], [*Ý nghĩa*]),
    [`molecule_id`], [—], [*không có* ở tập huấn luyện],
    [`spectrum_id`], [—], [*không có* ở tập huấn luyện],
    [`ingest_lib`], [string], [thư viện nguồn: `enveda-180`, `gnps`, `mona`, `massbank`, `riken`, `pluskal_ms2`, …],
    [`normalized_smiles`], [string], [cấu trúc, đã chuẩn hóa],
    [`inchikey`], [string], [InChIKey đầy đủ (27 ký tự)],
    [`inchikey14`], [string], [14 ký tự đầu — *khóa so khớp của metric*],
    [`molecular_formula`], [string], [công thức phân tử],
    [`ionization_mode`], [string], [`positive` / `negative`],
    [`instrument_type`], [string], [`timsTOF`, `Orbitrap`, `QTOF`, …],
    [`adduct`], [string], [`[M+H]+`, `[M-H]-`, `[M+Na]+`, …],
    [`adduct_orig`], [string], [adduct gốc trước khi chuẩn hóa],
    [`precursor_mz`], [float], [m/z của ion tiền chất],
    [`precursor_error_ppm`], [float], [sai số so với giá trị lý thuyết],
    [`ms2_mzs`], [list<float>], [m/z các mảnh — *nội dung phổ*],
    [`ms2_normalized_intensities`], [list<float>], [cường độ, đã chuẩn hóa theo đỉnh mạnh nhất],
    [`num_peaks`], [int], [số đỉnh],
    [`base_peak_intensity`], [float], [cường độ đỉnh mạnh nhất],
    [`collision_energy_ev`], [list<float>], [năng lượng va chạm],
    [`collision_energy_orig`], [string], [giá trị gốc],
    [`collision_energy_orig_units`], [string], [`eV` / `NCE` / `V` / `unknown`],
  ),
  caption: [Lược đồ `train.parquet`],
)

== Tập kiểm thử — `test.parquet`

Chỉ có đầu vào, *không có nhãn*. Kích thước công bố: khoảng *400 phân tử*
với khoảng *1.500 phổ*, đo trên máy *Bruker timsTOF*.

#figure(
  table(
    columns: (auto, auto, 1fr),
    inset: 3.4pt,
    align: (left, left, left),
    stroke: 0.4pt + luma(200),
    table.header([*Cột*], [*Kiểu*], [*Ý nghĩa*]),
    [`molecule_id`], [string], [định danh phân tử — *khóa của bài nộp*],
    [`spectrum_id`], [string], [định danh phổ],
    [`ms2_mzs`], [list<float>], [m/z các mảnh],
    [`ms2_normalized_intensities`], [list<float>], [cường độ đã chuẩn hóa],
    [`base_peak_intensity`], [float], [cường độ đỉnh mạnh nhất],
    [`adduct`], [string], [loại adduct],
    [`ionization_mode`], [string], [`positive` / `negative`],
    [`instrument_type`], [string], [máy đo],
    [`precursor_mz`], [float], [m/z ion tiền chất],
    [`collision_energy_orig`], [string], [năng lượng va chạm, giá trị gốc],
    [`collision_energy_ev`], [list<float>], [năng lượng va chạm],
    [`collision_energy_orig_units`], [string], [đơn vị],
  ),
  caption: [Lược đồ `test.parquet`],
)

#block(fill: luma(245), inset: 9pt, radius: 3pt, width: 100%)[
  *Lưu ý vận hành.* Tệp `test.parquet` tải được từ trang cuộc thi là
  *placeholder* sinh từ tập huấn luyện, không phải tập kiểm thử thật: cả 1.213
  phổ của nó trùng khít từng byte với phổ trong `train.parquet`. Khi tính điểm,
  Kaggle chạy lại notebook trên tập kiểm thử ẩn. Không suy luận gì về phân phối
  của tập ẩn từ tệp này.
]

== Những gì KHÔNG được cung cấp ở tập kiểm thử

Đây là phần định hình độ khó của bài toán:

- *Không có công thức phân tử.* Phải tự suy ra từ `precursor_mz` và `adduct`,
  hoặc dự đoán từ phổ.
- *Không có phổ MS1*, do đó *không có phong bì đồng vị* để hỗ trợ suy công thức.
- *Không có SMILES, InChIKey, hay bất kỳ nhãn cấu trúc nào.*
- *Không có phổ tham chiếu* cho chính phân tử cần nhận dạng.

= OUTPUT

Một tệp CSV, đúng *một hàng cho mỗi phân tử* trong tập kiểm thử, hai cột:

#figure(
  table(
    columns: (auto, 1fr),
    inset: 3.4pt,
    align: (left, left),
    stroke: 0.4pt + luma(200),
    table.header([*Cột*], [*Nội dung*]),
    [`molecule_id`], [khớp đúng định danh trong `test.parquet`],
    [`smiles`], [tối đa *25* SMILES ứng viên, nối bằng dấu `;`, *thứ hạng giảm dần*],
  ),
  caption: [Lược đồ `submission.csv`],
)

Ví dụ một hàng hợp lệ:

```csv
molecule_id,smiles
m_005e53,CCO;CC(=O)O;c1ccccc1
```

Ràng buộc:

- Mỗi `molecule_id` xuất hiện *đúng một lần*.
- Tối đa *25* ứng viên mỗi hàng. Vượt quá 25 bị từ chối.
- Thứ tự *có ý nghĩa*: ứng viên tin nhất đứng trước.
- Ứng viên trùng nhau không mang lại lợi ích — hàm chấm chỉ tính lần khớp đầu tiên.

= Hàm chấm điểm

Metric chính thức là *Mean Reciprocal Rank \@ 25* (MRR\@25).

Với mỗi phân tử $m$, gọi $r(m)$ là vị trí (1-based) của lần khớp *đầu tiên*
trong $hat(y)(m)$, hoặc $infinity$ nếu không có lần khớp nào trong 25 ứng viên:

$ "RR"(m) = cases(frac(1, r(m)) & "nếu" r(m) <= 25, 0 & "nếu ngược lại") $

$ "MRR@25" = 1/|M| sum_(m in M) "RR"(m) $

Điểm theo từng vị trí: hạng 1 $->$ 1,00; hạng 2 $->$ 0,50; hạng 3 $->$ 0,33;
hạng 5 $->$ 0,20; hạng 25 $->$ 0,04.

#block(fill: luma(245), inset: 9pt, radius: 3pt, width: 100%)[
  *Quy tắc so khớp.* Cấu trúc được rút về *InChIKey14* sau khi *chuẩn hóa
  tautomer* (RDKit `TautomerEnumerator`, bản 2026.03.3). Hệ quả: phép chấm
  *bỏ qua lập thể* và *bỏ qua tautomer*. Vẽ sai tâm lập thể không bị phạt;
  hai tautomer của cùng một chất được tính là cùng một đáp án.
]

#block(fill: luma(245), inset: 9pt, radius: 3pt, width: 100%)[
  *Phân rã có ích.* $"MRR" = "độ phủ" times "thứ hạng có điều kiện"$. Một đáp án
  không lọt vào danh sách 25 thì dù xếp hạng tốt đến đâu cũng đóng góp 0. Hai vế
  này phải được đo riêng, vì một cải tiến ở vế này không bù được thâm hụt ở vế kia.
]

= Phân lớp phân tử theo ban tổ chức

Định nghĩa của ban tổ chức, quyết định phương pháp nào dùng được:

#figure(
  table(
    columns: (auto, 1fr, 1fr),
    inset: 3.4pt,
    align: (left, left, left),
    stroke: 0.4pt + luma(200),
    table.header([*Lớp*], [*Điều kiện*], [*Cần gì để giải*]),
    [Class 1], [Có phổ tham chiếu trong thư viện], [Tra cứu thư viện phổ],
    [Class 2], [Không có phổ tham chiếu, nhưng cấu trúc có trong CSDL công khai], [Dự đoán fingerprint từ phổ rồi xếp hạng ứng viên],
    [Class 3], [Cấu trúc vắng cả PubChem lẫn COCONUT], [Sinh cấu trúc mới],
  ),
  caption: [Ba lớp phân tử, theo định nghĩa của ban tổ chức],
)

*Tỷ lệ ba lớp trong tập kiểm thử ẩn không được công bố.* Đây là ẩn số lớn nhất
của bài toán: nó quyết định nên đầu tư vào tầng nào.

= Ràng buộc vận hành

- Bài nộp phải sinh ra từ *notebook* chạy trên Kaggle (code competition);
  nộp tệp CSV trực tiếp bị từ chối.
- Notebook chạy *tối đa 9 giờ*, *không có internet*.
- *5 lượt nộp mỗi ngày*, chọn 2 bài cuối, đội tối đa 5 người.
- Huấn luyện ngoài được phép; trọng số mô hình mang về dưới dạng Kaggle Dataset.
- Hạn chót: đăng ký và ghép đội *07/12/2026*; đóng cuộc thi *14/12/2026*
  (23:59 UTC).
