# Phân tích dữ liệu cho Class-3 generator

Ngày: 2026-11-10

## Câu hỏi

Trước khi chọn kiến trúc spectrum-to-SMILES, cần biết dữ liệu thật sự chứa loại
supervision nào và khoảng cách giữa train với Class-3 proxy là gì.

## Nguồn và kích thước

| Nguồn | Quy mô | Vai trò |
|---|---:|---|
| `data/raw/train.parquet` | 2.539.608 phổ, 275.810 InChIKey14 | cặp phổ-structure gốc |
| `artifacts/class3_proxy.parquet` | 31 structure, 31 phổ | proxy Class-3, chỉ để đánh giá |
| `artifacts/massbank_all.parquet` | 84.959 phổ, 9.170 structure | thư viện external |
| FragHub POS đã chuẩn bị | 1.209.520 phổ, 172.112 key | external có phổ và structure |
| COCONUT 11/2026 | 738.793 structure | structure prior/candidate pool, không có phổ paired |

Train không có multi-component `SMILES` nào trong 275.810 structure duy nhất.
Chỉ khoảng `0,0415%` dòng của tập combined 498k có dấu `.`. Proxy có `10/31`
(`32,3%`) structure nhiều component, chủ yếu là muối phospholipid/Na.

## Phân bố mục tiêu

- Train: 51.196 formula; độ dài token trung vị `39`, p95 `68`, p99 `101`,
  dài nhất `442`; maxlen 320 phủ `99,995%`.
- Proxy: độ dài token trung vị `68`, p95 `270,5`, dài nhất `286`.
- Train: median neutral mass khoảng `377 Da`; proxy median khoảng `420 Da`.
- Train có 146.751 structure với `>=6` phổ; median là `6` phổ/key.
- TimsTOF là domain quan trọng: 1.154.969 phổ, 183.191 structure; test placeholder
  có 1.213 phổ/400 molecule và toàn bộ là timsTOF.
- Proxy không cùng domain thiết bị: 20 Eawag `LC-ESI-QFT`, 8 mFam
  `ESI-TOF`/`LC-ESI-QTOF`, 2 Chubu `LC-ESI-ITFT`, 1 RIKEN `LC-ESI-QTOF`.

## Novelty của proxy

- Exact InChIKey14 trong train: `0/31`.
- Formula trùng train: `15/31`.
- Morgan radius-2 Tanimoto tới analog gần nhất trong train:
  median `0,50`; `17/31 >= 0,5`; `12/31 >= 0,7`; `3/31 >= 0,9`; `2/31 = 1,0`.
- Trong 10 structure nhiều component, gần như không có supervision tương ứng
  trong train.

Điều này nói rằng bài toán không chỉ là sinh từ đầu. Một phần đáng kể target
gần với analog đã biết, nhưng phần muối và một số scaffold vẫn nằm ngoài phân
phối train.

## DreaMS probe

Probe MLP nhỏ dùng embedding DreaMS 1024 chiều, train trên 108.157 structure
unique và validation trên 11.843 structure không trùng key:

| Chỉ số | Validation | Class-3 proxy |
|---|---:|---:|
| Morgan fingerprint Tanimoto median | `0,220` | `0,176` |
| Mass MAE | `37,7 Da` | `44,4 Da` |
| Composition MAE | `0,90` nguyên tử | `2,07` nguyên tử |

Embedding chứa tín hiệu thô về khối lượng/composition, nhưng không đủ để tái
tạo fingerprint chính xác. Vì vậy decoder SMILES chỉ dựa trên embedding DreaMS
không có đủ thông tin để xác định cấu trúc chính xác, đặc biệt với muối và
scaffold xa train.

## External data và leakage

- Cả `31/31` proxy structure đều có trong `massbank_all.parquet`; tuy nhiên
  proxy được tạo từ MassBank, nên dùng trực tiếp MassBank trong train/eval sẽ
  làm rò rỉ proxy và không đo được khả năng tổng quát.
- COCONUT có `4/31` key trùng proxy và `16/31` formula trùng; đây là nguồn
  candidate structure và SMILES prior, không phải cặp phổ-structure.
- FragHub bổ sung nhiều structure dài (median khoảng `67` token) nhưng vẫn chỉ
  khoảng `0,43%` structure duy nhất có multi-component.
- Vì vậy multi-component/salt không thể học đủ chỉ bằng cách tăng số dòng
  spectrum-SMILES hiện có; cần chuẩn hóa ion/salt hoặc sinh theo component.

## Ràng buộc thiết kế

1. Không dùng validation loss làm tiêu chí chọn model. Phải dùng MRR,
   Recall@25, độ đa dạng ứng viên và mass error.
2. Tập train chính nên được đánh giá theo domain timsTOF; proxy MassBank chỉ là
   stress test ngoài domain.
3. Không nên bắt đầu bằng một decoder SMILES lớn học toàn bộ train. Target có
   275k structure, đuôi dài tới 442 token, và phân phối salt gần như bằng 0.
4. Nên tách bài toán thành:
   - spectrum encoder dự đoán composition/formula/fingerprint ở mức coarse;
   - candidate generator từ structure library hoặc analog đã biết;
   - spectral reranker để xếp hạng các candidate;
   - bước sinh/editing chỉ áp dụng cho phần structure không có candidate gần.
5. Nếu vẫn dùng sequence decoder, phải condition mạnh vào formula/neutral mass
   và xử lý riêng multi-component; thêm formula-conditioned prefix và
   component-level generation.
6. Chia validation theo key và theo source/domain, không random theo dòng phổ.

## Kết luận

Dữ liệu hiện tại không ủng hộ một generator SMILES thuần túy từ DreaMS
embedding. Hướng phù hợp hơn là hybrid analog/candidate generation có
spectrum-conditioned ranking, với generator chỉ chịu trách nhiệm cho các
trường hợp không có analog gần. Trước khi huấn luyện thêm, cần đo recall của
analog/candidate generator trên một split timsTOF held-out và trên proxy
MassBank riêng biệt.

## Phase 1: timsTOF candidate coverage

Đã chạy `scripts/eval_gen_candidate_coverage.py` trên 192 truy vấn timsTOF
held-out; gallery có 140.319 key train, không overlap query.

| Chỉ số | Kết quả |
|---|---:|
| exact hit trong gallery | `0` |
| formula coverage | `185/192` |
| mass ±10 ppm coverage | `192/192` |
| analog Tanimoto >= 0,5 | `85/192` |
| analog Tanimoto >= 0,7 | `32/192` |
| analog Tanimoto >= 0,9 | `3/192` |
| median n_formula | `26` |
| median n_mass | `52` |
| median max analog Tanimoto | `0,446` |

Phân bố rộng: n_formula p10–p90 là `2–137`, n_mass p10–p90 là `11–171`,
analog max Tanimoto p10–p90 là `0,235–0,762`. Có 7/192 truy vấn không có
candidate cùng formula.

Ý nghĩa: mass và formula là nguồn candidate rất lớn và không phải nút thắt
coverage, nhưng analog gần cấu trúc chỉ đủ mạnh ở một phần dữ liệu. Bước tiếp
theo phải đo analog editing trên 85 trường hợp Tanimoto >= 0,5 và dùng
candidate library cho phần formula/mass còn lại, thay vì sinh SMILES tự do.

Output thô: `artifacts/timstof_candidate_coverage.json`.

## Phase 2: timsTOF analog editing

Đã chạy analog edit có kiểm soát từ DreaMS top-k parent. Với 8 parent, chế độ
mass-only tái tạo đúng structure cho `5/192` query (`2,60%`) trên seed 0 và
`2/192` (`1,04%`) trên seed 1. Generated candidate đạt Recall@25 tương ứng
`2,60%` và `1,04%`; MRR@25 generated là `0,0128` và `0,00781`.

Formula oracle không tăng số hit (`5/192`) nhưng giảm median generated candidate
từ `5,5` xuống `3,5`. Tăng lên 16 parent chỉ giúp seed 0 và không tái lập trên
seed 1, nên 8 parent vẫn là mặc định. Đây là tín hiệu dương nhưng còn quá thưa
để tích hợp submission.

Chi tiết, cách chạy và kiểm chứng:
`docs/timstof-analog-editing.md`.

## Phase 3: Class-3 fragment vocabulary

Vocabulary substituent học từ 140.319 gallery timsTOF, với query keys bị loại
hoàn toàn, tăng Recall@25 trên timsTOF key holdout:

- seed 0: `5/192` → `17/192` (`8,85%`);
- seed 1: `2/192` → `9/192` (`4,69%`).

Generated MRR@25 tăng từ `0,0128` lên `0,0488` ở seed 0 và từ `0,00781` lên
`0,0321` ở seed 1. Đây là gain Class-3 tái lập được trên timsTOF.

Class-3 proxy MassBank vẫn `0/31`; 22/31 query không sinh được candidate,
median parent Tanimoto chỉ `0,185`. Domain gap và parent retrieval vẫn là nút
thắt ngoài timsTOF.

Phase 4 thêm spectral parent rerank: top-64 DreaMS được xếp lại bằng
`0,75 * DreaMS + 0,25 * peak cosine`. Trên timsTOF, Recall@25 tăng lên
`26/192` ở seed 0 và giữ `9/192` ở seed 1; generated MRR@25 tương ứng là
`0,0762` và `0,0333`. Proxy MassBank vẫn `0/31`, nên cải thiện hiện chỉ có
ý nghĩa trong domain timsTOF.

Mở parent pool lên `256` giữ `26/192` ở seed 0 và tăng seed 1 lên `12/192`;
generated MRR@25 là `0,0774` và `0,0406`. Pool `256` trở thành mặc định mới.

Đã train thêm DreaMS-embedding → Morgan fingerprint predictor. Validation
soft Tanimoto chỉ đạt `0,149`; khi rerank parent, nó kém spectral cosine và
không bổ sung tín hiệu đáng kể. Checkpoint được giữ làm thí nghiệm âm trong
`artifacts/fp_predictor_run/`, không nối vào pipeline.

Pairwise parent reranker cũng đã được thử với 6.000 query train và 1.500 query
validation. Nó thắng nhẹ trên validation phụ nhưng trên split generation thật
không tăng Recall@25 và làm generated MRR@25 giảm từ `0,0762` xuống `0,0730`
ở seed 0. Model bị loại; report ở `artifacts/parent_reranker_spike/`.

## Vì sao proxy lệch mạnh?

Đây chủ yếu là vấn đề phân phối dữ liệu, không chỉ thiếu số epoch:

| Chỉ số | timsTOF held-out | Class-3 proxy |
|---|---:|---:|
| Neutral mass median | `327–331 Da` | `420 Da` |
| Số đỉnh/phổ median | `23` | `11` |
| Multi-component | gần như không có | `10/31` |
| Parent Morgan Tanimoto median | `0,409–0,466` | `0,175–0,193` |

Proxy dùng các instrument LC-ESI-QFT/TOF/ITFT, mass cao hơn và có nhiều muối/
multi-component. DreaMS và vocabulary học trên timsTOF vì vậy không tìm được
parent gần cấu trúc đích. Train thêm trên cùng phân phối timsTOF sẽ làm tăng
nguy cơ overfit domain chứ không tự giải quyết khoảng cách này.

Proxy cũng chỉ có 31 case, nên `0/31` có bất định thống kê đáng kể. Nó là
stress test để phát hiện domain gap, không phải tập để tune hyperparameter.

Chi tiết: `docs/timstof-fragment-vocabulary.md`.
