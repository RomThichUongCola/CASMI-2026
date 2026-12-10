# Nhãn phép-sửa cho Class 3: không gian (ngữ cảnh gắn, nhóm thế)

Ngày 2026-11-16. Bước dữ liệu trước khi viết mô hình. Script:
`scripts/build_c3_edit_labels.py`. Không tốn lượt GPU nào: embedding DreaMS của bể đã có sẵn
trong `kaggle/c3-runtime-expanded-v1/assets/gallery_adapted.npy` (498.562 dòng phổ, 270.028
khoá), nên lý do ban đầu để chạy trên box Vast — tính embedding cho 30k truy vấn — không còn:
29915/30000 khoá truy vấn nằm trong chính bể đó và lấy được vector theo khoá. Toàn bộ phép đo
chạy CPU trên máy local, 4 worker, không đụng box (box đang chạy một job `ntl.train` khác).

## Câu hỏi

Ba dữ kiện thiết kế đã đo trước đó nói rằng mọi ca trúng của kênh sửa-đoạn là **đúng một phép
thay nhóm thế** (41/41, 18/19, 32/32; 89/92 đến từ từ vựng mảnh), nên không gian đầu ra không
phải chuỗi SMILES mà là một lớp rời rạc `(ngữ cảnh gắn, nhóm thế)` — 11 ngữ cảnh × tối đa 200
nhóm thế = **1.982 lớp**. Nhưng con số ~21% truy vấn có đáp án đạt được bằng một phép thay được
đo trên **tập EVAL 192**, chưa bao giờ đo trên tập huấn luyện. Câu hỏi của bước này: trên
~30k dòng train, nhãn dày đến mức nào, và phân bố lớp có đủ để học không.

Cổng đăng ký trước: **dừng nếu tỉ lệ dương < 5% hoặc trung bình < 2 mẫu/lớp sau khi phân rã**.

## Định nghĩa nhãn (và vì sao nó rẻ)

Với mỗi truy vấn, lấy 8 parent truy hồi (DreaMS adapter, pool 256, rerank phổ 0,25 — đúng cấu
hình đã sinh ra 41/192). Một nhãn tồn tại khi:

1. parent và đáp án có **chung một core cắt-một-lần** (`single_cut_splits`, core so sánh sau khi
   bỏ số bản đồ của nguyên tử giả), và
2. nhóm thế của đáp án tại core đó **nằm trong từ vựng** của ngữ cảnh gắn, và khác nhóm thế của
   parent.

Nghĩa là đáp án đạt được bằng **đúng một** phép thay, từ **parent truy hồi thật** — không phải
parent oracle. Không sinh ứng viên nào: chỉ cắt MMPA hai lần (parent, đáp án) rồi so core, nên
chi phí là ~9 ms/truy vấn thay vì ~10⁴ phép `molzip`.

Tự kiểm bắt buộc: mỗi nhãn được dựng lại bằng `molzip(core, nhóm_thế)` và so InChIKey14 với đáp
án. Ca lệch bị loại và đếm (`zip_key_mismatches`), không được lọt vào tập nhãn.

## Kiểm instrument trên split đã đo

Chạy `--verify-report` trên `artifacts/timstof_fragment_editing_adapter_top200_seed0.json`:
dùng **đúng 8 parent đã lưu** của 192 truy vấn seed-0 rồi so với `target_generated` đã lưu.

| | giá trị |
|---|---:|
| khớp | **190/192 = 98,96%** |
| lệch | 2 |
| lệch do `zip`/InChIKey | 0 |

Hai ca lệch (`ABENSIWCBBCHIQ`, `AHNHEYIBDMOFDI`) đều có đáp án sinh ra bằng `method: manual`
(`methyl_N` hard-code trong `derive_analogs`), nằm ngoài không gian nhãn từ vựng — phép thử
nhãn đúng chứ không bỏ sót. Đây là điều kiện để đọc mọi con số phía dưới.

## Hai pilot 2.000 truy vấn: rerank phổ có giá trị

Mẫu ngẫu nhiên có seed (`--query-seed 17`), đã loại 543 khoá eval của ba split seed-0/1/2
(cả 543 đều nằm trong parquet 30k, nên không loại là rò rỉ thẳng vào split đo duy nhất ta có).

| | không rerank | **có rerank phổ** |
|---|---:|---:|
| truy vấn dùng được | 1.995 | 1.995 |
| truy vấn dương | 282 | **344** |
| **tỉ lệ dương** | 14,14% | **17,24%** |
| nhãn | 491 | 665 |
| nhãn/truy vấn dương (trung vị / trung bình / max) | 1 / 1,74 / 11 | 1 / 1,93 / 12 |
| lớp chạm / 1.982 | 300 | 356 |
| lớp có ≥2 mẫu | 111 | **157** |
| lớp có ≥5 mẫu | 7 | 19 |
| dương lọt trần 100 ứng viên/parent | 219 (11,0%) | — |
| lệch `zip` | 0 | 0 |

Rerank phổ nâng tỉ lệ dương **+3,1 điểm tuyệt đối (+22% tương đối)**, cùng chiều và cùng độ lớn
với chênh lệch recall đã đo (26/192 → 31/192 = +19% tương đối). Vì vậy lần chạy đầy đủ dùng
rerank.

Tự kiểm khối lượng: `|ExactMolWt(đáp án) − neutral_mass|` có trung vị 0,023 ppm, p95 0,046 ppm,
max 0,055 ppm, **0/1995 dòng vượt 10 ppm**. Cửa sổ khối lượng không âm thầm giết truy vấn nào.

## Cấu trúc không gian nhãn: nhỏ hơn 1.982

Từ vựng có 1.982 ô `(ngữ cảnh, nhóm thế)` nhưng chỉ **789 nhóm thế SMILES phân biệt**; 386 nhóm
thế xuất hiện ở nhiều hơn một ngữ cảnh. Trên pilot, 665 nhãn chỉ chạm **356 ô** và **203 nhóm thế
phân biệt**. Hệ quả cho thiết kế mô hình: đầu ra nên chia sẻ tham số theo nhóm thế (bảng nhúng
789 dòng, đầu phân loại có điều kiện theo ngữ cảnh) thay vì 1.982 lớp độc lập — đuôi 1.982 ô
phần lớn là rỗng vĩnh viễn vì những nhóm thế đó chỉ sống trong một ngữ cảnh hiếm.

Phân bố ngữ cảnh (pilot có rerank): `C|0|1.0|2|0` 172, `C|0|1.0|3|0` 115, `N|0|1.0|2|0` 97,
`C|1|1.0|3|0` 95, `S|0|1.0|4|0` 55, `N|0|1.0|3|0` 51, `O|0|1.0|2|0` 30, `C|0|1.0|4|0` 21,
`N|1|1.0|3|0` 18, `S|0|1.0|2|0` 11. Ngữ cảnh thứ 11 (`S|0|1.0|3|1`, lưu huỳnh tích điện, 29
lớp) không xuất hiện lần nào.

Parent dương nằm ở hạng 1 trong 199/344 ca, hạng 2 trong 58, hạng 3 trong 32 — 42% ca dương cần
một parent không phải hạng 1, nên mô hình phải chấm trên cả 8 parent chứ không chỉ parent đầu.

## Lần chạy đầy đủ: 29.372 truy vấn

`--rerank --workers 4`, bể 240.656 khoá (đã loại toàn bộ 29.457 khoá truy vấn), 27 phút.

| đại lượng | giá trị |
|---|---:|
| truy vấn dùng được | 29.372 (85 khoá không có phổ trong bể) |
| truy vấn có ≥1 nhãn | **4.751 = 16,18%** |
| nhãn | **8.573** |
| nhãn/truy vấn dương: trung vị / trung bình / max | 1 / 1,80 / 14 |
| ô lớp chạm / 1.982 | **1.300** |
| ô có ≥2 / ≥5 / ≥10 / ≥20 mẫu | **1.021 / 620 / 266 / 79** |
| 20 ô phổ biến nhất giữ | 10,8% số nhãn |
| parent dương: hạng 1 / 2 / 3 / ≥4 | 2.658 / 728 / 424 / 941 |
| nhãn sống sót trần 100 ứng viên/parent | 3.279 truy vấn (11,2%) |
| lệch `zip`/InChIKey14 | **0** |

**Cổng: ĐẠT.** Tỉ lệ dương 16,18% so với ngưỡng 5%; phân rã 11 ngữ cảnh → các ngữ cảnh đều
dày (nhỏ nhất 5 nhãn ở `S|0|1.0|3|1`, lớn nhất 2.042 ở `C|0|1.0|2|0`), và phân rã tiếp thành
(ngữ cảnh × nhóm thế) cho **1.021 ô có ≥2 mẫu**. Điều phải nói kèm: 682 ô trong 1.982 là rỗng
vĩnh viễn và 279 ô chỉ có 1 mẫu — mô hình chỉ học được nửa không gian, và phần học được đúng
là phần kênh sửa-đoạn thực sự chạm tới.

Tỉ lệ 16,18% thấp hơn 21,4% đo trên seed-0 (41/192). Khác biệt là do bể: seed-0 dùng bể
timsTOF 140.319 khoá, lần này dùng bể 240.656 khoá (mọi instrument, đúng cấu hình runtime).
Bể lớn làm loãng tập parent gần, nên hạ tỉ lệ trúng. Đây là con số của cấu hình sẽ triển khai,
không phải con số của cấu hình đã đo seed-0.

## Bộ dữ liệu huấn luyện

`scripts/build_c3_edit_dataset.py` + `scripts/compact_c3_edit_dataset.py`, kết quả ở
`artifacts/c3_edit_dataset/`:

| | giá trị |
|---|---:|
| cặp (truy vấn, parent) | 233.584 (1.392 cặp bị bỏ: parent không có SMILES/không cắt được) |
| cặp dương | **6.932** |
| truy vấn / parent phân biệt | 29.372 / 94.387 |
| khoá có vector | 124.420 (trung bình theo khoá của embedding DreaMS-adapter) |
| lớp hợp lệ mỗi cặp: trung vị / trung bình / p90 | **600 / 654 / 998** |
| ngữ cảnh mỗi cặp (trung vị) | 3 |

Tập lớp hợp lệ của một parent luôn là **hợp các dải ngữ cảnh liền mạch**, nên nó khôi phục
được từ một bitmask 11 bit. `compact_c3_edit_dataset.py` kiểm tra khôi phục **khớp tuyệt đối
trên cả 233.584 cặp** rồi mới bỏ file 611 MB. Bài toán thực tế vì thế là **xếp một lớp đúng
trong ~600 lớp**, không phải 1.982.

## Đọc kết quả thế nào

Cổng đạt ở mức pilot, nhưng pilot chỉ có 2.000 truy vấn; cổng phải chốt trên tập đầy đủ. Một
điều phải nói rõ trước khi dùng con số này: **tỉ lệ dương của bước dữ liệu không phải giá trị
của mô hình.** Nó là trần độ phủ của kênh sửa-đoạn; phần xếp hạng chỉ đáng giá trong phần đã
phủ, và trần đó đã đo trên proxy 31 ca là recall 0,161 với trần bộ-chọn-hoàn-hảo ≈ +0,031 LB.
Xem `docs/c3-edit-selector-result.md` và ký ức `casmi-class3-real-ceiling`.

## Mô hình: thiết kế và câu hỏi duy nhất

Đầu vào một cặp `(truy vấn, parent)`; đầu ra phân phối trên các lớp `(ngữ cảnh, nhóm thế)`
**hợp lệ của parent đó** (hợp các dải ngữ cảnh, trung vị 600 lớp). Kiến trúc: `h = MLP([q, p,
q*p, hạng_parent, điểm_parent])` → 512 → 256, rồi `logits = h · E` với `E` là bảng nhúng
1.982 × 256 học tự do, **không weight decay** (bài học từ bảng 126k dòng: mỗi lớp chỉ được chạm
vài lần mỗi epoch, decay kéo nó về 0 đúng lúc cần tách). Mất mát: CE có mặt nạ trên tập hợp lệ
cho các cặp dương, cộng BCE cho đầu "cặp này có sinh được đáp án không" trên toàn bộ 233.584
cặp. Tách train/val **theo truy vấn** (2.937 truy vấn val, 739 cặp dương val).

Script: `scripts/train_c3_edit_head.py`, `scripts/eval_c3_edit_head_blend.py`,
`scripts/eval_c3_edit_head.py`. Huấn luyện trên box (CPU, 8 luồng), không dùng GPU.

### Kết quả trên truy vấn tách rời

Điểm lớp được trộn với prior từ vựng: `score = log p_mô_hình(lớp) + α · log support(lớp)`.
`α = 0` là mô hình thuần, `α → ∞` là luật `support` hiện có. Delta bắt cặp, bootstrap 95% theo
**cụm truy vấn** (2.000 lần; các cặp cùng truy vấn chia sẻ một bể parent nên không độc lập):

| α | MRR@25 | top1 | top5 | top25 | Δ so với luật | CI95 | P(tốt hơn) |
|---:|---:|---:|---:|---:|---:|---|---:|
| luật `support` | 0,0451 | 2,44% | 6,36% | 17,32% | — | — | — |
| 0 (mô hình thuần) | 0,0589 | 2,03% | 9,20% | 23,82% | +0,0138 | [−0,0071, +0,0335] | 0,910 |
| 0,5 | 0,0622 | 2,17% | 9,74% | 25,85% | +0,0171 | [−0,0017, +0,0356] | 0,963 |
| 1,0 | 0,0632 | 2,03% | 10,83% | 26,93% | +0,0181 | [+0,0017, +0,0347] | 0,983 |
| **1,5** | **0,0654** | 2,44% | 10,42% | **27,74%** | **+0,0203** | **[+0,0055, +0,0354]** | 0,997 |
| 2,0 | 0,0615 | 2,03% | 9,88% | 26,93% | +0,0164 | [+0,0041, +0,0272] | 0,996 |

Đây là lần đầu một bộ chọn Class-3 có CI **không vắt qua 0** trên dữ liệu tách rời.

Phạm vi phải nói rõ: phép đo này xếp hạng **lớp** trong một parent, nên đối thủ của nó chỉ có
thể là prior từ vựng — không có sản phẩm nào được dựng, nên không thể tính số hạng Tanimoto
tới parent mà kênh dùng. Khi đo ở mức danh sách (bên dưới), đối thủ đầy đủ hơn nhiều và kết
luận đổi. Đỉnh nằm
giữa lưới (α = 1,5) chứ không ở biên, nên không phải artefact của một tham số đơn điệu. Mức tăng
tập trung ở đuôi: top25 17,3% → 27,7% (+10,4 điểm) và top5 6,4% → 10,4%; **top-1 không tăng**
(2,44% → 2,44% ở α = 1,5, và 2,03% ở các α khác) — đúng dạng "tín hiệu đuôi, không phải tín
hiệu hạng 1" mà repo này gặp ở mọi kênh.

### Đối chứng: phổ có được dùng thật, parent thì gần như không

| biến thể | val MRR tốt nhất | top25 | đọc |
|---|---:|---:|---|
| `pair` = `[q, p, q*p]` | **0,0654** | 27,7% | mô hình chính |
| `query` = chỉ phổ | 0,0651 | 25,9% | **gần bằng `pair`** |
| `parent` = chỉ parent | 0,0529 | 18,0% | hơn luật `support` (0,0451) rất ít |
| `shuffle` = hoán vị phổ giữa các cặp | 0,0489 ở epoch 1, **0,0295** ở epoch 30 | 18,9% | xáo phổ là sụp |

Hai kết luận. Một, **phổ thật sự được dùng**: hoán vị nó làm MRR sụp từ 0,065 xuống 0,049 rồi
0,030, tức tín hiệu không đến từ parent hay từ thiên lệch lớp. Hai, **parent đóng góp gần như
không** vào việc chọn lớp: mô hình chỉ có phổ đạt 0,0651 so với 0,0654 của mô hình đầy đủ. Cơ
chế là "phổ nói nên thay bằng nhóm thế nào; parent quyết định sửa ở đâu" — parent vẫn cần cho
tính hợp lệ, nhưng không cần cho việc chọn.

### Đầu "cặp này có sinh được đáp án" không đáng dùng

`val_pair_auc` đạt 0,75, trông như một cổng tốt. Nhưng đối chứng bắt buộc: **hạng parent của
DreaMS một mình đã cho AUC 0,714**, `parent_score` cho 0,726 trên cùng 233.584 cặp. Mô hình chỉ
hơn 0,02–0,03, tức nó chủ yếu học lại "hàng xóm này có gần không" — thứ đã có sẵn. Đừng dùng
đầu này làm cổng chèn.

### Một lỗi đo đã sửa

Baseline `support` trong lần chạy đầu dùng `np.argsort` mặc định (quicksort), nên thứ tự giữa
các lớp **cùng support** là tuỳ tiện và cho MRR 0,0520. Luật đã triển khai sắp từ vựng theo
`(-support, smiles)`, tức tie-break theo thứ tự từ vựng; `argsort(kind="stable")` cho **0,0451**.
Chênh 0,007 của baseline này là khác biệt giữa "mô hình chỉ ngang luật" và "mô hình hơn luật
48% tương đối" — nên tie-break phải được ghi rõ trong mọi báo cáo.

## Đánh giá triển khai: cổng TRƯỢT

Chỉ số phải là MRR@25 của danh sách ứng viên cuối, không phải xếp hạng lớp trong một parent.
`scripts/eval_c3_edit_head.py` dùng **đúng 8 parent đã lưu** của ba split seed-0/1/2, nên tập
parent và baseline giống hệt lần đo gốc; chỉ thứ tự khác.

### Bốn lỗi phải sửa trước khi bất kỳ so sánh nào có nghĩa

Bản đầu của harness cho mọi biến thể recall 1–5 thay vì ~40, rồi khi sửa lại thì "thắng" kênh ở
hai trong ba split. Cả hai lần đều sai. Bốn lỗi, theo thứ tự phát hiện:

1. **Bỏ cửa sổ khối lượng.** Cửa sổ 10 ppm loại ~90% lớp *trước* khi danh sách ngắn lại; chính
   nó làm bể ứng viên của kênh vừa khớp. Khối lượng mảnh **cộng được chính xác**:
   `|mass(sản phẩm) − [mass(core) + mass(nhóm thế)]| = 0,0` trên 108 mẫu, nên lọc được mà không
   cần dựng phân tử.
2. **Chỉ sinh ứng viên cho core đầu tiên** của một ngữ cảnh, trong khi kênh sinh một ứng viên
   mỗi lát cắt.
3. **Để chính parent lọt vào danh sách ứng viên**: khi nhóm thế từ vựng trùng nhóm thế có sẵn
   của parent, `molzip` dựng lại đúng parent, Tanimoto = 1,0, điểm >1 và chiếm hạng 1. Kênh bỏ
   qua trường hợp này (`replacement.smiles == split.substituent`).
4. **Thiếu hệ số support của kênh.** Đây là lỗi nặng nhất. Điểm ứng viên thật của kênh là

   ```
   score = (0,4·điểm_parent + 0,6·Tanimoto(sản phẩm, parent)) × (1 + min(0,25, 0,03·ln(1+support)))
   ```

   Tìm ra bằng cách giải ngược từ hai ứng viên đã lưu: `0,6472 × 1,1772 = 0,7619` và
   `0,7060 × 1,25 = 0,8825`, khớp bốn chữ số. Nghĩa là **kênh đã dùng support như một hệ số
   nhân tới +25%**, nên mọi phép so "mô hình với support" ở trên đang so với một luật bị chặt
   mất một chân.

Sau bốn bản vá, biến thể `channel` tái lập kênh: **0,0957 / 0,0462 / 0,0956** so với lưu sẵn
**0,0968 / 0,0466 / 0,0956**. Phần lệch còn lại đúng bằng một hit mỗi split — các phép sửa
`manual` (`methyl_N`, …) nằm ngoài không gian lớp. Đây là điều kiện để đọc bảng dưới.

### Kết quả (k = 100: mọi lớp lọt cửa sổ khối lượng đều được phát, nên tập ứng viên giống nhau, chỉ thứ tự khác)

| | seed 0 | seed 1 | seed 2 |
|---|---:|---:|---:|
| kênh lưu sẵn | 0,0968 | 0,0466 | 0,0956 |
| `channel` tái lập | 0,0957 | 0,0462 | 0,0956 |
| `support` (sắp theo prior từ vựng) | **0,1200** | 0,0360 | 0,0785 |
| `class` (mô hình thuần) | 0,0973 | 0,0449 | 0,0898 |
| `blend1.5` | 0,1026 | 0,0411 | 0,0921 |
| `center1.5` | 0,1063 | 0,0402 | 0,0848 |
| `chanmodel0.5` (điểm kênh × p^0,5) | 0,0975 | 0,0475 | 0,0901 |

- **Không biến thể nào thắng nhất quán.** `support` thắng kênh rất mạnh ở seed 0
  (+0,0232, CI [−0,002, +0,050], P = 0,967) nhưng **thua rõ ở seed 1 (−0,0106) và seed 2
  (−0,0171)**. Mô hình đi cùng dạng: `center1.5` +0,0095 / −0,0064 / −0,0108. Cổng đăng ký
  trước — cùng dấu trên seed 1 và seed 2, MRR ≥ baseline + 0,02, CI không vắt 0 — **trượt**.
- **Nhân thêm mô hình vào điểm kênh không giúp gì**: `chanmodel0.5` = +0,0007 / +0,0009 / −0,0055.
  Đây là dạng tích hợp triển khai thật (chỉ xếp lại ứng viên kênh đã sinh), và nó trung tính.
- So trực tiếp trong cùng một tập ứng viên: ở seed 0 `center1.5` (0,1063) thua `support`
  (0,1200) 14 điểm; ở seed 1 và 2 thì ngược lại (0,0402 so với 0,0360; 0,0848 so với 0,0785).
  Không split nào trả lời được split nào.

### Vì sao tăng ở mức lớp không chuyển được xuống mức danh sách

Mức lớp đo trên *một* parent; mức danh sách gộp 8 parent rồi cắt 25. Hai nguyên nhân đo được:

- **Khác biệt quy mô giữa parent.** `log p` là log-softmax *trong* từng parent, nên parent có ít
  lớp hợp lệ có log-prob cao hơn một cách hệ thống. Trừ trung bình theo parent (`center`) không
  đổi thứ tự trong parent nhưng đổi MRR ở mức danh sách (seed 0: 0,1026 → 0,1063).
- **Phần còn lại là thật.** Sau khi sửa hiệu chuẩn, mô hình vẫn không vượt `support` ở seed 2,
  và không biến thể nào vượt kênh một cách nhất quán.

Cách đọc trung thực: tín hiệu per-parent là thật (CI 95% trên 0, 739 cặp, bootstrap theo cụm),
nhưng nó **không** mang thông tin mà thứ tự hiện có của kênh thiếu — và thứ tự đó đã gồm cả
Tanimoto tới parent lẫn hệ số support. Kết luận cho phiên: **chưa tích hợp, và không nên tích
hợp dạng này.**

### Cái đáng giữ lại từ phép đo này

`support` một mình đạt 0,1200 ở seed 0, hơn kênh +0,023 với P = 0,967 — nhưng cùng luật đó
thua kênh 0,017 ở seed 2. Một luật rẻ như vậy mà đổi dấu giữa các split là lời nhắc rằng ba split 192 truy
vấn chỉ phân giải được hiệu ứng cỡ ≥ 0,02–0,03; mọi kết luận từ một split đơn phải bị coi là
chưa đo.
