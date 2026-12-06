# Khảo sát notebook CASMI26 điểm cao mới

Ngày khóa sổ: 2026-11-11.

Mục tiêu của báo cáo này là trả lời một câu hỏi thực dụng: từ các notebook
public mới và tài liệu bên ngoài, có thể học được gì để cải thiện solution
Class 2/Class 3, thay vì chỉ fork thêm một biến thể của pipeline cũ?

Báo cáo phân biệt ba mức bằng chứng:

- **Code đã đọc và kiểm tra trực tiếp**: có source cell hoặc artifact chạy được.
- **Claim của notebook**: tác giả ghi trong Markdown/title, chưa được tái lập
  độc lập.
- **Suy luận**: giả thuyết có cơ sở, nhưng chưa đo trên holdout của repo này.

Không có điểm nào dưới đây được coi là cải thiện submission cho tới khi smoke,
holdout key-disjoint và kiểm tra định dạng đều xanh.

## 1. Kết luận ngắn

1. **Khoảng cách 0.487 public của pipeline cũ với top hiện tại 0.540 không
   còn là bài toán thêm một overlay nhỏ.** Notebook public mới nhất tự công bố
   `0.500+`, nhưng không có notebook public nào của bốn đội đứng đầu
   (`0.540`, `0.539`, `0.534`, `0.526`) được tìm thấy trong lần rà soát này.
   Phần lớn thay đổi public vẫn là fork của cùng một engine, cùng candidate
   pool và cùng family model.

2. **Hướng có code thật và đáng thử nhất cho Class 2 là một learned
   listwise/candidate ranker**, không phải vặn thêm trọng số RRF. Một pipeline
   công khai dùng LightGBM `lambdarank` với 20 feature báo cáo paired gain
   offline `+0.018` trên subset A và `+0.037` trên subset B; một dataset
   ranker khác báo cáo MRR `0.5137 -> 0.6126` trên 960 query Class-2. Hai bộ
   số không cùng domain và không được cộng với nhau.

3. **External spectral-library overlay có code thật nhưng bằng chứng hiện tại
   chưa đủ để tin vào gain hidden.** Trong smoke run của repo, audit ghi
   `0 hits`, `0 promotions` trên visible queries. Code cũng có ba vấn đề cần
   sửa trước khi thử tiếp: ngưỡng không thống nhất giữa các fork, precursor
   của MassBank được dựng lại bằng `neutral_mass + proton` thay vì đúng
   adduct, và một số fork không kiểm tra mass compatibility.

4. **`CES-FSE` và `TAP-SV` trong starter mới không phải một layer đang chạy.**
   Hai hàm entropy và tautomer voting được định nghĩa, nhưng cell Stage 7 chỉ
   gọi `_apex_extlib_overlay`; dòng log “CES-FSE + TAP-SV active” không chứng
   minh hai hàm đó đã tác động lên submission.

5. **Reranker đồng phân học (RR8) là layer mới có cấu trúc rõ nhất.** Model
   là LightGBM `lambdarank` 200 cây, 102 feature, chỉ xét các candidate cùng
   formula với leader, đóng băng rank 1 và các structure đã có trong train;
   `alpha=0.25`, library gate `0.9`. Đây là hướng đáng tái lập hơn việc tăng
   neural weight ở rank 1.

6. **Class 3 có một hướng mới đáng chú ý nhưng chưa đủ bằng chứng triển khai:
   FPNet dự đoán fingerprint -> decoder sinh cấu trúc đúng formula -> verifier
   chọn một candidate -> chèn vào rank 2/3.** Trên panel 234 natural product,
   top candidate trùng truth khoảng `14%` khi lấy 256 mẫu. Đây là tín hiệu
   panel, không phải MRR end-to-end.

7. **Các bài học tiêu cực quan trọng không kém:** model dài hơn có diagnostic
   offline tốt hơn nhưng làm public score giảm; NX isomer reranker từng làm
   `0.472 -> 0.414`; fingerprint Tanimoto tốt hơn không tự động làm MRR tốt
   hơn. Phải chọn theo Recall/MRR end-to-end, không theo loss, Tanimoto hoặc
   một diagnostic có candidate set khác.

## 2. Trạng thái leaderboard và public frontier

Snapshot leaderboard đọc ngày 2026-11-11:

| Hạng | Team | Public MRR@25 |
|---:|---|---:|
| 1 | Shehab Alshehabi | 0.540 |
| 2 | democat | 0.539 |
| 3 | Oleksandr Parfionov | 0.534 |
| 4 | Savko | 0.526 |
| 5-9 | nhiều team | 0.500-0.504 |

Best public pipeline hiện có trong repo là code `0.487`, được kéo từ
[alexchilton/casmi26-lb-0-487](https://www.kaggle.com/code/alexchilton/casmi26-lb-0-487-peaks-to-structures-scorer).
Notebook mới
[ozertuu/0-500-casmi26-dual-neural-physical-isomer](https://www.kaggle.com/code/ozertuu/0-500-casmi26-dual-neural-physical-isomer)
tự ghi `0.500+` trong title; đây là claim của trang notebook, không phải số
điểm mà báo cáo này đã tái lập.

Việc tìm theo tên bốn team top đầu bằng Kaggle CLI không trả về public
notebook gắn trực tiếp với các team đó. Điều này không chứng minh họ không có
notebook private; chỉ có nghĩa là không thể suy ra phương pháp của họ từ source
public hiện có.

Notebook
[Why #1 Is #1 - Gap Analysis](https://www.kaggle.com/code/cosmorin/why-1-is-1-enveda-casmi26-gap-analysis)
đưa ra một kết luận vẫn còn giá trị: các public notebook top cũ dùng chung một
family engine và khác nhau chủ yếu ở overlay. Gap analysis đó dừng ở top
`0.504` ngày 25/10, nên không còn phản ánh leaderboard hiện tại, nhưng lập
luận “overlay đã bão hòa, phải nhìn candidate recall và model” vẫn đúng.

## 3. Các notebook đã kéo và đọc

Các source được kéo bằng Kaggle CLI account-289:

| Notebook/dataset | Vai trò trong khảo sát |
|---|---|
| `heliosli/casmi26-0-488` | ExtLib, RR3, Class-3 generation/verifier |
| `pablodiegoo/enveda-casmi26-starter-notebook` | Starter 7 stage, mass prior, dual scorer |
| `avazaku/casmi26-evidence-lab` | Bản source thể hiện rõ các cell bị ẩn |
| `ozertuu/0-500-casmi26-dual-neural-physical-isomer` | RR8, ExtLib, mass prior, NP promotion |
| `zz3t3rn41/casmi26-peaks-to-structures-v2` | Fork cùng family với ozertuu |
| `alexchilton/casmi26-lb-0-487-peaks-to-structures-scorer` | Base public 0.487 |
| `guhongbin/casmi26-v589-alex0484-extlib` | ExtLib variant |
| `guhongbin/casmi26-v591-massbank-only` | Ablation MassBank-only |
| `prvsiyan/analog-propagation-casmi-2026-baseline` | Validation và analog propagation có tài liệu |
| `qiaoxinang/casmi-2026-analog-ranker` | Baseline analog cũ, không phải LTR mới |
| `prvsiyan/casmi26-self-trained-scorer-seeds` | Hai scorer seed và kết quả holdout |
| `stardjyeah/casmi26-ltr-ranker` | 7-feature listwise ranker |
| `xiangqizhang/casmi26-isdb-astra` | ISDB/CFM-ID predicted spectra index |
| `popwenman/casmi26-scorer-train-v80` | Notebook train scorer 80 epoch |
| `alexchilton/casmi26-scorer-train-v80` | Bản sao cùng code với popwenman |

Dataset `prvsiyan/casmi26-self-trained-scorer-seeds` tải được, nhưng kernel
cùng tên không public. Dataset `casmi26-ltr-ranker` chứa checkpoint và report,
không chứa code tạo feature hay train. Vì vậy các con số của hai nguồn này phải
được đọc là số tác giả công bố, không phải kết quả đã tái lập.

## 4. Những gì thật sự thay đổi trong các notebook mới

### 4.1 External spectral-library rank-1 promotion

Code của `pablodiegoo` và `ozertuu`:

- so query với reference theo ion mode;
- dùng precursor window `10 ppm + 0.002 Da`;
- dùng cosine trên sqrt-intensity, tolerance đỉnh `0.015 Da`;
- yêu cầu tối thiểu `4` matched peak;
- chặn nếu pipeline đã có library confidence `>= 0.90`;
- đưa structure khớp vào rank 1, hoặc chèn và cắt list còn 25.

Trong source của `pablodiegoo`/`ozertuu`, threshold thực thi là `0.80`, không
phải `0.85` như comment ở đầu một số cell. Fork khác dùng `0.82`. Điều này
quan trọng vì mỗi lần đổi threshold là một experiment khác.

Source `avazaku` thêm `mass_compatible(ref_smiles, neutral_mass)` trước khi
chấm cosine. Source `pablodiegoo` và `ozertuu` không gọi hàm này trong ExtLib
overlay. Vì vậy claim “measured spectral hit + neutral-mass agreement” không
đúng cho mọi fork.

Source MassBank harmonized được dựng lại precursor bằng:

```python
prec = exact_mass + 1.007276 * mode
```

Đây là precursor giả định `[M+H]+`/`[M-H]-`, không phải adduct thật của từng
reference. Với `[M+Na]+`, `[M+NH4]+` hoặc formate, precursor window có thể
loại mất hit đúng hoặc tạo hit sai. Muốn dùng source này phải giữ `adduct` nếu
có, hoặc tách riêng các record không xác định adduct.

Ba nguồn cần phân biệt:

- `takumuhata/casmi26-extlib`;
- MassBank harmonized;
- GNPS/MSnLib được nhắc trong một số Markdown.

Code `_apex_extlib_overlay` trong các notebook đã đọc chỉ load Source A
(`ext_meta.parquet`, `ext_mz.npy`, `ext_in.npy`) và Source B
(`spectra.parquet`). Nó không load GNPS hay MSnLib. Markdown nhắc GNPS/MSnLib
không được dùng làm bằng chứng rằng code đã dùng các nguồn đó.

Artifact smoke hiện có:

```text
artifacts/c2union487smoke_out/apex_extlib_audit.json
  molecules: 400
  hits: 0
  promoted: 0
```

Đây chỉ là visible smoke, không phải hidden score. Nhưng nó đủ để nói rằng
không được gọi ExtLib là “gain đã kiểm chứng” chỉ vì code chạy không lỗi.

### 4.2 timsTOF mass prior và Mass rank-1 rule

Code verified:

```text
MASS_CENTER = -1.5 ppm
MASS_FREE   = 3.0 ppm
MASS_FULL   = 8.0 ppm
MASS_W      = 0.15
MASS_LEAD_OFF = 5.0 ppm
MASS_LIB_TAU  = 0.90
```

Logic:

1. Tính neutral mass từ precursor và adduct.
2. Tính exact mass của từng candidate.
3. Nếu lệch khỏi center quá `3 ppm`, phạt dần đến `-0.15`.
4. Với rank 1: nếu lệch hơn `5 ppm`, library `< 0.9`, thì xét rank 2-3 trong
   `±3 ppm`.

Đây là một prior vật lý hợp lý và rẻ, nhưng không giải quyết đồng phân cùng
formula. Smoke log cho thấy 447 candidate bị phạt, 420 candidate lệch hơn
`5 ppm`, nhưng leader moves bằng `0` trong visible run; vì vậy không được dùng
smoke để kết luận gain hay loss.

### 4.3 RR8 learned same-formula isomer reranker

Đây là layer mới đáng chú ý nhất trong notebook `ozertuu`.

Code verified từ model nén trong cell RR8:

- objective: `lambdarank`;
- `num_tree_per_iteration=1`, 200 tree;
- 102 feature;
- model hash
  `3b80e1c9adf90721c99bb4e817a05379dd8b26e0988a001bd112330a66d9122b`;
- feature hash
  `aec9012e72324095308af81c1408aa36f6a44cb00f6d4389e87529a68329d176`.

Feature groups:

- phần trăm intensity được giải thích bởi fragment sau 0, 1, 2 bond cleavage;
- top-k peak explanation;
- high-mass/low-mass explanation;
- mass error;
- số fragment và đặc tính candidate: ring, aromatic, O, N, heavy atom;
- neutral-loss agreement/clash cho nước, CO2, acid, đường, sulfate, v.v.;
- bản sao centered theo từng candidate list.

Safety rules:

- chỉ xét candidate cùng molecular formula với leader;
- bỏ qua molecule có library confidence `>= 0.9`;
- đóng băng structure đã có trong training set;
- không đổi candidate set, chỉ hoán vị;
- rank 1 luôn frozen;
- `alpha=0.25`, budget tối đa 1.800 giây.

Điểm mạnh của thiết kế là nó nhắm đúng lỗi còn lại: same-formula isomers.
Điểm yếu là chưa có public ablation tách riêng RR8 khỏi ExtLib và NP promotion.
Không được gán toàn bộ gain của notebook `0.500+` cho RR8.

### 4.4 MSI library promotion và natural-product promotion

Fork `ozertuu` thêm hai rule mà starter `pablodiegoo` không bật:

1. **MSI Level-1 library leader promotion**
   - nếu leader không có spectral-library flag;
   - runner-up có flag;
   - runner-up nằm trong baseline rank `<= 3` và neural rank `<= 3`;
   - thì đưa runner-up lên rank 1.

2. **Natural-product promotion**
   - chỉ áp dụng khi library confidence `< 0.80`;
   - runner-up có neural rank tốt hơn leader;
   - runner-up là natural product, leader thì không;
   - score runner-up vượt leader ít nhất `0.048`.

Đây là các rule kéo rank 1, nên risk cao hơn tail rerank. `pablodiegoo` đặt
`NP_PROMO_MARGIN=None`, tức khóa rank 1. `ozertuu` đặt `0.048`. Vì vậy hai
notebook không cùng behavior dù có nhiều cell giống nhau.

### 4.5 Neural ensemble

Starter `pablodiegoo` dùng:

```text
0.5 * z(public_v1) + 0.5 * z(v80)
```

cho cả final list và outsider list. Code có cơ chế fallback nếu một scorer
không có candidate row. Model self-trained seed được train từ public kit với:

- 2048-bit fingerprint;
- 96 peak tối đa;
- transformer 3 layer, width 192, 6 head;
- 80 epoch tối đa, early stopping;
- hard negative 16, negative pool 128;
- best diagnostic MRR@25 `0.641` và `0.655`.

Hai diagnostic này là optimistic: tác giả chọn epoch trên chính holdout đó và
final model được refit trên toàn bộ data, nên không thể dùng để dự đoán hidden.

Notebook `ozertuu` hiện tại chỉ thấy hai model scorer trong run cell
(public + một extra model), dù title gọi “dual-neural”; các notebook khác có
title “quad-neural” đôi khi chỉ là bản chưa chạy hoặc không nối đủ seed.
Trước khi tin một ensemble, phải grep log xem có đúng số `OURS BUNDLE READY`,
`ENSEMBLE neural` và `TIMING` cho từng scorer không.

### 4.6 InChIKey14 dedup, outsider fill và LOTUS backfill

Code verified:

- dedup theo metric key 14 ký tự sau tautomer canonicalization;
- first occurrence được giữ;
- slot trống được backfill từ list CUSTOM, list V2, outsider đã score, rồi
  LOTUS trong `±15 ppm`;
- fallback cuối cùng mới lấy lại candidate trùng key.

Đây là phần “không làm hại rank 1” nếu chỉ backfill slot trống. Tuy nhiên
outsider và LOTUS vẫn có thể chiếm các slot mà một candidate đúng khác đang
dùng. Vì vậy cần đo riêng coverage và MRR, không chỉ nhìn số slot được lấp.

### 4.7 CES-FSE và TAP-SV

Cell Stage 7 của starter có:

- `compute_flash_spectral_entropy`;
- `compute_entropy_similarity`;
- `tautomer_aggregated_planar_voting`.

Nhưng cell chỉ gọi `_apex_extlib_overlay`. Không có call nào tới hai hàm
entropy và không có call nào tới `tautomer_aggregated_planar_voting`. Dòng:

```text
Stage 7 ExtLib + CES-FSE + TAP-SV active
```

chỉ là text được in ra. CES-FSE/TAP-SV chưa phải một ablation có thể tái lập
trong code này.

## 5. Learned ranker: hướng có validation tốt nhất

Pipeline mở của Majyles là nguồn rõ ràng nhất về một candidate ranker đúng
nghĩa:

- code: <https://github.com/Majyles/kaggle-casmi-2026>
- thảo luận cuộc thi:
  <https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/756504>
- public LB của pipeline: `0.313`.

Không cần chép toàn bộ pipeline này. Phần đáng học là cách xây dựng bài toán
ranker:

### 5.1 Feature

Bảng feature cuối có 20 cột, gồm 17 feature gốc và 3 feature dẫn xuất:

- analog score ở power 16, 4, 1;
- analog score tương đối và rank trong molecule;
- identity similarity và số spectrum hỗ trợ;
- Tanimoto tới analog tốt nhất và top-10;
- candidate có spectrum visible trong condition hiện tại hay không;
- candidate có trong COCONUT hay không;
- NP-likeness;
- mass error ppm và exact mass;
- số candidate và số query spectrum;
- rank của identity similarity và Tanimoto.

Điểm quan trọng: `has_visible_spectra` phải được tính theo reference **được
phép nhìn thấy trong điều kiện mô phỏng**, không phải theo toàn bộ library.
Nếu không, Class 2 simulation sẽ học một shortcut không tồn tại trên hidden
test.

### 5.2 Objective và grouping

- một group = một molecule trong một condition;
- `LightGBM LGBMRanker(objective="lambdarank")`;
- row phải liền nhau theo group;
- class 1 và class 2 được weighted theo tỷ lệ test giả định
  `0.16 / 0.45`;
- column `condition` không được đưa vào feature, vì hidden test không cho biết
  class.

### 5.3 Validation

Pipeline này mô phỏng:

- Class 1 cùng instrument;
- Class 1x, ẩn toàn bộ instrument family để buộc cross-instrument;
- Class 2, ẩn toàn bộ spectrum của structure;
- lọc các Class-1 query mà sau khi ẩn instrument không còn reference nào,
  vì chúng thực chất là Class 2.

Kết quả công bố:

| Model | Class 1 A | Class 2 A | Class 1 B | Class 2 B |
|---|---:|---:|---:|---:|
| Hand formula | 0.881 | 0.613 | 0.724 | 0.545 |
| LightGBM ranker | 0.857 | 0.673 | 0.758 | 0.618 |
| Final ranker + subset A | 0.86 CV | - | - | evaluated on B |

Paired gain của ranker so với formula:

- subset A: `+0.018`, 95% CI `[+0.008, +0.029]`;
- subset B: `+0.037`, 95% CI `[+0.030, +0.045]`.

Public LB chỉ tăng `0.295 -> 0.313`, tức vẫn trong noise của public split
nhưng cùng hướng với local validation. Đây là ví dụ tốt về “local dự đoán
đúng chiều, nhưng public không đủ để xác nhận chính xác”.

### 5.4 7-feature listwise ranker

Dataset `stardjyeah/casmi26-ltr-ranker` chứa MLP `7 -> 64 -> 64 -> 1` và report:

| Metric | Feature-0 baseline | LTR |
|---|---:|---:|
| coverage@25 | 0.7635 | 0.7740 |
| top-1 | 0.4000 | 0.5500 |
| MRR@25 | 0.5137 | 0.6126 |

Feature:

1. weighted Tanimoto trên top-15 neighbor;
2. max Tanimoto tới neighbor;
3. số neighbor có Tanimoto `> 0.30`;
4. absolute mass error ppm;
5. `log1p` số spectrum train của structure;
6. `log1p` window size;
7. SMILES length / 100.

Tôi đã mở checkpoint và xác nhận shape `7 -> 64 -> 64 -> 1`, stored metrics
`n=960`, `MRR=0.6139`. Tuy nhiên dataset không có code tạo feature/train và
không có split file, nên **chưa thể coi con số này là tái lập được**. Nó chỉ
cho thấy tín hiệu đủ mạnh để đáng thử trên holdout của repo.

## 6. ISDB Astra: hướng dữ liệu mới

Dataset:
<https://www.kaggle.com/datasets/xiangqizhang/casmi26-isdb-astra>

Nội dung:

- nguồn Zenodo `14887271`, CC BY 4.0;
- 298.084 predicted spectra;
- 150.455 structures;
- CFM-ID 4.4.7, positive/negative energy sum;
- code retrieval + postprocess công khai.

Code retrieval:

- neutral window `20 ppm`;
- top 5 predicted spectra;
- weighted cosine trên bin `m/z * 50`;
- RRF base weight `1/(3+rank)`, proposal weight `0.5/(3+rank)`;
- list-level gate cosine `>= 0.30`;
- dedup theo tautomer InChIKey14.

Điểm cần hiểu đúng: ISDB Astra là **predicted spectra cho các structure đã
biết**, không tạo ra structure mới. Nó có thể là một forward-model evidence
channel cho Class 1/2, không giải quyết Class 3 ngoài database.

Dataset này chưa có report score trong lần khảo sát. Muốn thử, phải chạy trên
cùng base và so paired Recall/MRR; không được so trực tiếp với một notebook
khác có candidate pool khác.

## 7. Class 3: notebook Heliosli đã làm gì

Notebook `heliosli/casmi26-0-488` có code cho ba hướng:

### 7.1 Decoder sinh cấu trúc có điều kiện

Đầu vào:

- ảnh fingerprint do FPNet fold-safe model 0 dự đoán;
- molecular formula của rank 1 hiện tại;
- decoder `denovo_v3`;
- 256 sample.

Decoder sinh SMILES; structure chỉ được giữ nếu:

- SMILES parse được;
- formula khớp chính xác formula hiện tại;
- InChIKey14 chưa có trong list hiện tại.

### 7.2 Verifier

Verifier là conditional logit fit trên panel 234 natural product. Feature:

- `log1p(sample count)`;
- decoder log-likelihood;
- FPNet fingerprint dot product;
- fragment explanation;
- các biến thể neutral loss.

Trọng số trong code:

```text
count        +0.3130
loglik       +1.6047
fp dot       +1.1329
fragment     +0.8021
fr1h1        -0.2414
fr2h2        -0.2729
fr2h2_top10  +0.0375
```

Trên panel 256 sample, top candidate trùng truth `14.0%`; chỉ dùng sample
count được `11.7%`. Đây là mức tín hiệu thật nhưng không đủ để nói generator
Class 3 đã “giải được”.

### 7.3 Chèn candidate

Rule an toàn:

- không đổi rank 1;
- candidate sinh ra chỉ được chèn vào rank 2 hoặc rank 3;
- chỉ chèn khi verifier probability `>= 0.47` và generated pool `>= 3`;
- nếu đã có trong list thì bỏ qua;
- list vẫn giữ tối đa 25.

Đây là thiết kế đúng hướng: generation chỉ được dùng khi verifier đủ tự tin.
Nhưng notebook phụ thuộc vào `denovo_v3.pt`, `denovo_zstats.npz`, FPNet
fold-safe và joint ranker/RT dataset. Không phải mọi asset đều có trong source
public mà repo này đang có. Kết quả `0.488` của trang notebook không tách được
đóng góp của decoder, verifier, RR3, FRIGID và các overlay khác.

**Asset audit 2026-11-11:** kernel metadata không attach `denovo_v3.pt`,
`denovo_zstats.npz` hay `denovo_model.py`; cell `_pushgen_a` in
`[pushgen] skipped: missing ...` và cell B không chèn gì. Vì vậy `0.488`
không chứng minh channel Class-3 generator đã chạy.

Panel 250-NP có sẵn cho một thay thế hẹp: LightGBM verifier trên scenario
`structure_removed_from_pool` tăng OOF `MRR@25` từ `0.3605` lên `0.3910`
(`+0.0305`, 95% CI `[+0.0149, +0.0473]`, coverage `99/250` không đổi).
Bỏ toàn bộ feature FPNet vẫn `0.3910`; ranker + metadata thuần còn `0.3847`.
Đây là panel evidence, chưa phải hidden-test. Xem
[`docs/class3-panel-verifier.md`](class3-panel-verifier.md).

## 8. Các negative result phải nhớ

Các kết quả dưới đây là từ notebook hoặc từ artifact, không phải suy đoán:

| Thay đổi | Kết quả |
|---|---:|
| Long-trained spectrum model thay cho public v1 | `0.472 -> 0.453` |
| NX isomer reranker weight 2 | `0.472 -> 0.414` |
| Long-trained model trên order 0.75 + fragment check | `0.461 -> 0.453` |
| ExtLib smoke visible | `0 hits`, `0 promoted` |
| Class-2 union + GLACIER local 248 query | `0.4509 -> 0.4775` |
| 250k spectrum-fingerprint Tanimoto | proxy Tanimoto tăng, parent MRR giảm |
| Direct candidate scoring bằng fingerprint model | Recall `25/192`, MRR `0.0697` |

Điều này dẫn đến ba quy tắc:

1. Không đổi rank 1 nếu chưa có evidence paired rất mạnh.
2. Không chọn model theo validation loss, Tanimoto, hoặc một diagnostic có
   candidate set khác với evaluator.
3. Mọi thứ phải được đo bằng `Recall@25`, `MRR@25`, coverage và bootstrap
   theo molecule.

## 9. Nghiên cứu ngoài Kaggle: bài học cho dạng bài toán

### 9.1 Spectral similarity và retrieval

- **Spectral entropy similarity** là một cải thiện có cơ sở so với dot-product
  cho small molecule: Li et al., Nature Methods 2021,
  <https://doi.org/10.1038/s41592-021-01331-z>.
- **MS2DeepScore** học similarity từ cấu trúc thay vì chỉ so peak:
  <https://doi.org/10.1186/s13321-021-00558-4>.
- **Spec2Vec** học embedding cho fragment:
  <https://doi.org/10.1371/journal.pcbi.1008724>.

Nhưng Class 1 trong competition đã gần bão hòa. Các phương pháp này có thể
giúp cross-instrument match; không nên kỳ vọng chúng tự giải Class 2/3.

### 9.2 Fingerprint và de novo

- **SIRIUS 4 / CSI:FingerID** dự đoán formula, fingerprint và xếp hạng cấu
  trúc candidate: <https://doi.org/10.1038/s41592-019-0344-8>.
- **MSNovelist** sinh cấu trúc de novo từ fingerprint/formula:
  <https://doi.org/10.1038/s41592-022-01486-3>.
- **End-to-end spectrum-to-structure bằng transformer** có điều kiện formula
  và test-time tuning đạt Top-1 `3.16%` trên MassSpecGym và `12.88%` trên
  NPLIB1 (Mismetti et al., 2025, <https://arxiv.org/abs/2510.23746>). Ngay cả
  SOTA end-to-end vẫn rất khó đạt top-1; giá trị thực dụng nằm ở candidate
  list có cấu trúc hợp lý để rerank. Điều này củng cố hướng
  “generator + verifier, chỉ chèn rank 2/3” thay vì thay rank 1.
- **DreaMS** là self-supervised representation từ hàng triệu spectrum, không
  phải generator cấu trúc độc lập:
  <https://doi.org/10.1038/s41587-025-02663-3>.

Heliosli đang làm một phiên bản competition-specific của pipeline
fingerprint -> de novo structure -> verifier. Đây là hướng hợp lý hơn
spectrum-to-SMILES một stage.

### 9.3 Forward spectrum prediction

- **CFM-ID** dự đoán spectrum từ structure:
  <https://doi.org/10.1093/nar/gku436>.
- **MassFormer** dùng graph transformer:
  <https://arxiv.org/abs/2111.04824>.
- MassSpecGym benchmark hỗ trợ cả retrieval, de novo generation và spectrum
  simulation: <https://arxiv.org/abs/2410.23326>.

Forward model hữu ích để rerank isomer, nhưng model yếu có thể tạo signal
ngược. Trong notebook GS_EGNN, true structure chỉ thắng decoy khoảng `35%`;
đó chưa đủ để thay thế spectral/neural evidence, nhưng có thể là một feature
trong ranker nếu được calibration đúng.

### 9.4 Evaluation pitfalls

Bài **MassSpecGym in the Wild** (arXiv 2026) rà soát 26 paper và tìm thấy
issues đánh giá ở ít nhất 17 paper, gồm leakage, shortcut và metric
divergence:
<https://arxiv.org/abs/2606.19624>.

Đây là lời cảnh báo trực tiếp cho CASMI26: candidate có reference spectrum
trong train, provenance của pool, hoặc identity match quá dễ đều có thể tạo
metric đẹp nhưng không transfer.

## 10. Đề xuất thứ tự thử tiếp

### Ưu tiên 1: learned candidate ranker trên holdout Class-2 hiện có

Không cần đổi submission ngay. Tạo một bảng candidate-row từ
`artifacts/c2_candidate_union/selected_candidates.csv` với các feature đã có:

- base rank/score;
- engine rank;
- PubChem rank;
- GLACIER/ICEBERG score;
- mass ppm;
- library score;
- formula compatible;
- analog Tanimoto;
- fragment explanation;
- natural-product flags;
- candidate source.

Train LightGBM `lambdarank` bằng GroupKFold theo molecule, so với base và
tail-safe union. Chỉ chấp nhận nếu:

- coverage không giảm;
- MRR paired tăng;
- bootstrap CI không chứa 0;
- rank 1 không bị đổi hoặc được bảo vệ tuyệt đối.

Đây là bước có expected value cao nhất vì tận dụng dữ liệu local đã có và
không phụ thuộc model mới.

Kết quả train thực tế (2026-11-11) xác nhận điều này chỉ đúng **trong domain
MassBank**: tail-safe LTR đạt `0.5114` so với base `0.4509`, nhưng transfer
sang timsTOF holdout lại giảm `0.8052 -> 0.7866`. Holdout còn có bẫy
`prefusion` gần oracle do pool/FPNet chứa evaluation structure. Đọc
[`docs/class2-ltr-ranker.md`](class2-ltr-ranker.md) trước khi dùng lại
feature list/rank.

### Ưu tiên 2: RR8 chỉ như một ablation độc lập

Nếu tái lập được candidate evidence và fragment scorer:

- chạy `V8=MASS` làm control;
- chạy thêm `RR8` với `alpha=0.25`;
- giữ library gate `0.9`, rank 1 frozen;
- log số list changed, top-1 changed, candidate-set errors;
- so paired MRR trên cùng query.

Không bật đồng thời ExtLib, NP promotion và RR8 trong lần đo đầu tiên. Nếu
không tách được layer, sẽ không biết layer nào đóng góp.

### Ưu tiên 3: ExtLib chỉ sau khi sửa ba lỗi

1. So precursor/adduct theo đúng reference record, không dựng lại mọi
   MassBank record bằng proton.
2. Bắt buộc mass compatibility với neutral mass của query.
3. Log riêng `reference_source`, `matched_peaks`, `cosine`, `ppm_error`,
   `promoted` và `already_in_list`.

Chỉ thử trên query chưa có library match mạnh. Nếu một external hit không qua
mass gate, không được promote.

### Ưu tiên 4: Class-3 generator có verifier

Không train thêm một spectrum-to-SMILES một stage nếu chưa có verifier và
formula constraint. Hướng đáng thử:

1. dùng fingerprint model hiện có để tạo embedding;
2. sinh nhiều candidate đúng formula, có thể từ decoder hoặc edit rule;
3. dedup theo InChIKey14;
4. score bằng fragment explanation, fingerprint dot product, likelihood và
   mass;
5. chèn tối đa một candidate vào rank 2/3;
6. đo `Recall@25` và MRR, không đo top-1 của generator đơn lẻ.

Trên dữ liệu hiện có, generator phải vượt baseline analog editing trên cùng
timsTOF holdout trước khi được nối vào submission.

### Không ưu tiên

- tăng neural weight ở rank 1;
- thêm nhiều model vào ensemble mà không kiểm tra diversity;
- dùng CES-FSE/TAP-SV chỉ vì log ghi “active”;
- mở rộng PubChem không kiểm soát;
- chọn checkpoint theo validation loss/tanimoto;
- tối ưu threshold trên public LB.

## 11. Nguồn chính

### Kaggle code

- <https://www.kaggle.com/code/heliosli/casmi26-0-488>
- <https://www.kaggle.com/code/pablodiegoo/enveda-casmi26-starter-notebook>
- <https://www.kaggle.com/code/avazaku/casmi26-evidence-lab>
- <https://www.kaggle.com/code/ozertuu/0-500-casmi26-dual-neural-physical-isomer>
- <https://www.kaggle.com/code/ozertuu/casmi26-0-500-quad-neural-ensemble-extlib>
- <https://www.kaggle.com/code/zz3t3rn41/casmi26-peaks-to-structures-v2>
- <https://www.kaggle.com/code/alexchilton/casmi26-lb-0-487-peaks-to-structures-scorer>
- <https://www.kaggle.com/code/guhongbin/casmi26-v589-alex0484-extlib>
- <https://www.kaggle.com/code/guhongbin/casmi26-v591-massbank-only>
- <https://www.kaggle.com/code/prvsiyan/analog-propagation-casmi-2026-baseline>
- <https://www.kaggle.com/code/qiaoxinang/casmi-2026-analog-ranker>
- <https://www.kaggle.com/code/cosmorin/why-1-is-1-enveda-casmi26-gap-analysis>

### Kaggle datasets

- <https://www.kaggle.com/datasets/prvsiyan/casmi26-self-trained-scorer-seeds>
- <https://www.kaggle.com/datasets/stardjyeah/casmi26-ltr-ranker>
- <https://www.kaggle.com/datasets/xiangqizhang/casmi26-isdb-astra>
- <https://www.kaggle.com/datasets/takumuhata/casmi26-extlib>
- <https://www.kaggle.com/datasets/samartalwar/casmi-2026-spectral-library-massbankharmonized>

### Discussion và code ngoài Kaggle

- <https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/756504>
- <https://github.com/Majyles/kaggle-casmi-2026>
- <https://github.com/pluskal-lab/MassSpecGym>

### Paper

- DreaMS: <https://doi.org/10.1038/s41587-025-02663-3>
- MS2DeepScore: <https://doi.org/10.1186/s13321-021-00558-4>
- Spec2Vec: <https://doi.org/10.1371/journal.pcbi.1008724>
- SIRIUS 4 / CSI:FingerID: <https://doi.org/10.1038/s41592-019-0344-8>
- MSNovelist: <https://doi.org/10.1038/s41592-022-01486-3>
- CFM-ID: <https://doi.org/10.1093/nar/gku436>
- Spectral entropy similarity:
  <https://doi.org/10.1038/s41592-021-01331-z>
- MassFormer: <https://arxiv.org/abs/2111.04824>
- MassSpecGym: <https://arxiv.org/abs/2410.23326>
- MassSpecGym v1.5 / evaluation audit: <https://arxiv.org/abs/2606.19624>
- Test-time tuned end-to-end de novo:
  <https://arxiv.org/abs/2510.23746>

