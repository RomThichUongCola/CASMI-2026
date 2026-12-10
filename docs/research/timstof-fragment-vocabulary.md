# Class-3 fragment vocabulary và spectral parent rerank — Phase 3–4

## Mục tiêu

Phase 3 chỉ tối ưu Class 3: tái tạo cấu trúc không có trong gallery từ phổ
timsTOF bằng analog parent + fragment replacement. Class 1/2 ranking không nằm
trong tiêu chí chọn thuật toán.

Metric chính là InChIKey14 sau chuẩn hóa tautomer, Recall@25 và MRR@25 trên
timsTOF key holdout.
Class-3 proxy MassBank chỉ là stress test ngoài domain, không dùng để chọn
parent count, support threshold hay scorer.

## Dữ liệu Class 3

- Gallery: 140.319 cấu trúc timsTOF train.
- Query báo cáo: 192 timsTOF structure bị giữ khỏi gallery theo key.
- `0/192` query trùng key với snapshot COCONUT candidate hiện có
  (`723.896` key) và snapshot PubChem candidate (`1.939.476` dòng).
- `0/31` proxy query trùng key với hai snapshot trên.
- Không dùng proxy hoặc query structure để mine vocabulary.

## Phương pháp

Mỗi structure được cắt một bond ngoài vòng bằng RDKit MMPA:

```text
molecule -> core + substituent
```

Substituent được gom theo attachment context gồm:

- nguyên tố gắn vào core;
- aromatic hay aliphatic;
- bond order;
- bậc của nguyên tử gắn;
- formal charge.

Vocabulary chỉ giữ substituent có support tối thiểu `5`, tối đa `40`
substituent/context, core tối thiểu `5` heavy atom và substituent tối đa `8`
heavy atom.

Full gallery tạo được 11 context và 411 substituent entries. Ví dụ context
O-ether chứa methyl, ethyl, isopropyl, propyl, cyclopropyl và các nhóm lớn hơn.

Candidate replacement được tạo bằng cách zip core của parent với substituent
thay thế, sau đó bắt buộc:

- SMILES sanitize và canonicalize;
- neutral mass trong `10 ppm`;
- InChIKey14 sau chuẩn hóa tautomer chưa xuất hiện;
- fragment support được cộng vào score với bonus có giới hạn.

Phase 4 thêm một tùy chọn rerank parent trước khi edit:

- lấy một parent pool bằng DreaMS cosine;
- tính cosine giữa phổ gốc của query và từng parent, lấy cặp phổ giống nhất;
- xếp lại theo `0,75 * DreaMS + 0,25 * peak cosine`;
- giữ `8` parent cuối cùng rồi chạy đúng fragment/manual editing của Phase 3.

Pool `64` là cấu hình ban đầu. Ablation tăng lên `128` rồi `256` cho thấy
pool `256` là cấu hình mặc định mới; đây vẫn là rerank deterministic, không
train thêm.

Cấu hình này không dùng ground-truth formula, InChIKey hay dữ liệu proxy để chọn
parent.

## Kết quả timsTOF

| Cấu hình | Exact generated / Recall@25 | Generated MRR@25 | Mixed MRR@25 | Median generated | Median fragment |
|---|---:|---:|---:|---:|---:|
| Phase 2, seed 0 | `5/192` / `5/192` (`2,60%`) | `0,0128` | `0,00470` | `5,5` | `0` |
| Phase 3, seed 0 | `17/192` / `17/192` (`8,85%`) | `0,0488` | `0,0371` | `9,0` | `2,0` |
| Phase 4, seed 0 | `27/192` / `26/192` (`13,54%`) | `0,0762` | `0,0673` | `9,0` | `2,0` |
| Phase 5, seed 0 | `27/192` / `26/192` (`13,54%`) | `0,0774` | `0,0685` | `9,0` | `2,0` |
| Phase 2, seed 1 | `2/192` / `2/192` (`1,04%`) | `0,00781` | `0,00625` | `2,0` | `0` |
| Phase 3, seed 1 | `9/192` / `9/192` (`4,69%`) | `0,0321` | `0,0284` | `6,0` | `2,0` |
| Phase 4, seed 1 | `9/192` / `9/192` (`4,69%`) | `0,0333` | `0,0297` | `5,0` | `1,0` |
| Phase 5, seed 1 | `12/192` / `12/192` (`6,25%`) | `0,0406` | `0,0369` | `5,0` | `1,0` |

So với Phase 2, Phase 4 tăng `+10,94` điểm Recall@25 ở seed 0 và `+3,65`
điểm ở seed 1. So với Phase 3, seed 0 tăng thêm 10 hit top-25; seed 1 không
đổi Recall nhưng generated MRR tăng nhẹ.

Phase 5 mở parent pool lên `256`: seed 0 giữ nguyên Recall và tăng MRR nhẹ;
seed 1 tăng thêm 3 hit so với Phase 4.

Trong 26 hit top-25 của seed 0, 22 hit lấy method `fragment` và 4 hit là
manual. Seed 1 có 8/9 hit là fragment.

Ablation parent retrieval cho thấy gain đến từ spectral rerank, không phải
mass filter:

- median max parent Tanimoto tăng `0,358 → 0,462` ở seed 0;
- tăng `0,324 → 0,399` ở seed 1;
- lọc parent theo neutral mass chỉ làm mất 1–2 hit, nên mass không phải nút thắt.

Ở seed 0, 27 target được sinh nhưng 26 target vào top-25; một target có rank
cao hơn 25. Seed 1 giữ nguyên hit set, thay đổi chủ yếu ở thứ hạng.

## Class-3 proxy stress test

Chạy đúng vocabulary và hyperparameter đã khóa ở timsTOF trên 31 proxy cases:

| Metric | Kết quả |
|---|---:|
| Exact generation / Recall@25 | `0/31` |
| Generated MRR@25 | `0` |
| Mixed MRR@25 | `0` |
| Median generated candidate | `0` |
| Median mixed candidate | `4` |
| Median max parent Tanimoto | `0,185` |
| Query có ít nhất 1 generated candidate | `9/31` |
| Query có ít nhất 1 fragment candidate | `5/31` |

Đây là domain gap rõ. 22/31 proxy query không sinh được candidate nào; parent
DreaMS gần nhất cũng kém hơn đáng kể so với timsTOF.

Không nên so trực tiếp `0/31` với analog/fingerprint channel `Recall@25 =
0,161` trên proxy vì channel cũ dùng external candidate pool và scoring khác.
Kết quả này chỉ nói rằng vocabulary học từ timsTOF train chưa chuyển được sang
MassBank proxy.

Với spectral parent rerank đã khóa ở timsTOF, proxy vẫn `0/31`; median parent
Tanimoto chỉ tăng `0,185 → 0,193` và median mixed candidate giảm từ `4` còn
`1`. Không có bằng chứng rerank này chuyển được sang domain MassBank.

Pool `256` cũng không chuyển được sang proxy: vẫn `0/31`, median parent
Tanimoto `0,175`, median mixed candidate `0`. Đây là domain gap, không phải
lý do để tăng pool tiếp.

## Thí nghiệm train fingerprint predictor

Đã train một MLP `1024 → 1024 → 2048` từ DreaMS embedding sang Morgan radius-2
fingerprint:

- loại union holdout của cả seed 0 và seed 1: 14.367 key;
- train 126.671 structure, validation 6.666 structure;
- 12 epoch, BCE positive weight `5`, VRAM đỉnh `0,096 GiB`;
- checkpoint chọn theo validation soft Tanimoto.

Kết quả không đủ tốt để tích hợp:

- validation soft Tanimoto tốt nhất `0,149`;
- query fingerprint Tanimoto nhị phân trung vị `0,195` ở seed 0 và `0,185`
  ở seed 1;
- fingerprint-only parent rerank chỉ đạt median max parent Tanimoto `0,347`
  và `0,322`, thấp hơn raw-spectrum rerank `0,462` và `0,399`;
- thêm fingerprint với trọng số nhỏ vào fusion `DreaMS + peak cosine` chỉ
  tăng khoảng `0,002` ở seed 0 và gần như không đổi ở seed 1.

Checkpoint và metrics được giữ để tránh chạy lại cùng thí nghiệm:
`artifacts/fp_predictor_run/`. Không dùng predictor này trong pipeline hiện tại.

## Thí nghiệm pairwise parent reranker

Đã train thêm một reranker 4 feature gồm DreaMS cosine, peak cosine, fingerprint
score và mass delta, tối ưu listwise ranking theo Morgan Tanimoto giữa query và
parent. Dữ liệu spike dùng 6.000 query train, 1.500 query validation, 24 parent
mỗi query; union holdout vẫn bị loại.

Reranker học tốt hơn hand-tuned fusion trên validation phụ:
median max parent Tanimoto `0,412 → 0,424`. Tuy nhiên trên split generation thật
seed 0:

- Recall@25 giữ nguyên `26/192`;
- generated MRR@25 giảm `0,0762 → 0,0730`;
- parent median giảm nhẹ `0,462 → 0,456`, dù số query có parent `>= 0,5`
  tăng `88 → 90`.

Do đó reranker bị loại. Checkpoint và report spike nằm trong
`artifacts/parent_reranker_spike/`; không thêm runtime hoặc dependency mới vào
evaluator.

## Kiểm chứng

- `query_excluded = 192` khi mine vocabulary.
- Gallery/query key intersection bằng `0` trong mọi experiment.
- Parent key leaks bằng `0`.
- Generated mass errors nằm trong `10 ppm`: maximum lần lượt là `9,86`,
  `9,85` và `5,40 ppm` ở Phase 4 seed 0, seed 1 và proxy.
- Audit tautomer trên toàn bộ gallery: 679/140.319 gallery key và 1/192 query
  đổi so với key thô; không có query/gallery metric collision.
- Local và remote SHA-256 khớp nhau.
- Proxy embedding IDs khớp đúng thứ tự 31 accession.

Hash:

- vocabulary: `4d5fddb456f95ef4a0c88989b61c0555d2fc8820cc3bd59012cc63c6356c5cd4`
- seed 0: `d434fa1d2e3ebd0fa21732e5996ef69bffd99d25ce6d5346b9a1d6693b8f7884`
- seed 1: `f7685f9028dd90eea34f6de52b14d3e600ab58130c76c50bdc5ff7f1e96a2c45`
- proxy: `3b8fb7f03d22fb1b86e2d3544d0fcd5d4225d32c844990c1e0eac97cd0bc3f03`
- spectral seed 0: `99f2b74ebad06a78e9e92063a9f05213cfdadb280cf6015105ef7ea2497a2710`
- spectral seed 1: `58cbe8c08eb48bd4e89073180b6df633156ce6ea58e808fc047fb57c0c770026`
- spectral proxy: `a0b1f66f60844c128ba7be88050f182c95e2a9de38ad6919d1a0767422d358d0`
- pool256 seed 0: `f2594f049048546737121b1f5c95d7e7526cff0395b3a4b3e6738fdaceef67f0`
- pool256 seed 1: `a930b556c9c6abd8b03c06ce09aae8121dbb641faa0ea160448dc9bdee6595fa`
- pool256 proxy: `7151b1018f55a6b10557a043fc4d14e086dfd93cd84269bf0240efa19627c001`

## Kết luận

Spectral parent rerank là cải tiến Class-3 mạnh nhất hiện có trên timsTOF:
Recall@25 tăng trên một seed và không hồi quy trên seed còn lại, generated
MRR tăng trên cả hai, trong khi mass và leakage constraints vẫn giữ nguyên.

Tuy nhiên nó chưa phải Class-3 generator tổng quát. Proxy cho thấy cả DreaMS
và raw-spectrum cosine đều không tạo được parent phù hợp ngoài domain. Bước
tiếp theo không phải tăng rule thủ công, mà là:

1. cải thiện parent/candidate retrieval cho cấu trúc ngoài domain;
2. bổ sung external candidate library đã lọc key đánh giá;
3. chỉ sau đó mới mở rộng fragment/scaffold editing.

Phase 6 đã thử hướng 1 bằng một DreaMS retrieval adapter học trực tiếp Morgan
Tanimoto. Adapter tăng timsTOF Recall@25 lên `31/192` ở seed 0 và `13/192` ở
seed 1, nhưng proxy MassBank vẫn `0/31`. Đây là in-domain retrieval gain, chưa
phải bằng chứng tổng quát hoá. Chi tiết và quyết định tích hợp nằm trong
`docs/dreams-retrieval-adapter.md`.

## Output

- `artifacts/timstof_fragment_vocabulary.json`
- `artifacts/timstof_fragment_editing_mass.json`
- `artifacts/timstof_fragment_editing_seed1.json`
- `artifacts/class3_proxy_fragment_editing.json`
- `artifacts/timstof_fragment_editing_spectral025.json`
- `artifacts/timstof_fragment_editing_seed1_spectral025.json`
- `artifacts/class3_proxy_fragment_editing_spectral025.json`
- `artifacts/timstof_fragment_editing_spectral025_pool256.json`
- `artifacts/timstof_fragment_editing_seed1_spectral025_pool256.json`
- `artifacts/class3_proxy_fragment_editing_spectral025_pool256.json`
