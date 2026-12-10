# CONTEXT — CASMI-2026 (copy cho chatbot)

Tài liệu này là context đầy đủ cho một trợ lý AI web: đọc xong là hiểu bài toán,
pipeline, những gì đã đo đã đóng, và kỷ luật đo đạc. Cập nhật 2026-12-10.

## 1. Bài toán

Kaggle competition `enveda-CASMI26-molecule-id-mass-spectra`, deadline 2026-12-14.
Cho phổ MS/MS của một phân tử chưa biết (precursor m/z, adduct, instrument, các đỉnh
m/z + intensity), trả về danh sách tối đa 25 SMILES. Metric MRR@25: nghịch đảo hạng
của ứng viên đầu tiên whose tautomer-standardised InChIKey14 trùng đáp án. Public LB
trên ~124/400 phân tử ẩn; 1 phân tử ≈ 0.008 điểm; nhiễu ±0.002; bước thật ≥ +0.004.

## 2. Ba Class

- **Class 1** (~40%): có phổ tham chiếu của chính cấu trúc đó trong train. Pipeline
  gần như chắc chắn trúng (holdout ~0.907).
- **Class 2** (~25%): cấu trúc nằm trong bể ứng viên cuộc thi (PubChem/COCONUT) nhưng
  không có phổ tham chiếu. MRR thật 0.454 trên 248 case.
- **Class 3** (~35%): cấu trúc vắng cả bể ứng viên lẫn thư viện công khai. recall@25
  chỉ 0.161 trên 31-case proxy — nút thắt là SINH ứng viên, không phải xếp hạng.

## 3. Pipeline hiện tại (nền 0.531)

1. Engine (v3.6/v1) candidate build từ phổ + bể ứng viên — materialise runtime từ
   base64 blob + pin SHA-256, nguồn sự thật là cell notebook chứ không phải bản extract.
2. Fusion + ICEBERG/GLACIER (mô hình phổ dự đoán) + parent-spectrum reranking.
3. Neural rank-1 swap (base `sanpier/casmi26-lb-0-531-neural-rank-1-swap`).
4. H20d OOF stacker (6 features, LogisticRegression C=0.05) + ConsSwap consensus.

Điểm LB: nền 0.531, đang thử H21 (FPNet@50 injection, +0.00534 reweighted trên nền H20d).

## 4. Mô hình học máy trong pipeline

- **GLACIER / Pos-GLACIER** (v1 entropy, v2 contrastive, v3-ext; ensemble 0.40/0.30/0.30):
  mô hình phổ dự đoán Positive mode, 10M params, d=384, sim bằng spectral entropy.
  Ensemble đạt MRR standalone 0.5237 trên 256 timsTOF unseen.
- **Neg-GLACIER** (v1..v4 ensemble 0.20/0.25/0.35/0.20): fragmentation GNN 1/2-bond
  subgraph, 497 kênh exact-mass 0.01 Da, chấm bằng spectral_entropy_sim, 4.08M params.
  Nổi bật ở Negative mode nơi GLACIER/ICEBERG thiếu: +0.007 LB thật (H11).
- **ICEBERG (IntenGNN)**: mô hình phổ dự đoán bên cạnh GLACIER, dùng cho fusion
  same-formula isomer.
- **Mol2Spec-DualMode** (51M params): dự đoán phổ fragment/neutral-loss dual heads,
  cả Positive lẫn Negative, dùng cho tail mở rộng PubChem 100M.
- **FIORA**: mô hình phổ có fine-tune frontier (kemaloban 0.554 fine-tune 5-fold
  FIORA-PosNeg + DreaMS-GINE). Chuẩn hoá phổ FIORA là L2, khác train.parquet (max=1).
- **SpecCrossRanker v7**: chấm đồng phân same-formula.
- **FormulaRerankerNet** (2.78M): chốt công thức Class-3, Top-2 83.8% trên 37 case khó.
- **DreaMS**: embedding phổ 1024-d (TorchScript), dùng cho retrieval analog.
- **H20 fine-tune**: GLACIER-ft + ICEBERG-ft head-only InfoNCE same-formula (tau 0.05)
  FP32 5-fold → soup5; H20c/d stacker trên nền 0.531.

## 5. Kiến trúc pha (H13 → H21) — lịch sử giữ nguyên thứ tự

- **H13 v4 (LB 0.516)**: khóa Positive Ranks 1..3 + ensemble Neg-GLACIER 4-model +
  Margin Gate Δs>=0.10 trên Negative rank-1. Mọi pha sau phải giữ zero-regression
  Ranks 1..15 trên nền này.
- **H14/H15 (REJ)**: bug lock — lọc cột không tồn tại trong evidence parquet ⇒
  locked_mids rỗng ⇒ C3 tail bắn mọi query. Bài học: PHẢI assert kích thước lock/gate
  và verify cột evidence parquet trước khi tin gate đã kích hoạt.
- **H17 (0.516)**: ICEGL same-formula fusion FUSE_KEEP1 + AN2 analog rank-2 insert.
  Offline +0.00317 CI>0 — phép đo đầu tiên có CI>0 cho thay đổi không đụng rank 1.
- **H18 crosspol (0.516?)**: Cross-Polarity Consensus Arm A/B trên 139 neg-capable
  mids; Arm B rank-1 swap +0.00473 reweighted CI>0, 3 ca C2 flip đúng.
- **H19 pos-v4 (0.516?)**: Arm B-Pos swap-only, gate FIORA leader + GL đồng thuận,
  14 pos swaps +0.00771. Cell phải SWAP-ONLY cho pos branch (rest-reorder sinh bad
  c1_0179 -0.447).
- **H20 stacker (0.531 nền mới)**: base sanpier 0.531 neural rank-1 swap + GLACIER-ft
  soup5 + ICEBERG-ft soup5 + 5-fold Contrastive FIORA + OOF stacker.
- **H21 (in-flight)**: FPNet@50 candidate injection trên nền H20d; +0.00534 reweighted.

## 6. Kết luận ĐÓNG (không bỏ công sức thêm)

- **Xếp hạng chứ không phải độ phủ là nút thắt Class 1/2**: holdout coverage 100%,
  đáp án không tệ hơn hạng 8; mọi mất điểm là hạng 1.
- **Vặn hằng số vô ích**: LIB_TAU, P_SIM, MetFrag-lam, N_ANALOG đều null trên holdout
  bốn hướng — chúng chỉ xáo phần đuôi danh sách, không chạm hạng 1.
- **Kênh thư viện đáng giá theo độ phủ** (đường cong đơn điệu): 91% → 0, 41% →
  +0.0133, 6% → +0.0414.
- **Generator spectrum→SMILES (seq2seq) ĐÓNG**: encoder collapse là điểm dừng của mọi
  objective tự tham chiếu; oracle fingerprint condition cũng không giúp decoder;
  copy/edit decoder không localise được vị trí sửa. Đừng bỏ GPU thêm vào decoder
  thuần; con đường duy nhất còn lại là retrieval + edit đã đo trần.
- **Edit-selector ĐÓNG**: không feature nào rank được ứng viên edit; spectral scorer
  đảo chiều theo seed; hai lỗi instrument (numba cache path, split ABC-order) từng
  làm đo sai.
- **Fingerprint rerank**: oracle headroom thật (top-1 1/31→4/31) nhưng predictor
  transfer không đạt; chỉ dùng được MassBank domain, không wire vào timsTOF.
- **MARLIN** (0/31 proxy): decoder là blocker, không phải fingerprint head (đã sửa
  lên 0.304 vẫn 0/31). CC BY-NC, không phân phối lại.
- **External library không giải Class 3**: timsTOF là thư viện tổng hợp không public
  overlap (0.3%); COCONUT/PubChem lọc công thức chỉ 2/31.
- **Class 1 veto mảnh**: −0.0023; trần đồng phân chỉ +0.003.
- **Hạng 1 bất khả xâm phạm**: mọi lần "bộ chấm ngoài" áp lên hạng 1 đều âm LB; pha
  H9-H12 tăng điểm chỉ nhờ khóa Positive Ranks 1..3 và chỉ phẫu thuật Negative.

## 7. Ranh giới dữ liệu và luật ngoài

- Train 140k timsTOF + MassBank + Orbitrap; timsTOF là thư viện tổng hợp (0.3%
  public overlap) — không external library nào cấp cấu trúc cho timsTOF.
- Test ẩn KHÔNG có dimer adduct; mọi phép đo nội bộ trộn dimer đo domain test không có.
- NIST + các mô hình dẫn xuất từ NIST bị loại cuộc thi. FIORA host cho phép.
- Đừng train trên class3_proxy / evaluation keys — luôn key-disjoint.

## 8. Kỷ luật đo đạc (từ các lỗi đã trả giá)

- 1 phân tử ≈ 0.008 điểm LB; nhiễu ±0.002 — hiệu nhỏ hơn không phân giải được.
  Mọi thí nghiệm phải đo PAIRED per-molecule (paired delta + bootstrap CI) offline
  trước khi nộp; CI chứa 0 = không nộp riêng.
- Holdout lạc quan 1.63×: dùng SO SÁNH, không đọc mức kỳ vọng.
- Phép thử nộp thiếu lực: tính trần hiệu ứng (n query × max gain) trước khi tiêu lượt.
- Khóa/gate phải assert kích thước; evidence parquet phải verify cột trước khi lọc.
- A suspiciously fast step is a bug: step nhanh gấp 3 → tìm khâu nào ngừng chạy.
- Smoke gate pipeline_sim: submission.csv phải byte-identical trên 12 visible molecules.
- Kết quả một checkpoint luôn đọc theo cặp CE_cond/CE_uncond và shuffle-delta có std
  từ ≥ 8 seeds permutation; 2 điểm không phải là trend.

## 9. Hướng mở còn lại (tính 2026-12-10)

- **FIORA fine-tune frontier**: team kemaloban 0.554 (LB #5) dùng FIORA-PosNeg 5-fold
  + DreaMS-GINE — hướng H20/H21 của ta khớp; theo dõi discussion 764288/762314.
- Deadline disclosure 7/12: các team top phải công bố; kiểm tra compliance taint.
- Vùng adduct no-evidence ([M+NH4]+, [M+Na]+, [M+K]+): FIORA zero-shot gần như chấm
  không; đây là một phần chênh với team 0.55+.
- H21/H22 in-flight: FPNet@50 injection, meta stacker — chấm LB trước khi chốt.
