---
title: "Phase H9-H12 tren nen 0.515: khoa 100% Positive Ranks 1..3, chi phau thuat Negative Mode"
author: Nguyenhuucong
date: 2026-12-02
branch: main
cost: { minutes: 238, tokens: 1324598 }
id: l-ead02568
scope: repo
status: active
src: agent
touches:
  - artifacts/h9h10_diagnosis/gemini_prompt.md
  - data/external/MANIFEST.md
  - artifacts/datasets/gnps_novel/gnps_novel_spectra.parquet
---

## Decided
- Trên nền Kaggle LB `0.515` (`nguynhucng/casmi26-parent-spectrum-reranking`, ref `59211735`), **bắt buộc khóa cứng 100% Positive Mode Ranks 1..3** (`not pure_neg`) và **cấm `promo` đẩy outsider lên Rank 1** — chỉ áp dụng phẫu thuật rerank bằng `Neg-GLACIER (0.01 Da)` + `Mol2Spec-v2 (0.05 Da)` trên **pure Negative Mode** (nơi `0.515` hoàn toàn thiếu GLACIER/ICEBERG).
- Dùng **Margin Gate** (từ Tầng 5 Calibration: `Δs < 0.03` Hit@1 chỉ `17.1%`, `Δs ≥ 0.10` Hit@1 đạt `73.3–80.0%`) cho `Phase H13` để chỉ cho phép đảo Rank 1 Negative khi biên độ tự tin cao.
- Xây dựng họ model **Neg-GLACIER** (`src/casmi/neg_glacier.py`): 1/2-bond connected subgraph fragmentation GNN (`497` kênh exact-mass `0.01 Da / 20 ppm`, 0 dependency DGL/ms-pred, chấm bằng `spectral_entropy_sim`) thay thế khoảng trống của GLACIER/ICEBERG trên Negative Mode.
  - `Neg-GLACIER v1` (`d=256, 4+3L, 4.08M`, `399,667` phổ Neg từ `train.parquet`, val_exact_cos `0.75118`): đã upload `nguynhucng/casmi26-neg-glacier-v1-ckpt` (`16 MB`).
  - `Neg-GLACIER v2` (`d=320, 5+4L, 8.00M`, `490,610` phổ Neg = `train.parquet` + 9 thư viện `MSnLib` Zenodo Neg + `MassBankHarmonized` Neg, val_exact_cos `0.74756`): đã upload `nguynhucng/casmi26-neg-glacier-v2-ext-ckpt` (`31 MB`).
  - `Neg-GLACIER v3-Entropy` (`scripts/train_neg_glacier_v3_entropy.py`, `d=384, 4+4L, 10.23M`, `seed=2026`, Direct Differentiable Spectral Entropy JSD + Dual-Power Cosine + Adduct-Balanced `2.2x` cho non-`[M-H]-` + `1.5x` cho `timsTOF`): đang train trên Vast.ai `63457578`.
- Dùng bộ kiểm chứng tổng quát hóa **5 tầng 0% leak** (`scripts/eval_neg_generalization_suite.py`, cache `/workspace/c2c3_dev/neg_gen_bench_cache.pt`: `181` phổ unseen × `12,965` đồng phân thật từ `pool_meta.parquet`, mean `73.8` đồng phân/query; `EXT_ZEROSHOT_GNPS` lọc sạch mọi `InChIKey14` trong `train + MSnLib + MassBank`):
  - `v1` đơn lẻ: `CLEAN_VAL_NEG (timsTOF, n=140)` MRR@25 `0.4752` (H@1 `33.6%`), `EXT_ZEROSHOT_GNPS (n=41)` MRR@25 `0.3164`, `Novel (<0.40)` MRR@25 `0.6699` (H@1 `64.7%`), `[M-H]-` MRR `0.5165`.
  - `v2` đơn lẻ: `CLEAN_VAL_NEG` MRR@25 `0.5061` (H@1 `37.1%`, H@5 `67.1%`), `EXT_ZEROSHOT_GNPS` MRR@25 `0.3221` (H@5 `58.5%`), `[M-H]-` MRR `0.5610`, Margin High `≥0.10` Hit@1 `80.0%`.
  - `ENS(0.45*v1 + 0.55*v2)` vs `v1`: `ALL (n=181)` `ΔMRR@25 = +0.0394` (`95% CI [+0.0094, +0.0686], p = 0.0050`), `timsTOF (n=140)` `ΔMRR@25 = +0.0444` (`95% CI [+0.0157, +0.0764], p = 0.0020`, H@1 `40.0%`).
Chẩn đoán ngày 02/12/2026 (workflow 17 agent + Gemini 4 Neon phản biện) về chuỗi phase H1–H12: mọi phase tăng offline trên Clean 50/25/25 đều rơi LB (H2 +0.0767→0.433, H8 +0.037→0.453, H9 +0.0162→0.508, H10 +0.018→0.505 so nền 0.515). Nguyên nhân xếp hạng: (1) Tier-3 overlay H9/H10/H11 chạy k_pos=0/k_neg=0 — promo chèn head_smis rồi xếp lại cả 25, nên ràng buộc toán học MRR@25 (mất 1 hit hạng-1 = −0.00806) khiến −0.007/−0.010 cần chỉ 1–2 cú đẩy sai; (2) gain C2 của H9 = đúng 8 outsider đã lưu sẵn trong vũ trụ ứng viên (VAL-H2), val C2 chọn 100% in_pc_100m nên không đo được trên test; (3) val lệch miền adduct mạnh (no-[M+H]+ 27.3% vs test 8.5%, all-neg 18.2% vs 6.8%, NH4 19×, instrument gán cứng timsTOF).
- **`Neg-GLACIER v3-Entropy`** (`scripts/train_neg_glacier_v3_entropy.py`, `d=384, 4+4L, 10.23M params`, `490,610` phổ Neg, Direct Differentiable Spectral Entropy JSD `0.45` + Dual-Power Cosine `0.35/0.20` + Adduct-Balanced `2.2x` non-`[M-H]-` + `1.5x` `timsTOF`, `seed=2026`, `val_ent_sim=0.70179`, `val_exact_cos=0.74824`) là **model đơn lẻ mạnh nhất** (upload tại `nguynhucng/casmi26-neg-glacier-v3-entropy-ckpt`).
- **Kết quả Benchmark 5 tầng 0% leak** (`181` phổ unseen × `12,965` đồng phân thật, mean `73.8`/query):
  - **Đơn lẻ `v1`**: `timsTOF (n=140)` MRR@25 `0.4752` (H@1 `33.6%`, H@5 `62.9%`), `[M-H]-` `0.5165`, `[M+FA-H]-` `0.2612`, `EXT_GNPS (n=41)` `0.3164` (H@25 `68.3%`).
  - **Đơn lẻ `v2`**: `timsTOF` MRR@25 `0.5061` (H@1 `37.1%`, H@5 `67.1%`), `[M-H]-` `0.5610`, `[M+FA-H]-` `0.2309`, `EXT_GNPS` `0.3221` (H@25 `73.2%`).
  - **Đơn lẻ `v3-Entropy`**: `timsTOF` MRR@25 **`0.5531`** (**+0.0779 vs `v1`, `p=0.0005`**; **+0.0470 vs `v2`, `p=0.0335`**; **H@1 `42.1%`, H@5 `73.6%`**), `[M-H]-` **`0.5898`** (H@1 `45.3%`), `[M+FA-H]-` **`0.2936`** (H@1 `19.5%`), `EXT_GNPS` H@25 **`80.5%`**.
  - **Ensemble cuối `0.25·v1 + 0.35·v2 + 0.40·v3`**: `timsTOF` MRR `0.5504` (H@1 `42.9%`), `[M-H]-` **`0.5994` (H@1 `47.7%`!)**, `[M+Cl]-` **`0.2024`** (H@1 `10.0%`), **`EXT_GNPS` thắng `v3` đơn lẻ `+0.0417` (`p=0.0255`)**, `Novel (<0.40)` thắng `v3` `+0.0278`, **Margin Calibration `Δs ≥ 0.10` đạt `83.3%` Hit@1 (`n=36`)**!
- Quy tắc epoch cho các lượt train tiếp theo: dùng **`8 epochs`** cho thử nghiệm/ablation và **`10–12 epochs`** cho bản final (vì cả `v2` và `v3` đều đạt ~99.5% đỉnh ở Ep 10–12).
- **`Neg-GLACIER v4-PhysFix-Contrastive`** (`scripts/train_neg_glacier_v4_physfix.py`, `d=320, 4+4L, 7.18M`, `10 epochs ~50m`, `adduct_aware_nl=True`, `0.15·InfoNCE`, `CondDrop=0.25`, `InvSqrtMolFreq`, `dropout=0.18`, `wd=3e-2`, `seed=777`, uploaded `nguynhucng/casmi26-neg-glacier-v4-physfix-ckpt`) bù đắp đúng 4 khuyết điểm của `v1–v3`:
  - **Đơn lẻ `v4` (5 tầng 0% leak)**: `EXT_ZEROSHOT_GNPS` **`0.3302` (H@1 `22.0%`, cao nhất mọi model đơn)**, `Orbitrap` **`0.2561` (+0.0618 vs `v3`, H@1 tăng gấp đôi `6.9% → 13.8%`)**, `Novel Scaffolds < 0.40` **`0.6359` (+0.0734 vs `v3`, H@1 `58.8%`)**, `timsTOF Hit@25` **`90.7%` (cao nhất)**, Margin `High ≥ 0.10` **`82.9%` Hit@1**.
- **Ensemble 4 model cuối (`0.20·v1 + 0.25·v2 + 0.35·v3 + 0.20·v4`)** thắng **mọi model đơn (kể cả `v3` mạnh nhất) trên tất cả 5 tầng đồng thời**:
  - `ALL (n=181)`: **`+0.0195` vs `v3`** (`W/T/L = 42/109/30`, **`+0.0794` vs `v1`**).
  - `CLEAN_VAL_NEG (timsTOF, n=140)`: **`MRR@25 = 0.5660`** (`+0.0129` vs `v3`, **`+0.0908` vs `v1`**, `W/T/L = 30/90/20`).
  - `EXT_ZEROSHOT_GNPS (n=41)`: **`+0.0420` vs `v3`** (`MRR@25 = 0.3569`).
  - `Novel Scaffolds (<0.40, n=17)`: **`+0.0613` vs `v3` (`p = 0.0470`, có ý nghĩa thống kê!)**.
  - `[M-H]- (n=128)`: **`MRR@25 = 0.6078` | `H@1 = 48.4%`**; `[M+FA-H]-`: **`0.2957`**.
- **`CopyEdit-v2`** (`scripts/train_c3_copyedit_v2.py`, `14.68M` params, `8 epochs ~37m`, Pointer-Generator `[V_vocab | L_parent]` + Top-64 MS2 peaks + Exact `ΔMass` & `M_target`, train trên `202,054` cặp analog thật `Tanimoto 0.45–0.95`, 0% leak) là **neural Class 3 generator đầu tiên phá vỡ mốc `0/31`** trên `c3_pure_denovo_not_in_pc`:
  - `Ep 8/8`: `val_CE = 0.2314`, **`Gate_Parent = +0.8346 nats`** (gấp 4.2× ngưỡng `+0.20`), `Gate_Spec = +0.0084`, **`valid SMILES = 89.6%`**, **`mass_ok (±0.03 Da) = 5.2%`**, **`C3_Missed_Rec = 3/37`** ngay ở mức lấy mẫu nhỏ `32/analog × 3 analogs`!
  - Checkpoint lưu trên Vast.ai `63457578`: `/workspace/c2c3_dev/ckpts/c3_copyedit_v2/copyedit_v2_best.pt`.
Ngày 02/12/2026 đã tải/phân tích/xoá 3 nguồn theo yêu cầu "hữu ích thì giữ, không thì xoá". Kết quả đo (overlap theo inchikey14 với train 275.810 key + artifacts/external_training_exclude_keys.parquet):
- GNPS library (985.492 phổ CSV 1,1GB): 67.175 key, 96% trùng train; NOVEL = 2.642 key / 21.540 phổ (18.297 POS + 3.243 NEG, gồm 5.652 phổ [M+Na]+ novel). Đã tách novel ra artifacts/datasets/gnps_novel/gnps_novel_spectra.parquet (976KB) rồi xoá CSV gốc + 665MB parts MGF dở dang.
- MassSpecGym (231.104 phổ TSV 262MB, tải từ HuggingFace): 28.929 key, 99,2% trùng train, chỉ 231 key novel. Đã xoá.
- NPLIB1 (10.709 phổ pkl 112MB, md5 2b1d3c6f... xác thực trước khi xoá): 8.553 key, chỉ 39 key novel. NIST-quarantine (832 spectrum ID trùng GNPS-NIST14-MATCHES) vẫn đứng. Đã xoá.
Ngày 02/12/2026 đã xác định cách đọc tiến độ nghiên cứu do phiên Antigravity (Gemini CLI "Giải Pháp Leo Top Prize", workspace CASMI-2026) ghi lại, phục vụ vai trò orchestrator giữa các coding agent:
- Lệnh người dùng gõ trong phiên Antigravity nằm ở `~/.gemini/antigravity-cli/history.jsonl` — mỗi dòng JSON có timestamp, workspace, conversationId, display; đây là nguồn đọc được NGAY và đủ để dựng timeline chỉ đạo.
- Hội thoại đầy đủ nằm ở `~/.gemini/antigravity-cli/conversations/<conv-id>.db` (SQLite, bảng `steps`, `step_payload` là protobuf nhị phân KHÔNG nén zlib/gzip/lzma — chỉ trích được bằng grep ASCII/UTF-8 regex, không decode trọn được).
- Title/preview/status phiên nằm ở `~/.gemini/antigravity-cli/conversation_summaries.db` (bảng conversation_summaries, có cột workspace_uris để lọc theo repo, status CASCADE_RUN_STATUS_RUNNING/IDLE).
- Kernel Antigravity build nằm thẳng trong kaggle/ của repo (ví dụ kaggle/phase-h13-0515-poslk3-negglacier4ens/) — đọc notebook + kernel-metadata.json là đủ biết thiết kế.
- Antigravity được người dùng chỉ đạo ghi phase vào bộ nhớ chung .trail/learnings/ để phiên khác nối tiếp được.
- **`Phase H12` (`59248356`, `scripts/phase_h12_overlay.py`) đạt LB `0.506`** (so với `H11 = 0.512` ở `alpha_neg = 0.30` và gốc `0.515`): nguyên nhân duy nhất là tăng `alpha_neg` gấp 5× lên `1.50`, làm `1.50 * z_score` xóa sạch `sub_inv_rk` (`1.0`) và đảo nhầm Rank 1 Negative của `0.515` ở các ca biên độ thấp (`Δs < 0.03`, Hit@1 thực chỉ `17%`).
- **`Phase H13` v3 (`scripts/phase_h13_overlay.py`, `scripts/build_phase_h13_notebook.py`)**:
  - Giữ **khóa 100% Positive Mode Ranks 1..3** (`pos_lock_k = 3`, `alpha_pos = 0.10`).
  - Hạ **`alpha_neg = 0.35`** (đúng ngưỡng `0.30` đã thắng `+0.007` ở `H11`).
  - Dùng **4-Model `Neg-GLACIER v1+v2+v3+v4` Ensemble** + **Margin Gate `neg_rk1_margin = 0.10`** trên Rank 1 Negative (chỉ cho phép đảo Rank 1 Negative khi `Δs ≥ 0.10`, nơi Tầng 5 Calibration đạt `81.8%` Hit@1!).
- **`CopyEdit-v3-DeltaFormula`** (`scripts/train_c3_copyedit_v3_deltaformula.py`, `14.89M` params, `521,894` cặp analog thật từ `198,431` phân tử, Exact Atom-Count Delta `[ΔC, ΔH, ΔN, ΔO, ΔF, ΔCl, ΔBr, ΔS, ΔP]` với `15%` dropout, `clamp(min=1e-5)` + `clip_grad_norm=0.5` + `lr=3.0e-4` chống spike, `Best val_CE = 0.1373`, upload tại `nguynhucng/casmi26-c3-copyedit-v3-deltaformula-ckpt`) tạo đột phá lớn cho **Class 3**:
- **Benchmark đơn lẻ 0% leak (`scripts/eval_c3_copyedit_gen_suite.py`, `N=128×5` trên 37 ca `c3_pure_denovo_not_in_pc` bị hụt)**:
  - `CopyEdit-v2` đơn lẻ (`ΔMass-only`): `valid 87.4%`, `exact_mass_ok 4.95%`, `novel 96.8%`, **Recall = `11/37 (29.7%)`** (Easy `4/5 80%`, Medium `7/18 38.9%`, Hard `0/14 0%`).
  - `CopyEdit-v3` đơn lẻ (`ΔMass-only`, `df=False`): `valid 90.2%`, `exact_mass_ok 6.17%`, **Recall = `11/37 (29.7%)`** (Medium `8/18 44.4%`).
  - **`CopyEdit-v3` đơn lẻ (`with ΔFormula`, `df=True`)**: `valid 83.9%`, **`exact_mass_ok = 35.89%` (gấp 7.25× `v2`!)**, **`novel = 98.2%`**, **`Recall = 21/37 (56.8%!)`** (Easy **`4/5 80.0%`**, Medium **`15/18 83.3%`**, Hard **`2/14 14.3%`**) — nâng trần `pure de-novo C3` từ `40.3% → 74.2%`!
  - **Paired Bootstrap `v3` vs `v2`**: **`ΔRecall = +27.0%`, `95% CI = [+10.8%, +43.2%]`, `p = 0.0000`, `W/T/L = 11/25/1`**!
Ngày 02/12/2026, khi phân tích điểm yếu CopyEdit-v3: phân tích đầu tiên (của tôi) dựa trên benchmark oracle tier (Hard 2/14, mass_ok 35.9%) và đề xuất #1 là "mở rộng parent gallery bằng thư viện cấu trúc công khai (COCONUT/PubChemLite/LOTUS/ChEBI)". Đề xuất đó là NGÕ CỤT, đúng như người dùng đoán: repo đã đo sẵn timsTOF chỉ trùng 0.3% PubChemLite, edit-channel candidates 0.01% PubChemLite, 0% COCONUT — gallery mở rộng thêm cấu trúc mà gần như không phân tử nào gần về cấu trúc với truy vấn timsTOF, nên ceiling không nhích. Nguyên nhân sai phương pháp: đo trên tier đã được cấp parent tốt (oracle) nên thấy "generator là nút thắt", trong khi chuỗi thật (non-oracle: formula → parent retrieval → generation) có nút thắt ở khâu truy hồi parent (mean max_Tan=0.244, chỉ 2/37 đạt ≥0.55 — đo bởi eval_c3_copyedit_nonoracle.py của phiên Antigravity). Bài học: luôn tách chuỗi end-to-end thật thành từng khâu và đo từng khâu TRƯỚC khi chọn đòn bẩy; benchmark có điều kiện oracle chỉ chẩn đoán được khâu cuối.
- Kiểm chứng **100% Non-Oracle** trên 37 ca `c3_pure_denovo_not_in_pc` bị hụt (`scripts/eval_c3_copyedit_nonoracle.py`, `scripts/bench_c3_ms2_analog_retriever.py`) khoanh vùng chính xác **100% nút thắt nằm ở khâu Truy hồi Cross-Mass Analog**, KHÔNG phải ở `CopyEdit-v3` hay Formula:
  - **Formula Non-Oracle (từ base Top-5)**: Top-1 `24/37 (64.9%)`, Top-2 **`27/37 (73.0%)`**.
  - **Sức mạnh sinh `CopyEdit-v3` khi có analog `Tan ≥ 0.55`**: **`19/23 (82.6%)`** (Oracle) và **`2/2 (100%)`** (Non-Oracle).
  - **Chất lượng Cross-Mass Analog Non-Oracle hiện tại (`≥ 0.55` trên 275k `train_structs`)**:
    - Base Top-3 same-mass FP: `2/37` (`mean max_Tan = 0.244`) -> End-to-End Recall `2/37` (`0302`, `0308`).
    - `SCR-v7 z_spec @ z_mol` Top-5/10/20: `0/37`, `1/37`, `2/37` (vì `SCR-v7` train InfoNCE cùng khối lượng -> đẩy analog khác khối lượng ra xa!).
    - `MS2 Frag+NL Cosine (0.5 Da)` Top-5/10/20: `2/37`, `2/37`, `4/37` (`mean = 0.277`).
    - Union (5 SCR-v7 + 5 MS2-NL): `2/37` -> End-to-End Recall `1/37` (`0313`).
- **Đòn bẩy lớn nhất để mở khóa `+10..15/37` Class 3 Non-Oracle**: thay bộ truy hồi analog bằng (1) **`10,226-bit` Predicted-FP** của `0.515` (`casmi26-scorer-v2-model` + `casmi-scorer-x1full` × `pool_fp.npy` 710k chất) và/hoặc (2) train **`Spec2TanimotoNet`** (học trực tiếp `cos(z_spec, z_mol) ≈ Tanimoto(GT, cand)` trên cả cross-mass analogs, không đẩy analog `Tan=0.80` ra xa như InfoNCE!).
- Hiện tại **`MS2 Frag+NL Cosine` (`0.5 Da`, `4/37 >= 0.55`, `mean = 0.277`)** là bộ truy hồi cross-mass vật lý mạnh nhất trên 37 ca khó. Nếu tiếp tục nhánh Class 3 sau khi có điểm `Phase H13 v4` (`59264101`), ưu tiên nâng **`MS2 Frag+NL Cosine` lên độ phân giải `0.02 Da` (Modified Cosine chuẩn GNPS)** kết hợp **`DreaMS` embedding** đã có sẵn trong `0.515`, thay vì train thêm dual-encoder FP.
- Đã submit **`Phase H13` v4 (`59264101`)** (`PosLk3`, `alpha_neg=0.35`, `neg_rk1_margin=0.10`, 4-Model `Neg-GLACIER v1+v2+v3+v4`) — toàn bộ 5 checkpoint (`neg_glacier_v1..v4` + `copyedit_v3_deltaformula`) đã upload an toàn lên Kaggle.
- **Enveda180_DreaMS (same `ionization_mode` + `|ΔMass| <= 120 Da`)** is the best 100% Non-Oracle cross-mass analog retriever tested on the 37 missed pure de-novo Class 3 molecules (0% leak, excl all 400 clean-val `ik14`s), requiring **0 training** and **0 extra Kaggle dataset uploads** (already mounted at `/kaggle/input/casmi26-attributed-v4g-reproduction-assets/hengck23-dreams-enveda-casmi26/`):
  - `Top-5`: `5/37 >= 0.55 (13.5%)`, `mean_max_Tan = 0.229`
  - `Top-20`: `6/37 >= 0.55 (16.2%)`, `8/37 >= 0.50 (21.6%)`, `9/37 >= 0.45 (24.3%)`, `mean_max_Tan = 0.284`
  - `Top-50`: `6/37 >= 0.55`, `8/37 >= 0.50`, `10/37 >= 0.45`, `mean_max_Tan = 0.301`
  - Speed: `10.5s` total on RTX 3060 GPU for all 96 spectra against 1,153,785 pre-embedded `Enveda180` spectra.
- **100% Non-Oracle End-to-End `DreaMS + CopyEdit-v3-DeltaFormula`** (`nguynhucng/casmi26-c3-copyedit-v3-deltaformula-ckpt`, `57 MB`) recovered **`2/37 (5.4%)`** missed pure de-novo Class 3 molecules (`valclean_c3_0302` via `F1+DreaMS_r1 tan=0.62`, `valclean_c3_0313` via `F2+DreaMS_r5 tan=0.59`), both from **DreaMS Top-5** (`mean_cands = 150.9/mol`). Combined with `Base Top-3 FP` (`2/37`), non-oracle Class 3 pure de-novo recovery is **2–4/37** (+3.2% to +6.5% pure de-novo Recall, ~`+0.002 to +0.005` expected LB when triggered on low-confidence queries).

## Tried and ruled out
- `Phase H5 (0.454)`, `H6 (0.451)`, `H8 (0.453)`: mở khóa `mol_lib_max < 0.85` và thay Rank 1..3 bằng ML meta-ranker -> mất nặng `library_max` `[0.45, 0.85)` và `aprior` + Parent Spectrum Reranking.
- `Phase H9` (`59231566`, LB `0.508`) và `Phase H10` (`59234425`, LB `0.505`): dù tăng mạnh trên offline Clean 50/25/25 (`+0.0162` và `+0.0180`), lên LB lại tụt `-0.007` đến `-0.010` so với `0.515` vì vẫn đụng Positive Mode Ranks 1..3 bằng `Mol2Spec` và cho `promo` nhảy lên Rank 1.
- Không bao giờ dùng `casmi26-extlib-gnps-full` để train `Neg-GLACIER` nhằm giữ `EXT_ZEROSHOT_GNPS` sạch 100% làm tập Tầng 4 External Zero-Shot Holdout.
- Quy trình benchmark bắt buộc: luôn đánh giá độc lập từng model đơn lẻ (`v1`, `v2`, `v3`) trước, chỉ bước cuối cùng mới chạy ensemble và so Paired Bootstrap với model đơn mạnh nhất.
- Giả thuyết "−0.007/−0.010 là nhiễu lượng tử LB": bác — vượt ngưỡng bước thật 0.004–0.005 và gấp 3.5–5× nhiễu ±0.002.
- Giả thuyết "mức rơi tỷ lệ với offline gain": bác — H3 (gain lớn nhất +0.0888) rơi nhẹ hơn H5/H6/H8.
- Giả thuyết "NEG bucket 25% độc lập": bác — NEG(36) là tập con của C2+C3, đóng góp ≈0.0014.
- Header "+0.03708 của H10": nhầm — đó là con số OOF của H8; H10 thật +0.01795.
- **Hướng A1 (`scripts/bench_c3_analog_edit_gen.py`)**: Same-mass isomer edits từ Top-20 base candidates chỉ cứu `+2/37` vì Top-20 cùng khối lượng có `median Tanimoto = 0.278` (`0/37 ≥ 0.70`).
- **Hướng A2 (`scripts/bench_c3_crossmass_edit_gen.py`)**: Cross-mass 1-step SMARTS edits chỉ cứu `+2/37` dù `25/37` (`68%`) ca bị hụt có analog khác khối lượng `Tanimoto ≥ 0.50` (`median = 0.586`) — vì phần lớn ca Class 3 là đổi nguyên cụm R-group / nhiều bước.
- "Mở rộng gallery parent bằng thư viện cấu trúc công khai" — bác bằng số đo sẵn có (timsTOF ∩ PubChemLite 0.3%; COCONUT 0%). Gallery không cứu được query anchor kém.
- "Train parent khó hơn vì train quá dễ" — bác bằng đo phân bố Tanimoto của NN trong train: NN1 median 0.557 (47% Hard), NN3 median 0.472 (80% Hard). Train đã khó sẵn.
- **Hướng 1 (`scripts/bench_c3_fpnet_crossmass_retriever.py`) — 5-fold `FPNet` (`10,226-bit`) Soft-Tanimoto quét toàn bộ 710k `pool_fp.npy` không khóa khối lượng**: `Top-5/10/20` chỉ đạt `mean max_Tan = 0.091/0.095/0.104`, **`0/37 >= 0.55`**, End-to-End `CopyEdit-v3` = **`0/37`** (vì `FPNet` chỉ hiệu chuẩn trong cửa sổ `±10 ppm`, mở tự do bị lệch sang các phân tử khổng lồ nhiều bit trùng nền).
- **Hướng 2 (`scripts/train_c3_spec2tanimoto.py`, 8 epochs, `11.24M` params, `199k` mols)**: `Top-5/10/20` chỉ đạt `0.135/0.148/0.189`, **`1/37 >= 0.55`** — nguyên nhân: (1) 37 ca bị hụt là 37 ca khó nhất sau khi `0.512` (`vt_runner` + 3 neural FP + DreaMS) đã nhặt hết `25/62` ca dễ hơn, và (2) loss ListNet vẫn có đường chéo `i == j` (`T = 1.0`, chiếm `99.9%` softmax) + `mass` trong `mol_enc` nên vẫn ưu tiên khớp đúng khối lượng hơn là cấu trúc con.
- **`Spec2TanimotoNet v1` & `v2`** (`scripts/train_c3_spec2tanimoto.py`, 11.23M bi-encoder trained from scratch on 199k spectra): v1 got `1/37 >= 0.55` (mass/self-match shortcut); v2 (removed `mass`/`prec_mz` + masked `t_gt >= 0.98`) got **`0/37 >= 0.55`** (`Top-20 mean_max_Tan = 0.161`) across 5 epochs — training a small `MS2 -> FP` bi-encoder from scratch cannot beat pre-trained spectrum-to-spectrum foundation models (`DreaMS`) over 275k molecules without a mass filter.
- **`FPNet 10,226-bit` without mass window** (`scripts/bench_c3_fpnet_crossmass_retriever.py`): `0/37 >= 0.55`.
- **`MassSpecGym_DreaMS` alone** (`231,104` spectra): `0/37 >= 0.55` (`Top-50 mean_max_Tan = 0.206`) — too small/domain-mismatched compared to `Enveda180_DreaMS` (`1.15M` spectra).
- **`SCR-v7` same-mass InfoNCE**: `2/37 >= 0.55`; `MS2 Frag+NL Cosine (0.5 Da)`: `4/37 >= 0.55` (`mean = 0.277`).

## Watch out
- Cache offline Clean 50/25/25 chạy trên nền `0.512` (chưa có Parent Spectrum Reranking của `0.515`), nên không được tin điểm tổng offline nếu điểm tăng đến từ việc đảo Rank 1 Positive Mode.
- Đang chờ điểm LB cho `Phase H11` (`59240149`, chưa khóa Pos) và `Phase H12` (`59248356`, **đã khóa 100% Pos Ranks 1..3** + `Neg-GLACIER v1` trên Neg). Còn 1 lượt submit cuối hôm nay dành cho `Phase H13` — không nộp vội trước khi có điểm `H12` và benchmark xong `Neg-GLACIER v3`.
- Datasets & scripts: `scripts/phase_h12_overlay.py`, `scripts/build_phase_h12_notebook.py`, runtime `nguynhucng/casmi26-h2-posiso-runtime` (v12), kernel `nguynhucng/casmi26-h12-0515-poslk3-negglacier` (v1).
- Vast.ai instance `63457578` (`RTX 3060 12GB, 14 vCPU, 225.5 GB RAM, $0.0684/hr`, SSH `ssh -p 23716 root@ssh2.vast.ai`) đang giữ dữ liệu `MSnLib` (`/workspace/ext_neg_data/msnlib/`) và cache benchmark (`/workspace/c2c3_dev/neg_gen_bench_cache.pt`).
1. **Luật 2 cổng trước khi nộp** (Neon): Cổng 1 = D_{1..3} (tỉ lệ hạng 1..3 baseline bị đẩy xuống) = 0% trên mọi tier/mode, hoặc win:loss đảo hạng-1 ≥ 4:1 (val đã trừ 8 outsider C2) + Δ C1/[M+H]+ ≥ +0.003; Cổng 2 = gain đã reweight adduct-test và chiết khấu 0.25× phần gain từ lôi ứng viên đã lưu ≥ +0.006. Trượt 1 cổng = cấm nộp.
2. Dự đoán Neon: H11 (không khóa) ~0.502–0.506; H12 (pos_lock_k=3) ~0.512–0.517. Nếu H12 ≈0.515 và H11 ≈0.504 thì cơ chế k_pos=0 được xác nhận bằng A/B LB thật; nếu H12 ≤0.508 thì diff submission.csv với baseline tìm bug.
3. Val v2 cần: reweight theo phân bố adduct test, tách C2_outsider_8/C2_core, tách 24 enveda-C3 chết khỏi C3, thay instrument cứng timsTOF, in 4 số thay 1 số tổng; nghiệm thu = Val v2 phải xếp đúng thứ tự LB lịch sử H1–H10.
4. Bộ val "clean" thật nằm ở artifacts/offline_pipeline_val_50_25_25_clean/ (stage_cache_502525_clean.tar.gz), KHÔNG phải artifacts/offline_pipeline_val_50_25_25/.
5. Hạn mức nộp 2026-12-02 đã dùng 5/5 trước 10:00 UTC; reset 17:00 UTC.

In the code: phán quyết đầy đủ ở artifacts/h9h10_diagnosis/gemini_verdict.md; prompt gửi Neon ở artifacts/h9h10_diagnosis/gemini_prompt.md; raw journal các agent ở d22aabc1.../workflows/wf_38755961-c81/journal.jsonl.
- Giữ nguyên 1 lượt submit cuối hôm nay cho **`Phase H13`** (`PosLk3 + Neg-GLACIER v1+v2+v3 Ensemble + Margin Gate`) — chờ có điểm LB của **`Phase H12` (`59248356`)** rồi mới quyết định nộp.
- Khi load `v4` trong `Phase H13` inference, bắt buộc đọc cờ `adduct_aware_nl = bool(ck.get("adduct_aware_nl", False))` và truyền vào `channel_mzs_from_frag_mass(..., adduct_aware_nl=adduct_aware_nl)` (đã cập nhật sẵn trong `src/casmi/neg_glacier.py`).
- Vẫn đang chờ điểm LB `Phase H12` (`59248356`) trước khi nộp lượt cuối `Phase H13`.
- Bước kiểm chứng kế tiếp cho `CopyEdit-v2`: (1) tăng budget lấy mẫu (`N = 128–256`) + chấm lại các phân tử khớp khối lượng bằng **Forward-MS2 (`Neg-GLACIER v1–v4` / `Mol2Spec-v2`)**, và (2) đánh giá bằng **predicted-FP analogs (100% class-blind)** thay vì oracle FP.
1. scripts/build_fraghub_v3_clean_supplement.py đọc data/external/gnps/ALL_GNPS_cleaned_2026-07-17.csv làm NIST blacklist — file đã xoá, script đó nếu chạy lại phải tái tải CSV (SHA-256 còn ghi trong data/external/MANIFEST.md, đã cập nhật 3 dòng Source decisions và bảng paired spectra ngày 02/12).
2. scripts/extract_nplib1_metadata.py cũng tham chiếu file pkl đã xoá.
3. Quy luật khẳng định lại: mọi public library đều 96-99% trùng competition train; 2.642 key novel GNPS là trần của nguồn đó — đừng chờ thêm lớp phủ từ thư viện công khai cho Class 3.
4. Công cụ: regex r'InChI=1S/(.{14})' BẮT SAI — InChI bắt đầu bằng formula, key nằm sau đoạn chem. Dùng cột InChIKey_smiles của GNPS CSV, không parse từ INCHI.

In the code: gnps_novel parquet ở artifacts/datasets/gnps_novel/; MANIFEST.md đã ghi đủ md5/sha để tái tải khi cần.
1. step_payload là protobuf: dùng grep -aoE '[ -~]{30,}' hoặc regex UTF-8 có dấu tiếng Việt để trích, đừng mất thời gian giải nén.
2. Check API Kaggle trước khi tin "có điểm X": phiên Antigravity 02/12 nhận lệnh "có điểm H12 rồi submit H13" nhưng API vẫn trả H12 pending — xác nhận điểm bằng API, không tin lời nói trong phiên.
3. sqlite3 có sẵn trên máy; python hệ thống bị cấm — dùng .venv/bin/python khi cần xử lý SQLite phức tạp.

In the code: conversation id phiên đang chạy là e3b9d6e8-17d1-4312-9c48-f36f74845d27 (title "Giải Pháp Leo Top Prize", repo github.com/romkhonglun/CASMI-2026).
- Trong `CopyEditV3.decode_step`, BẮT BUỘC dùng `.clamp(min=1e-5)` (không dùng `1e-7`) + `clip_grad_norm_(0.5)` + `lr <= 3.5e-4` để tránh gradient spike ở Pointer-Generator.
- Bước tiếp theo để đưa `CopyEdit-v3` vào submission ngày mai (`Phase H14`): chạy kiểm chứng **Non-Oracle (Predicted-FP analogs + Predicted-Formula / Top-3 ΔFormula khớp ΔMass ± 15 ppm) + Forward-MS2 Rerank (`Neg-GLACIER v1–v4` / `Mol2Spec-v2`)** ở Ranks 4..25 trên đủ 400 phân tử Clean 50/25/25 (Tầng 3 & Tầng 5).
1. Khi hai phân tích mâu thuẫn về đòn bẩy, bên nào có phép đo non-oracle thắng bên chỉ có oracle-tier.
2. Dự đoán "2/37 → 12-18/37" của Neon cần cổng: trần oracle chỉ có 23/37 đạt Tan≥0.55 (mean max 0.538), và truy hồi phổ đã đo trước đây (DreaMS/adapter) chỉ ~0.185-0.29 — phải đo mean max_Tan của phương án truy hồi mới trước khi tin.
3. Gate_Spec thật sự được implement ở train_c3_copyedit_v2.py:680 (Ep1 +0.0965 → Ep3 +0.0061); v3 train loop đánh rơi instrument này — đừng nói "gate chỉ là docstring".

In the code: eval_c3_copyedit_nonoracle.py (mới, untracked) chứa phép tách chuỗi; kết quả: formula top-1 24/37 (64.9%), non-oracle analogs mean max_Tan 0.244, non-oracle end-to-end 2/37 vs oracle 21/37.
- **`CopyEdit-v3` inference input scaling**: `CopyEditV3` (`scripts/train_c3_copyedit_v3_deltaformula.py`) expects **RAW** `m_target` (exact mass in Da, NOT `/500`), **RAW** `delta_mass` (in Da, NOT `/100`), **RAW** `collision_energy_ev` (NOT `/100`), and `parent_ids` encoded with `vocab.encode(smi, max_len=MAX_LEN, add_bos_eos=True)` padded to `MAX_LEN` with `PAD_ID`. Scaling them by `/500` or `/100` silently drops Recall to `0/37`!
- **`CopyEdit-v3` checkpoint keys**: `/workspace/c2c3_dev/ckpts/c3_copyedit_v3/copyedit_v3_deltaformula_best.pt` stores weights under `model_state_dict` and vocab under `vocab` / `vocab_itos` (43 tokens).
