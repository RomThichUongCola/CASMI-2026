---
title: "Trên holdout, đáp án có trong danh sách ứng viên ~99%"
author: Nguyenhuucong
date: 2026-11-23
id: l-b8591054
scope: repo
status: active
touches:
  - scripts/sim_rerank.py
  - scripts/audit_slots.py
  - artifacts/holdout_runs/apexfull-ds-pub-tb5/submission.csv
---

## Decided
Đo ngày 21/10/2026 trên output thật của lượt chạy holdout (`/tmp/hop3`), tách theo
FULL (Class 2) và PART (Class 1):

| kênh | FULL | PART |
|---|---|---|
| danh sách ứng viên gốc (`prefusion`, tầng E006) | **199/200 (99,5%)** | **198/200 (99,0%)** |
| engine-2 (bể cấu trúc theo cửa sổ khối lượng) | 0/200 | 137/200 (68,5%) |
| PubChem (106 triệu cấu trúc, `pc_smiles.npy`) | 0/200 | 0/200 |

**Đáp án luôn nằm trong danh sách ứng viên. Toàn bộ phần mất điểm là thứ hạng.**
Khi hạng 1 sai, đáp án ở hạng **2** (trung vị 2,0) và không bao giờ vắng khỏi top 25.
⇒ Trần lý thuyết của rig là 1,0000; hiện tại 0,8095. Việc cần làm là **phá hòa hạng 1
với hạng 2**, không phải mở rộng danh sách.

**Bể ứng viên theo khối lượng không phải nút thắt.** Đo trực tiếp (khối lượng trung
tính trung vị theo đúng `pv.neutral_mass`, cửa sổ ±10 ppm): COCONUT 436.389 cấu trúc
phủ 0/400 đáp án; ChEBI/LMSD 98.433 → 1/400; PubChemLite CC0 385.760 → 1/400;
**PubChem tier-2 7.231.264 → 0/400, thêm 0 phân tử mới**, chỉ làm ứng viên cạnh tranh
tăng từ ~20 lên ~696 mỗi phân tử. Cả bốn bể cộng lại phủ 1/400.

⇒ **Hai bước "thêm bể ứng viên" của public frontier (ChEBI/LMSD 98k, PubChemLite 386k)
rất có thể cũng chỉ là nhiễu** — xem casmi-ladder-steps-are-noise. Đừng đầu tư GPU
vào mở rộng bể.

**Phân biệt hai bể (dễ nhầm):**
- **Bể cấu trúc nền** `casmi26-v2-pool` (710.701 cấu trúc = train + COCONUT/ChEBI) — nguồn
  ứng viên của danh sách gốc. Đây là bể mà casmi-library-channel-coverage nói đến.
…

## Watch out
Mọi cơ chế mới phải nhắm vào **hạng 1**. Đo hiệu bằng
`scripts/sim_rerank.py` (dựng lại tầng trộn cuối offline từ `prefusion` + `eng_lists`
+ `ice_out.json` + `gl_out.json`). Xem casmi-forward-model-class2 và
casmi-glacier-only-within-formula.

**Đã đóng 28/10: không có slot lãng phí.** `scripts/audit_slots.py` đo trên
`artifacts/holdout_runs/apexfull-ds-pub-tb5/submission.csv` (400 phân tử, pipeline đầy
đủ): **25,00 slot / 25,00 khóa InChIKey14 phân biệt** trên mọi phân tử, 0 slot chết, 0
SMILES không đọc được. Pipeline đã khử trùng lặp theo đúng metric (stage "V1.1 metric-safe
…

_From Claude Code's memory of this repo, last updated Oct 29._
