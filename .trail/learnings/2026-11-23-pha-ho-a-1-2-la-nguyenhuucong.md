---
title: "Phá hòa 1↔2 là cơ chế Class-2 thuần: FULL không bao giờ bị phá, PART bị phá ở mọi ngưỡng"
author: Nguyenhuucong
date: 2026-11-23
id: l-97de9434
scope: repo
status: active
touches:
  - scripts/tiebreak_table.py
  - scripts/signal_probe.py
  - scripts/sweep_tiebreak.py
---

## Decided
Phân rã đầy đủ trên holdout 400 phân tử (lượt `apexfull-ds-pub-tb`, dữ liệu bền ở
`artifacts/holdout_runs/`), dựng lại bằng `scripts/tiebreak_table.py`:

| | FULL (Class 2) | PART (Class 1) | tổng |
|---|---|---|---|
| hạng 1 đúng trước overlay | 98 | 164 | 262 |
| đáp án ở hạng 2 | 63 | 29 | 92 |
| **sửa được** | **23** | **14** | **37** |
| **phá** | **0** | **4** | **4** |
| MRR | 0,7054 → 0,7567 | 0,9029 → 0,9254 | 0,8042 → 0,8410 |

**Phá hòa là cơ chế Class-2.** Ở MỌI ngưỡng đã quét, FULL phá 0 ca; toàn bộ thiệt hại
nằm ở PART. Nghĩa là nó không phải "cải thiện chung" mà là "cứu Class 2" — khớp với
casmi-forward-model-class2. Kỳ vọng trên LB phải tính theo tỉ lệ Class 2 của tập ẩn.

**55 ca bỏ sót: nút thắt là CHẤT LƯỢNG PHÂN BIỆT, không phải phủ hay đường ống.**
GLACIER chấm 33.124/33.130 ứng viên, phủ 367/400 phân tử, 95 phổ/giây trên T4.
Trong 55 ca bỏ sót: 54 bị chặn vì `d_gl ≤ 0,25` (trung vị −0,063), chỉ 1 bị chặn vì
`d_rrf ≥ 2`. ⇒ muốn tiến thêm phải có **mô hình phân biệt tốt hơn**, không phải thêm compute.

**Tín hiệu ứng viên KHÔNG cứu được ca nào** (`scripts/signal_probe.py`): trong 55 ca
bỏ sót, đáp án có trong danh sách engine-2 chỉ 7 lần, trong PubChem 0 lần. Bốn luật
dựa trên engine-2/PubChem/fz đều cho **+0,0000**. Đây là bằng chứng thêm cho
casmi-ranking-not-coverage và lý do bể ứng viên đã bị bỏ.

**Ngưỡng: G=0 tốt hơn G=0,25** (`scripts/sweep_tiebreak.py`, quét D×G):

| cấu hình | MRR | chênh | 95% CI | sửa | phá |
|---|---|---|---|---|---|
…

## Watch out
~~biến thể mạnh nhất chưa được đẩy lên là **D=2, G=0,0**~~ — **SAI, đã bị
LB bác bỏ ngày 22/10**: trên LB, G=0,5 cho +0,004 còn G=0,25 cho 0,000, tức càng can
thiệp mạnh càng tệ; G=0,0 hầu như chắc chắn có hại. Hướng đúng là **dè hơn nữa** (G=0,75 /
1,0). Xem casmi-tiebreak-lb-results. Phần đo trên holdout phía trên vẫn đúng về **dấu**
và về bản chất Class-2, nhưng **đừng dùng nó để xếp thứ tự các ngưỡng**.

_From Claude Code's memory of this repo, last updated Oct 22._
