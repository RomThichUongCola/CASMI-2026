---
title: "Bảng công khai đã dịch lên 0,472 bằng một LỚP MỚI: mô hình neural spectrum↔structure tái…"
author: Nguyenhuucong
date: 2026-11-23
id: l-07f3709b
scope: repo
status: active
touches:
  - train/train_spectrum_model.py
  - train/ckpt/sm_enveda_ep8.pt
  - train/neur_quality.py
  - train/eval_ckpt_rrf.py
  - scripts/build_p2s_variant.py
---

## Decided
Ngày 27/10/2026 bảng công khai nhảy từ 0,464 lên **0,472**, và đường đi hoàn toàn khác các
hướng ta đã thử:

- `sanpier` (Roman Rozen) — *From Peaks to Structures*: pipeline công khai 0,465 + **mô hình neural
  spectrum↔structure** (`sanpier/casmi-spectrum-model-v1`) chấm mọi ứng viên cuối, rồi **trộn RRF**
  `1/(3+b_i) + w/(3+n_i)` với `b_i` = hạng nền, `n_i` = hạng neural.
- Quét của họ (mỗi dòng một lượt nộp thật trên tập ẩn): `w_mid` 0,50 → 0,468; **0,75 → 0,472**;
  1,00 → 0,470; offset 3→1 tại 0,50 → 0,466.
- `w_top` (trọng số neural cho **hạng 1**) **chưa ai quét** — đây là ô trống lớn nhất, vì lật hạng 1
  đáng 0,5/phân tử. **ĐÃ TỰ ĐO ngày 27/10 (ref 57697927, 57698147):**
  `w_top=0,5` → **0,448**; `w_top=1,0` → **0,359**; trong khi `w_top=0,25` → **0,472**.
  ⇒ **Mô hình neural KHÔNG được quyết hạng 1** — nó tệ hơn hẳn luật pipeline (một mình nó kéo
  0,472 xuống 0,359). Thiết kế "giữ hạng 1, chỉ sắp lại hạng 2–25" của tác giả là đúng, và đây là
  bằng chứng định lượng, đừng thử lại.
- Trần công khai hiện tại: 0,472. Top LB 0,504.

**Cập nhật 28/10 — ba kết luận dứt điểm, đều là kết quả ÂM:**
1. **Chiều quét `w_mid` đã đóng.** LB: 0,75 → **0,472**; 1,00 (cộng đồng) → 0,470;
   1,50 (ta, ref 57733607) → **0,463**. Đơn điệu giảm. Offline của ta nói ngược (Class 1
   +0,19 MRR, Class 2 +0,06 tại w=1,5) — vì nó chỉ đo xếp hạng **trong một nhóm cùng công
   thức** với đáp án đã có mặt, nên nó mù với việc `w_mid` thật kéo ứng viên **sai công
…

## Watch out
mọi thí nghiệm từ giờ chạy trên nền `kaggle/fork-lb472`. Biến thể chỉ cần đổi
`CUSTOM = dict(w_top=..., w_mid=..., rescue=...)` trong ô cấu hình —
`scripts/build_p2s_variant.py` dựng bản mới theo `W_TOP`/`W_MID`/`RESCUE`/`TAG`.
Xem casmi-enveda-and-gate-lb-null, casmi-class3-is-the-only-lever,
casmi-lb-geometry-and-frontier.

**ĐÃ QUÉT ĐẦY ĐỦ `w_top` — 31/10/2026.** Trên nền 0,477, đo trực tiếp trên LB:

| `w_top` | LB |
|---|---|
| 0,10 | 0,477 |
| 0,25 | 0,477 (nền) |
| 0,50 | 0,448 |
| 1,00 | 0,359 |
…

_From Claude Code's memory of this repo, last updated Oct 28._
