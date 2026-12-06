---
title: "Mô hình sinh phổ→SMILES (transformer 8M, 165.851 phổ timsTOF thật, 12 epoch): recall@25…"
author: Nguyenhuucong
date: 2026-11-23
id: l-456ee3de
scope: repo
status: active
touches:
  - scripts/build_gen_model_notebook.py
---

## Decided
Kernel `kaggle/gen-model` (`scripts/build_gen_model_notebook.py`), 0 lượt nộp.

**Nguyên liệu tốt:** `train.parquet` của cuộc thi có `normalized_smiles` + **2,54 triệu phổ
timsTOF** — đúng miền thiết bị, hoàn toàn được phép dùng. Đã dựng 165.851 cấu trúc khác nhau
(khử trùng theo `inchikey14`).

**Mô hình:** transformer encoder-decoder 4+4 lớp, d=256, 8,0M tham số; đầu vào = phổ đã chia
2.000 bin 0,5 Da + precursor; đầu ra = SMILES theo ký tự. Tăng cường bỏ đỉnh ngẫu nhiên
(giữ 25–100%) để quen phổ thưa Q-TOF. Beam 25.

**Kết quả:** 12 epoch, loss 1,083 → **0,535** (học được), rồi
**recall@25 = 0,000** — 0/30 phân tử có cấu trúc đúng trong 25 nhánh, cả nhóm SMILES ngắn
lẫn dài. Cổng đăng ký trước là 0,35; pipeline hiện tại 0,161.

**Why:** đây là đường duy nhất còn lại cho Class 3 (xem casmi-class3-real-ceiling: 84%
phân tử không có đáp án trong danh sách 25). Nhưng sinh *đúng* cấu trúc từ MS2 thưa là bài
toán khó nhất của lĩnh vực: tài liệu (MSNovelist và tương tự) đạt top-1 10–20% **trên phân
tử đã biết với phổ dày**, còn tập eval ở đây là sản phẩm tự nhiên thật, phổ Q-TOF 5–22 đỉnh,
SMILES trung vị **68 ký tự** (13/31 dài hơn 78, tối đa 287).

## Watch out
đừng thử lại "transformer nhỏ + vài chục epoch" — nó đã đo được là 0,000,
không phải gần đúng. Muốn theo hướng này phải: (a) mô hình lớn hơn nhiều và huấn luyện
nhiều ngày, (b) dự đoán **công thức + khung liên kết** trước rồi mới sinh, (c) chấp nhận
rằng mục tiêu là đưa vào top-25 chứ không phải top-1. Trước khi đầu tư, nhớ trần: bộ chấm
hoàn hảo chỉ đáng +0,05 LB.

**Bẫy môi trường đã mắc (đừng lặp):** image `9a6bcf…` là py3.13 không rdkit; `37c64f7d…` là
py3.12 có torch 2.10 nhưng **không kèm rdkit** — phải `pip install` wheel cp312 từ
`metric/rdkit-2026-3-3-wheel` trong cell SETUP.

_From Claude Code's memory of this repo, last updated Oct 31._
