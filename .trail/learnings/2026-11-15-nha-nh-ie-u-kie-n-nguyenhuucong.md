---
title: "Nhánh điều kiện của bộ sinh có thật nhưng vô ích, nên guidance không cứu được"
author: Nguyenhuucong
date: 2026-11-15
branch: main
cost: { minutes: 61, tokens: 373095 }
id: l-33fdcb2a
scope: repo
status: active
src: agent
touches:
  - CLAUDE.md
  - docs/class3-generator-input-pathway.md
  - scripts/probe_c3_cfg.py
  - scripts/train_gen_bf16.py
  - scripts/eval_c3_sampler_coverage.py
  - artifacts/submitted.txt
  - kaggle/rehearse-e180/kernel-metadata.json
  - kaggle/rehearse-e180/notebook.ipynb
  - scripts/build_rehearsal_notebook.py
---

Bỏ điều kiện khi huấn luyện tạo được nhánh vô điều kiện thật, nhưng nhánh đó không bao giờ có ích — nên guidance chỉ khuếch đại hướng sai.

## Decided
Đóng nhánh classifier-free guidance cho bộ sinh Class-3. Không thử thêm hệ số, không train thêm epoch.

## Tried and ruled out
`--condition-dropout 0.15` để mô hình có nhánh vô điều kiện, rồi `logits_u + w*(logits_c - logits_u)` khi giải mã. Cơ chế chạy đúng: gap 0,26-0,33 so với ngưỡng 0,05, và riêng token đỉnh đóng góp 41-50% gap. Nhưng CE vô điều kiện TỐT HƠN CE có điều kiện ở cả bốn phép đo (150k ep1/ep2, 60k ep2/ep4), và CE teacher-forced tăng đơn điệu theo w với cả guidance toàn phần lẫn chỉ-phần-phổ.

## Watch out
Câu "decoder bỏ qua phổ" là SAI. Phổ điều khiển một nửa tín hiệu điều kiện — mô hình nhạy cảm với phổ, chỉ là độ nhạy đó không dự đoán cấu trúc. Đừng thiết kế can thiệp dựa trên tiền đề "thiếu thông tin". Khoảng cách CE không thu hẹp khi tăng dữ liệu (60k vs 150k cùng hình mẫu), nên thiếu dữ liệu cũng không phải lời giải thích.

## In the code
`--condition-dropout` trong `train_gen_bf16.py`, `--cfg-weight` trong `eval_c3_sampler_coverage.py`, `scripts/probe_c3_cfg.py` để đo. Điều kiện tiên quyết để thử lại: `CE_cond < CE_uncond`.
