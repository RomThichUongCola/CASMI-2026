---
title: "Panel tập dượt Enveda phải lọc adduct, nếu không mất đặc trưng khối lượng"
author: Nguyenhuucong
date: 2026-11-15
branch: main
cost: { minutes: 105, tokens: 1399716 }
id: l-527134b2
scope: repo
status: active
src: agent
touches:
  - artifacts/submitted.txt
  - docs/n1c-transductive-network.md
  - kaggle/fork-mathlete-492/kernel-metadata.json
  - kaggle/fork-mathlete-492/notebook.ipynb
  - CLAUDE.md
  - docs/class3-generator-input-pathway.md
  - scripts/eval_c3_sampler_coverage.py
  - scripts/gate_c3_conditioning.py
  - scripts/probe_c3_sampler.py
  - scripts/train_gen_bf16.py
---

Panel tập dượt Enveda-180 phải lọc adduct, nếu không 48% phân tử mất đặc trưng khối lượng.

## Decided
Dựng notebook tập dượt trên panel Enveda-180 không-nằm-trong-train (400 cấu trúc) để sinh bảng đặc trưng ứng viên CÓ NHÃN, phục vụ huấn luyện bộ xếp lại hạng 1. Lọc panel về đúng 7 adduct có trong bảng `_ADD` của pipeline.

## Tried and ruled out
Lọc theo từ vựng adduct của train.parquet (121 giá trị): giữ được 1.674 cấu trúc, nhưng 48% phổ còn lại là `[M-H2O+H]+` — adduct KHÔNG có trong `_ADD`, nên khối lượng trung hoà không tính được và đặc trưng mass prior mất đúng ở những phân tử cần đo nhất. Lọc theo 7 adduct cho 784 cấu trúc, đủ cho panel 400, và mọi phân tử đều có khối lượng.

## Watch out
Adduct của Enveda lệch hẳn cuộc thi: phổ biến nhất là `[M-H2O+H]+` (319 phổ) và `[M-H4O2+H]+` (140), trong khi test dùng `[M+H]+` (56,8%) và `[M-H]-` (20%). Không lọc thì phần lớn phút GPU sinh ra ứng viên không có đặc trưng.

## In the code
`scripts/build_rehearsal_notebook.py` dựng `kaggle/rehearse-e180/`: chèn một ô sau ô cấu hình phiên, ghi `test.parquet` tổng hợp + `sample_submission.csv` + `truth.csv` vào `/kaggle/temp/rehearse_comp`, symlink `train.parquet` của cuộc thi (không chép 3 GB), rồi trỏ `COMP` sang. `TEST_SIGNATURE` khác đi nên `IS_RERUN` tự bật và pipeline chạy đầy đủ.
