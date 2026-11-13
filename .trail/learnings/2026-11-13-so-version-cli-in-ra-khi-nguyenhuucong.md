---
title: Số version CLI in ra khi push không phải version để nộp
author: Nguyenhuucong
date: 2026-11-13
branch: main
cost: { minutes: 1, tokens: 1294 }
id: l-008ce445
scope: repo
status: active
src: agent
---

## Decided
Kernel mới tạo thì nộp bằng -v 1, bất kể `kaggle kernels push` in ra "Kernel version N" là bao nhiêu. Áp dụng cho mọi builder đẩy kernel, gần nhất là scripts/build_pool18m_variant.py.

## Tried and ruled out
Push kernel mới từ scripts/build_pool18m_variant.py, CLI in "Kernel version 3/4/5/6". Nộp -v 3 và -v 4 đều trả 400 Bad Request tu api CreateCodeSubmission.
Nộp -v 1 thì nhận. Tải output riêng của version 1 ra kiểm thì đó là một bản CŨ (log "fast commit", không có dòng p18c nào) - tức con số CLI in ra là bộ đếm toàn cục, còn version thật của kernel mới là 1.
Hau qua: mot luot nop (58294737) bi tieu vao mot ban nen khong co channel.

## Watch out
Truoc khi nop, tai output cua dung version dinh nop (`kaggle kernels output <owner>/<slug>/<version>`) va kiem dau hieu cua channel trong log. Tai khong ton luot nop; nop nham thi ton.
Loi 400 Bad Request khong kem chi tiet, nen phai kiem bang cach tai tung version.
