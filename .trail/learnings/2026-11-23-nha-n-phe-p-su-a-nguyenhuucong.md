---
title: "Nhãn phép-sửa Class 3 dày (16,2% truy vấn), head học được xếp hạng lớp TRONG một parent…"
author: Nguyenhuucong
date: 2026-11-23
id: l-6ff6b02f
scope: repo
status: active
touches:
  - kaggle/c3-runtime-expanded-v1/assets/gallery_adapted.npy
  - docs/c3-edit-labels.md
---

## Decided
Đo ngày 2026-11-16 trên `artifacts/c3_edit_labels/` + `artifacts/c3_edit_dataset/` (0 lượt GPU:
embedding DreaMS của bể đã có sẵn trong `kaggle/c3-runtime-expanded-v1/assets/gallery_adapted.npy`).

**Bước dữ liệu ĐẠT.** Trên 29.372 truy vấn train (đã loại 543 khoá eval), **4.751 = 16,18%** có
đáp án đạt được bằng đúng một phép thay nhóm thế trong từ vựng từ một parent truy hồi thật:
8.573 nhãn, **1.021/1.982 ô lớp có ≥2 mẫu**, 6.932 cặp `(truy vấn, parent)` dương, 95.048 parent.
Trung vị 600 lớp hợp lệ mỗi parent. Khối lượng đáp án khớp `neutral_mass` tuyệt đối (max 0,059
ppm). Instrument kiểm bằng cách phát lại parent đã lưu của seed-0: **190/192 khớp** nhãn với
`target_generated`; 2 ca lệch đều là `method: manual` ngoài không gian lớp.

**Head học được thật, nhưng chỉ trong một parent.** Trộn `log p(lớp) + α·log support` ở α=1,5
nâng MRR@25 từ 0,0451 lên **0,0654** trên 739 cặp held-out (bootstrap theo cụm truy vấn, CI
[+0,0055, +0,0354], P=0,997); top25 17,3% → 27,7%. Đối chứng: hoán vị phổ giữa các cặp làm sụp
còn 0,0295; chỉ phổ 0,0651; chỉ parent 0,0529 ⇒ **phổ mang tín hiệu, parent gần như không**.

**Không chuyển được xuống danh sách ứng viên ⇒ ĐÓNG.** Trên ba split seed-0/1/2 (192 truy vấn
mỗi split), không biến thể nào thắng kênh nhất quán: `center1.5` +0,0095 / −0,0064 / −0,0108;
`chanmodel` (điểm kênh × p^β) +0,0007 / +0,0009 / −0,0055. Đầu `pair` làm cổng chèn cũng bị bác:
…

## Watch out
đừng tích hợp head này. Nếu quay lại, câu hỏi phải là trộn với
`0,4·parent + 0,6·Tanimoto` (không phải với `support`), và phải đăng ký cổng trước: cùng dấu
trên seed 1 và 2, MRR ≥ baseline + 0,02, CI không vắt 0. Ba split 192 truy vấn chỉ phân giải
hiệu ứng ≥ 0,02. Đọc `docs/c3-edit-labels.md`.

Ba bẫy dụng cụ đã tốn thời gian, ghi trong learning trail cùng ngày: cửa sổ khối lượng phải áp
TRƯỚC khi cắt top-k; mỗi lớp phải sinh ứng viên cho MỌI core; và phải bỏ nhóm thế trùng nhóm thế
có sẵn của parent, nếu không chính parent lọt vào danh sách với Tanimoto 1,0. Trên box Vast,
…

_From Claude Code's memory of this repo, last updated Nov 16._
