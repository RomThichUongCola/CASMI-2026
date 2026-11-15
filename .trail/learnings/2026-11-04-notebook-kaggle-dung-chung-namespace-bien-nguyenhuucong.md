---
title: "Notebook Kaggle dung chung namespace: bien vong lap de len module alias (glob as _g)"
author: Nguyenhuucong
date: 2026-11-04
branch: main
cost: { minutes: 15, tokens: 60106 }
id: l-bb11efa0
scope: repo
status: active
src: agent
---

## Decided
Trong `scripts/build_pool18m_variant.py` (overlay `# [p18c]`), đổi tên mọi biến vòng lặp để
không bao giờ trùng alias module. Bug gặp thật: `import glob as _g` rồi
`for _mid, _g in _te.groupby(...)` — biến vòng lặp đè module, nổ `AttributeError: 'DataFrame'
object has no attribute 'glob'` ngay sau dòng đầu tiên chạy được.

## Tried and ruled out
Không chạy lại kernel: offline đã đo trần của hướng này là +0,0007 MRR (chèn 5 ứng viên bể 18M
vào đuôi; 10 chỗ → null; 15 chỗ → −0,0025), dưới ngưỡng LB 0,008/phân tử. Sửa bug để đuổi theo
+0,0007 là tiêu 0,4 h GPU cuối cùng vào thứ không phát hiện được.

## Watch out
Notebook Kaggle chia sẻ MỘT namespace giữa mọi cell và mọi hàm trong cell. Alias module ngắn
(`_g`, `_d`, `_t`, `_s`) rất dễ bị biến vòng lặp ghi đè. Triệu chứng: kernel vẫn COMPLETE, log
chỉ có một dòng trước khi chết, và audit JSON ghi `changed 0` — trông y như "overlay chạy nhưng
không đổi gì", trong khi thực ra nó chết ở dòng 3. Luôn đọc dòng `[tag] FAILED` trong log, đừng
chỉ đọc file audit.
