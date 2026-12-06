---
title: Np.memmap trên tệp .npy đọc CẢ header 128 byte nên mọi offset lệch
author: Nguyenhuucong
date: 2026-11-23
id: l-15513ef6
scope: repo
status: active
touches:
  - scripts/build_c2_formula_ret_notebook.py
---

## Decided
Các mảng PubChem (`pc_mass.npy`, `pc_off.npy`, `pc_smiles.npy`) là tệp `.npy` có header.
`np.memmap(path, dtype=np.uint8)` map **toàn bộ tệp kể cả header**, nên mọi chỉ số lấy từ
`pc_off` bị lệch đúng kích thước header và `smiles_at(i)` giải mã ra rác.

Triệu chứng: **không có exception nào**. `Chem.MolFromSmiles` trả `None` cho gần hết, nên
`matches` rỗng, `truth_found` sụp từ 44/68 xuống 1/68, và kernel vẫn chạy tới hết. Dấu hiệu
duy nhất là thời gian: 1,1 s/ca thay vì 2,9 s/ca — quét nhanh bất thường vì mọi thứ hỏng sớm.

Cách đúng, y như kernel gốc `scripts/build_c2_formula_ret_notebook.py`:

```python
_blob = np.load(smi_p, mmap_mode='r')      # np.load mới bỏ header
a, b = int(off[i]), int(off[i + 1])
if not (0 < b - a <= 400): return None     # guard này cũng phải giữ
bytes(np.asarray(_blob[a:b])).decode('utf-8', 'replace')
```

**Why:** đây là dạng hỏng nguy hiểm nhất trong repo này — không traceback, không cờ,
chỉ một con số nhỏ hơn đáng kể so với lần chạy trước. Xem casmi-dreams-embedding-rank1-closed
(leakage) và bài học "ba kiểu no-op im lặng" trong `.trail/learnings/`.

## Watch out
mọi kernel đọc `pc_*.npy` phải (1) dùng `np.load(mmap_mode=...)`,
(2) in `truth_found`/`n_match` của lô đầu tiên, (3) so nhịp độ với lần chạy trước — nhanh
hơn 2× là dấu hiệu hỏng, không phải tối ưu.

_From Claude Code's memory of this repo, last updated Oct 31._
