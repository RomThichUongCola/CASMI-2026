---
title: Vector 2000 bin pha mat cau truc dinh cua pho MS2
author: Nguyenhuucong
date: 2026-11-15
branch: main
cost: { minutes: 16, tokens: 66170 }
id: l-7f779c5f
scope: repo
status: active
src: agent
touches:
  - docs/class3-generator-input-pathway.md
  - scripts/build_gen_val_proxy.py
  - scripts/eval_c3_sampler_coverage.py
  - scripts/eval_isomer_separability.py
  - scripts/gate_c3_conditioning.py
  - scripts/probe_c3_conditioning.py
  - scripts/probe_c3_sampler.py
  - scripts/train_gen_bf16.py
---

## Decided
Phai dua TUNG DINH thanh mot token, khong duoc dua vector bin cho mo hinh. Pho MS2 that chi
co trung vi 21 bin khac 0 tren 2000. Mot tang tich chap tren vector day do tra ve gan nhu
hang so: do tren 64 pho val, do lech chuan dau ra tho GIUA cac pho khac nhau chi 0,00011
(so voi 0,00043 TRONG mot pho). Phan lon cua so tich chap khong chua dinh nao nen chi con bias.

Phep thu re nhat de biet mot kien truc co dung duoc dau vao khong: o KHOI TAO, do loss that
so voi loss khi xao tron dau vao giua cac mau. Ket qua tren cung 64 mau:
  peaks  4,4417 -> 4,4766  (delta +0,0349)
  cnn    6,2533 -> 6,2533  (delta +0,0000)
  linear 5,2499 -> 5,2499  (delta -0,0001)
Chi bieu dien token dinh mang tin hieu theo tung mau. Dung phep thu nay truoc khi tra GPU cho
bat ky kien truc dau vao nao.

## Tried and ruled out
- Tang so epoch: khong chua duoc duong vao da chet ve cau truc.
- Tich chap nhieu tang hon / nhieu kenh hon: van la tong cua cac cua so gan nhu rong.
- Do bang vector bin trong phep thu xao tron tren mo hinh token dinh: luon ra delta = 0 mot
  cach vo nghia, vi mo hinh khong dung vector do. Phep thu phai xao tron DUNG dai dien ma mo
  hinh tieu thu.

## Watch out
- Decoder o do dai ~158 voi batch 256 lam OOM tren GPU 12 GB khi co tien trinh khac chay
  cung. Ha batch va tang grad-accum de giu nguyen batch hieu dung.
- Neu loc `smiles.len() <= maxlen-2` voi maxlen khac nhau o luc tao tap val va luc train thi
  tap val lech vai chuc khoa. Giu cung maxlen o ca hai noi.

In the code:
- `peak_features` va `--encoder peaks` trong `scripts/train_gen_bf16.py`.
- Cong: `scripts/gate_c3_conditioning.py` (xao tron tac dong len chinh token dinh).
- Tai lieu: `docs/class3-generator-input-pathway.md`.
