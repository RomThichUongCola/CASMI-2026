---
title: Sap encoder la diem dung cua moi ham muc tieu kieu hieu
author: Nguyenhuucong
date: 2026-11-15
branch: main
cost: { minutes: 38, tokens: 95177 }
id: l-c5181619
scope: repo
status: active
src: agent
touches:
  - docs/class3-generator-input-pathway.md
  - scripts/eval_c3_sampler_coverage.py
  - scripts/gate_c3_conditioning.py
  - scripts/probe_c3_sampler.py
  - scripts/train_gen_bf16.py
---

## Decided
Khi mot encoder trong mo hinh sinh da sap thanh hang so, MOI ham muc tieu dang "hieu cua hai
lan goi" deu co gradient bang 0 tai do va khong the tu thoat ra:
  - CE next-token: nghiem re nhat la mo hinh ngon ngu SMILES vo dieu kien.
  - InfoNCE / margin loss: phat `relu(m + CE(dung) - CE(xao tron))`. Khi memory(dung) =
    memory(xao tron), dao ham cua HIEU theo tham so encoder bang 0 tuyet doi.
Do duoc: margin weight 1,0 nat trong 3 epoch cho delta tren val = 0,00014 +- 0,0007, tuc
khong phan biet duoc voi 0.

Thoat ra chi bang mot dich TUYET DOI (vi du van tay Morgan cua chinh cau truc dich), vi neu
memory sap thi loss dung o muc te nhat chu khong triet tieu dao ham.

## Tried and ruled out
- Them skip connection tu memory vao hidden cua decoder: khong pha duoc diem dung, vi memory
  hang so thi bias cung hang so. Ket hop skip + dich van tay: van that bai.
- Doi bieu dien dau vao (bin tuyen tinh -> tich chap -> token dinh): token dinh co tin hieu o
  khoi tao (delta +0,0349, L1 0,66 giua cac phan tu) nhung train xoa no (L1 0,011 sau 4 epoch).
- InfoNCE voi dich la trung binh embedding token: cosine giua cac cau truc khac nhau la 0,9970
  nen bai toan khong the giai; align_loss ket o log(batch) suot 6 epoch.
- Du doan van tay Morgan tu memory GOP BANG TRUNG BINH tren ~83 dinh: fp_loss dung yen o 0,86
  qua 8 epoch. Trung binh cong xoa mat dung thong tin can du doan — loi o phep gop.

## Watch out
- Cong do delta loss bang MOT hoan vi ngau nhien co do nhieu cung co voi hieu ung: chay lai
  tren cung checkpoint cho 0,00048 / 0,00068 / 0,00139 (chenh 3 lan). Phai lay trung binh
  nhieu hoan vi co seed va bao ca do lech chuan; neu khong se thay "xu huong tang gap doi"
  trong khi chi la nhieu.
- `--condition-margin-weight` cu khong hoan vi token dinh, nen tren kien truc token dinh no la
  no-op. Moi phep thu xao tron phai tac dong len DUNG dai dien ma mo hinh tieu thu.
- `rdkit.DataStructs.ConvertToNumpyArray` bao "Expecting a Numeric array object" tren ban RDKit
  cua instance Vast. Dung `fp.ToBitString()` roi `np.frombuffer(...) - ord("0")`.

In the code:
- `--decoder-skip`, `--fp-weight`, `--align-weight` trong `scripts/train_gen_bf16.py`.
- Cong: `scripts/gate_c3_conditioning.py --shuffle-repeats 16`.
- Tai lieu day du: `docs/class3-generator-input-pathway.md`.
