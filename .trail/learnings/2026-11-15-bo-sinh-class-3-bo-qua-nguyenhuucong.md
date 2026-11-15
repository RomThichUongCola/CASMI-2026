---
title: Bo sinh Class-3 bo qua pho vi memory dai 1
author: Nguyenhuucong
date: 2026-11-15
branch: main
cost: { minutes: 46, tokens: 225307 }
id: l-5419510b
scope: repo
status: active
src: agent
touches:
  - docs/holdout-v2-and-leak-audit.md
  - kaggle/ho-leak-audit/audit.py
  - kaggle/ho-leak-audit/kernel-metadata.json
  - scripts/build_class2_honest_variant.py
  - scripts/build_holdout_v2.py
  - scripts/eval_holdout_v2_instrument.py
---

## Decided
Nut that cua bo sinh spectrum-to-SMILES la DUONG VAO CUA PHO, khong phai du lieu. Do duoc
tren 150.000 cap pho-cau truc that: thay toan bo pho bang so 0 chi doi token-loss -0,00005
nats; xao tron pho giua cac dong doi -0,00009. Phan phoi token dau cua bon phan tu val khac
nhau chi cach nhau L1 = 0,0017. Mo hinh chi hoc phan phoi bien cua SMILES.

Nguyen nhan: pho 2.000 bin di qua MOT lop Linear(2000 -> 256) thanh MOT vector, roi encoder
chay o do dai chuoi 1. Cross-attention voi memory dai 1 suy bien thanh hang so cong theo tung
mau; do duoc do lech chuan theo vi tri la 1,4e-08 so voi 0,0125 khi memory dai 8. Decoder
khong co cho nao de can manh pho voi phan cau truc.

## Tried and ruled out
- Doi nhieu epoch hon: val_loss van giam deu (0,870 -> 0,666) nhung loss khong phu thuoc pho.
  Teacher forcing che mat suy sup nay vi luon cho tien to dung.
- Do coverage bang beam search: beam tim mode, khong do support, va beam_search hien tai chay
  mot forward cho MOI beam o moi buoc nen width 200 la 200 forward/buoc. Dung lay mau N chuoi
  song song trong mot forward moi buoc.
- Ket luan "du lieu thieu": sai. Tap train la 150.000 pho that, mot cau truc mot pho; tap val
  7.500 cau truc khong trung cau truc nao voi train; 0 khoa trung proxy Class-3.

## Watch out
- gen_train_150k.parquet KHONG co cot adduct/instrument/neutral_mass. adduct rong anh xa ve
  id 0 = padding_idx = vector 0, nen moi hang embedding adduct 1..N chua tung nhan gradient.
  Danh gia checkpoint do tren proxy Class-3 se bom vector NGAU NHIEN chua train vao
  conditioning: ti le hop le SMILES la 50-57/100 tren val nhung chi 2-4/100 tren proxy. Moi
  so proxy sinh ra tu checkpoint train khong co cot adduct deu bi nhieu.
- Khoa so sanh: ca dap an va ung vien phai di qua CUNG mot ham _key14. Khong tron voi cot
  key14 cua parquet proxy (cot do chuan hoa tautomer; ban RDKit tren instance Vast co binding
  TautomerEnumerator hong va roi ve khoa tho, la thuoc do chat hon).

In the code:
- `Seq2Seq.encode_condition` trong `scripts/train_gen_bf16.py`, nhanh `--encoder linear`.
- Cong dang ky truoc: `scripts/gate_c3_conditioning.py` (delta loss khi xao pho >= 0,20 nats,
  L1 token dau >= 0,05, hop le >= 0,80).
- Do coverage: `scripts/eval_c3_sampler_coverage.py` voi `sample_candidates`.
- Tai lieu: `docs/class3-generator-input-pathway.md`.
