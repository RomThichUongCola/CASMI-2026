---
title: "Ba kieu hong im lang trong mot phien: dem so luong thay vi tin traceback"
author: Nguyenhuucong
date: 2026-10-31
branch: main
cost: { minutes: 94, tokens: 378811 }
touches:
  - ".python-version"
  - ".serena/.gitignore"
  - ".serena/project.yml"
  - CLAUDE.md
  - artifacts/adversarial_importance.csv
  - artifacts/adversarial_query_profile.csv
  - artifacts/adversarial_run.log
  - artifacts/adversarial_summary.csv
  - artifacts/aggregation_seed0.csv
  - artifacts/analog_bins.npz
---

## Decided
Moi kernel do/overlay phai in ra cac bo dem TRUNG GIAN ngay trong vong lap, khong chi ket qua
cuoi: `processed`, `n_match`, `scored`, `inserted`. Mot con so 0 o giua log la tin hieu hong,
khong phai "khong co du lieu".

Ba kieu hong gap trong cung mot phien, ca ba deu nam sau `except Exception: continue`:
1. `np.memmap('pc_smiles.npy')` doc CA header .npy -> offset lech -> SMILES ra rac ->
   `truth_found` 1/68 thay vi 44. Dung `np.load(mmap_mode='r')`.
2. `dict(scored)` voi `scored=[(diem, smiles)]` -> dao khoa/gia tri, chi no khi sort.
3. `spec` thieu khoa `mode` -> `rr_features_runtime.features_for` nem KeyError o dong 75
   (khong phai o dau ham) -> bi `except: continue` nuot -> `formula_match: 4284` nhung
   `scored: 0`, nen khong co ung vien nao duoc cham.

## Tried and ruled out
- Tin vao "kernel status = complete" la du. Ca ba lan kernel deu COMPLETE.
- Doc log commit de kiem overlay: luot commit cua notebook cuoc thi chi chay 12 phan tu
  (con lai la placeholder 1 ung vien), nen overlay co the ra 0 mot cach HOP LE va che mat
  loi that. Phai dung cuong buc: mot ban `lib_tau` mo toang de ep chay dung duong.

## Watch out
- Dau hieu manh nhat khong phai exception ma la NHIP DO: 1,1 s/ca so voi 2,9 s/ca la hong,
  khong phai toi uu. Quet nhanh gap 3 phai duoc dieu tra truoc khi mung.
- Truoc khi tin mot mo hinh "gioi hon", phai do lai tren pho timsTOF cua chinh cuoc thi:
  MassBank phong dai 2,2 lan vi GLACIER nho mot phan cap pho-cau truc MassBank.
