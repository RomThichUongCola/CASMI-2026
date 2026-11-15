---
title: "Kenh pho Enveda-180: hieu chuan nguong offline truoc khi tieu luot nop"
author: Nguyenhuucong
date: 2026-10-26
branch: main
cost: { minutes: 30, tokens: 118220 }
touches:
  - ".python-version"
  - artifacts/adversarial_importance.csv
  - artifacts/adversarial_query_profile.csv
  - artifacts/adversarial_run.log
  - artifacts/adversarial_summary.csv
  - artifacts/aggregation_seed0.csv
  - artifacts/analog_bins.npz
  - artifacts/channel_scores_decoy0.pkl
  - artifacts/channel_scores_molf30.pkl
  - artifacts/channel_scores_real0.pkl
---

## Decided
- Dung release Enveda-180 (Zenodo 21346580, CC-BY-4.0) lam thu vien pho tham chieu thu hai trong notebook nop bai: khop theo khoi luong trung tinh +-10/50 ppm, cung phan cuc, entropy similarity cua casmi.spectra, roi dat cau truc khop len hang 1 khi sim >= 0,90.
- Nguong phai hieu chuan OFFLINE bang pho co khoa that truoc khi tieu luot nop. Tren 400 phan tu cua chinh tep test (cau truc that khoi phuc 400/400 bang khop mang pho chinh xac voi train.parquet, lay max tren ca 3 pho/phan tu): >=0,99 phu 10,0% precision 1,000; >=0,95 phu 70,5% precision 0,986; >=0,90 phu 88,2% precision 0,986; >=0,85 phu 91,0% precision 0,984; >=0,80 phu 92,5% precision 0,978.
- Chon 0,90 lam nguong dat hang 1. Chen hang 2 vo ich: tren 12 phan tu smoke, ca sai duy nhat cua ban nen da nam san o hang 2, nen gia tri chi den tu viec de hang 1.

## Tried and ruled out
- Nguong 0,99 "cho an toan": chi cham 10% so phan tu, gan nhu la ban nen — mot ket qua 0,464 gan nhu khong noi duoc gi ve do phu tap an.
- Bo rang buoc cung phan cuc khi khop: bang hieu chuan doi tung dong (120 ca) => vo dung, giu rang buoc.
- Hieu chuan bang mau 120 pho voi 1 pho/phan tu: danh gia thap do phu (45,8% o 0,90 thay vi 88,2%) vi overlay lay max tren nhieu pho. Phai lay max nhu overlay that.

## Watch out
- Toan bo release la Q-TOF, con pho cuoc thi la timsTOF: cung hop chat nhung khac phep do, nen similarity thuc te 0,94-0,99 chu hiem khi 1,0. Dung ky vong khop tuyet doi, va dung vi the ma ha nguong qua thap.
- Ve cau truc, release gan nhu la tap con cua train (180.341/184.057 cau truc da co pho train; chi 3.716 la moi). Gia tri that cua kenh nam o viec XEP LAI hang 1 (loi hang 1<->2 la loi chu dao), khong phai o do phu ung vien.
- score_key la InChIKey14 chuan hoa tautomer, khong phan biet lap the: doi chuoi SMILES cung khoa la vo hai, dung lay "changed" lam thuoc do rui ro.
