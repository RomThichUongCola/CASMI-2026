---
title: "4 datasets widely-used bị flag not-reproducible (pubchem-tier, attributed-v4g); kemaloban 0.554 xác nhận tuyến FIORA-PosNeg fine-tune"
author: Nguyenhuucong
date: 2026-12-06
branch: main
id: l-compliance-taint
scope: repo
status: active
src: agent
---

## Decided
Theo dõi host reply trên discussion 764288/762314/765066/765140 trước khi chốt 2 lượt nộp cuối. Tuyến H20 fine-tune FIORA-OS-v1 trên train.parquet (dual polarity) được xác nhận đúng hướng bởi disclosure của kemaloban (team 0.554 LB #5) — họ fine-tune 5-fold FIORA-PosNeg + DreaMS-GINE R20-v3/R20-v2.

## Tried and ruled out
Không có gì bị loại trong phiên này ngoài: tail-reorder FIORA (đã ghi ở learning khác), FIORA-pos zero-shot dùng cho tail-only C1 pos (null, +0.0028 CI chứa 0).

## Watch out
4 datasets widely-used bị flag "not reproducible" trong discussion 764288 (Edwin Hauwert, 4 votes): prvsiyan ranker-features + fp-models-v2, megayak sim-ranker-rows, **ahmedberatozer/casmi26-pubchem-tier** (dùng cho C2 PubChem funnel), **dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets** (base của f524). Kemaloban đã xóa bgunshui scorer-v2 + ozertuu analog-channel khỏi Slot 1 của họ. Marie Killian 11-22: checkpoint công khai dùng được nếu training code + permitted data có sẵn và reproducible "with reasonable delta" — nhưng nếu host rule chặt hơn, C2 funnel và v4g base có thể mất; chuẩn bị sẵn nguồn chính chủ (PubChem API rebuild như /tmp/k522/ppr) làm fallback.

In the code:
- Discussion: `kaggle competitions topics show enveda-CASMI26-molecule-id-mass-spectra 764288` (và 762314, 765066, 765366)
- FIORA training pipeline gốc: `BAMeScience/fiora@21dc75b` notebooks/train_model.ipynb — loss GraphwiseKLLoss, y_tag=compiled_probsALL, Adam lr 2e-4 wd 1e-5 batch 32, Metabolite + FragmentationTree(m.MOL).build_fragmentation_tree(depth=1) + match_fragments_to_peaks(mz, list(intensities), tol) (int_list phải là list Python, không phải np array)
- H20 fine-tune script: vast `/workspace/fiora_train/finetune_h20.py`
