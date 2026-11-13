---
title: Fork mount thêm wheel RDKit cũ bị trừ khoảng một phân tử trên LB
author: Nguyenhuucong
date: 2026-11-12
branch: main
cost: { minutes: 38, tokens: 664887 }
id: l-eddc65d4
scope: repo
status: active
src: agent
touches:
  - scripts/eval_class1_fragment_veto.py
  - scripts/build_class2_union_variant.py
  - scripts/build_baseline_repro_notebook.py
  - artifacts/_watch_subs2.py
---

## Decided
Mọi fork của notebook 0.487 phải giữ nguyên dataset_sources của bản gốc. Không thêm wheel hay dataset nào vào fork mà chưa đo riêng chi phí của nó.

## Tried and ruled out
Builder union tự append dataset alexchilton/rdkit-2025-3-6-cp313 lên trên metric/rdkit-2026-3-3-wheel mà bản gốc đã có.
Do tren LB: baseline copy y nguyen (khong them dataset, khong overlay) = 0.487, tai lap chinh xac. Moi fork co them wheel cu: 0.480 va 0.475, 0.475.
=> Wheel RDKit thu hai lam mat 0.007-0.012 (~1 phan tu).
Cung vi vay, hieu ung cua luat union tail (0.480) nam trong khoang [-0.012, +0.005], khong phan giai duoc tren nen bi tru diem; +0.027 offline khong dich chuyen duoc.
Da go append khoi scripts/build_class2_union_variant.py.

## Watch out
0.487 va 0.475 chi khac nhau 1,5 phan tu, dung bang do lon cua moi hieu ung dang tim. Truoc moi A/B phai kiem dataset_sources cua ban build trung khit nen da do, neu khong se quy sai ca cho overlay.
scripts/build_baseline_repro_notebook.py la moc: no assert cell text khong doi va dataset_sources khong doi.

In the code:
scripts/build_baseline_repro_notebook.py (build tai lap, co assert)
scripts/build_class2_union_variant.py (da go wheel_source)
kaggle/pulled-487/kernel-metadata.json (nguon chuan, 12 dataset)
artifacts/submitted.txt (refs 58280382 = 0.487, 58279637 = 0.480)
