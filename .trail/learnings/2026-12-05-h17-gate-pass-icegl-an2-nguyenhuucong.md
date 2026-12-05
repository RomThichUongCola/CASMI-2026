---
title: "H17 offline gate PASS: ICEGL fusion paired +0.00317 CI>0 trên clean-val (scripts/phase_h17_overlay.py)"
author: Nguyenhuucong
date: 2026-12-05
branch: main
scope: repo
status: active
src: agent
touches:
  - scripts/phase_h17_overlay.py
  - artifacts/public_notebook_scan_2026-12-04.json
---

## Decided

H17 = H13 v4 (0.516) + Stage A ICEBERG/GLACIER same-formula fusion (FUSE_KEEP1, AS355, 0.5/0.5, min_covered=2) + Stage B AN2 analog rank-2 insert (library_max<0.80, score>=0, max 1/list, never rank 1). Offline gate trên clean-val 400 (spectra sẵn cho 250): paired MRR@25 +0.00317, 95% CI [+0.0010, +0.0059], P(better)=1.0; C2 +0.006, C1 +0.0033, C3 0.0; 78/400 lists rerank, rank 1 không đổi, multiset nguyên. Đó là phép đo offline đầu tiên có CI>0 cho thay đổi không đụng rank 1 kể từ honest_mass_prior. Kích thước khớp chính xác với LB delta +0.003 của exp355 (cùng cơ chế trên nền public).

## Tried and ruled out

- ICE budget 1800s trên CPU cho 9434 candidates val: không đủ (2999/9434 predictions, aggregation không chạy → scored=0). Cần 4500s. Trên Kaggle GPU T4 (mục tiêu thật) budget 2400s đủ vì pred_per_s cao hơn CPU ~5x.
- .venv thiếu pip: ICE/GL runner subprocess gọi `sys.executable -m pip install --no-index` → "No module named pip". Fix: `.venv/bin/python -m ensurepip`. Sau đó từng lỗi deps: tqdm → h5py/pygmtools/multiprocess/platformdirs → packaging → pyyaml (cả 2 runners đều cần).
- GL scored 635/688 cands trong smoke 12-phân-tử (61s) và 2925/9434 trong val; ICE cùng cỡ sau budget fix.

## Watch out

- Notebook stage-cache của val 400 (submission.csv trong tar) là 400 REAL lists (median 25 candidates) — không phải placeholder như output commit-run của kernel Kaggle.
- `run_ice`/`run_gl` mất 2 lượt khi budget gấp đôi nhưng mỗi runner cần budget RIÊNG; script gate đã nâng cả hai.
- GLACIER wheels phải trỏ về `ice_pkg/wheels` (như overlay global_fwd_rerank pattern) — để GL không tự cài lại từ mạng.
- Notebook 0.521 với docker pin 31523 = py3.12; notebook H16 của ta pin 9a6bcf = py3.13 → cp312 wheels ICE/GL fail pip install. H17 builder phải giữ docker pin của H13 (fc720 = py3.12).

In the code: scripts/phase_h17_overlay.py (Stage A `_rerank_same_formula`, Stage B `run_phase_h17_an2`); scripts/_h17_gate_{prep,run,score}.py; dữ liệu gate /tmp/k522/h17_gate; packages /tmp/k522/{ice_pkg,gl_pkg} (tải từ ahmedberatozer/casmi26-iceberg + casmi26-glacier).
