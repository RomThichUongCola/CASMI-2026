---
title: "Cross-pol rank-1 swap Neg_ens chốt; tail-reorder là nguyên nhân mọi bad; z() che khuất biến out"
author: Nguyenhuucong
date: 2026-12-06
branch: main
id: l-crosspol-swap
scope: repo
status: active
src: agent
---

## Decided
Rank-1 swap cross-polarity dùng Neg_ens = 0.5·NegGLACIER + 0.5·FIORA trong cả gate (Δ >= 0.10) lẫn z-map (zf/4 term): offline 400 clean-val +0.00771 CI[+0.00167,+0.01542], C1 = 0, bad = [] — mạnh hơn Arm B NG-only (+0.00473). FIORA-Neg và NegGLACIER bổ sung nhau trong vùng neg/dual; FIORA-pos zero-shot trên HCD-domain dùng cho tail-only là null (+0.0028, CI chứa 0) và 3 ca C1 (0159/0164/0179) âm lớn.

## Tried and ruled out
Tail-reorder (reorder ranks 2-25 theo z-score 4-way trong cùng cell với swap) là nguyên nhân của MỌI bad ca (9/400, gồm 3 ca C1 −0.167..−0.447). Chỉ giữ rank-1 swap; mọi tail-reorder dùng FIORA bị reject.

## Watch out
Trong notebook cell, hàm `z()` khai báo biến cục bộ `out = np.zeros(...)` che khuất biến DataFrame `out` dùng ở assert cuối cell → TypeError "list indices must be integers" → kernel ERROR sau khi đã score xong (H18 v3 mất 1 GPU slot vì bug này). Fix: gán `out = sub.copy()` TRƯỚC assert.
