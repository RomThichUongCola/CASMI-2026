# Phase H18: Cross-Polarity Consensus (f524 + Neg-GLACIER 4-ens)

## Kết quả offline (400 clean-val, nền h17v2 MRR 0.64271)

| cấu hình | overall ΔMRR | 95% CI | P(>0) | C1 | C2 | C3 |
|---|---|---|---|---|---|---|
| Arm A (FUSE_KEEP1 ranks 2-25) | +0.00355 | [+0.00042,+0.00758] | 0.981 | 0 (ch0) | +0.0125 (3 ca) | +0.0017 (2 ca) |
| Arm B (AND-gated rank1 swap + Arm A) | +0.00480 | [+0.00102,+0.01018] | 0.981 | 0 | +0.0125 | +0.0067 |
| Arm B reweighted (test polarity 69/24.25/6.75) | +0.00473 | | | | | |

Cơ chế: 4 ca đổi — 3 ca C2 truth nhảy rank 15→2 nhờ z_neggl (GL/ICE đều None hoặc hòa) + 1 ca C3 truth 0.333→1.0 qua AND-gated rank1 swap (lib<0.80, leader_GL<0.70, ΔNegGL≥0.10, cand_GL≥leader_GL, GL>0, best_alt≤15, [M-H]-≥4 frag peaks, không APEX/ExtLib-promoted).

## Phép đo bền
- Weights (1/8,1/8,1/2) → (0.25/0.5 → 0.5/0.25 → 0.5/0.5 → 0.25/0.7): cùng 4 ca.
- Δabs threshold 0.08–0.15: cùng 3 swaps.
- Từng hole riêng (GL>0, mh4, rank15): giữ trọn +0.00480. ALL-4 + apex-lib<0.5 mất 2 ca C2 → dùng apex_changed = r1(pre_apex) != r1(current).
- Pure-neg rank1 swap theo neggl ALONE: -0.074 (P=0.11) — bẫy tuyệt đối; AND-consensus bắt buộc.

## Triển khai
- Notebook `nguynhucng/casmi26-h18-crosspol` (f524 + cell crosspol, v5).
- Cell tự chứa: tự load 4 ckpt neg-glacier theo shape (d_model 256/320/384), featurize chỉ neg-capable mids, spectral_entropy_sim logic phase_h11, empty_cache trước, audit `h18_audit.json` (ckpts_loaded, neg_scored, dual_with_gl, changed, groups).
- Bảo hiểm: `kaggle/phase-h18b-arma/` (Arm A rank-1-locked, +0.00289 reweighted).

## Slot plan 2026-12-06
- 12h: f524 verbatim (ref 59423426)
- 17h: H18 Arm B (đợi LB f524 ≥ 0.523)
- 22h: H18b Arm A bảo hiểm (thay v214salt theo brain-c2)
