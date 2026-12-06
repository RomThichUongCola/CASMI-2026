---
title: "Vast.ai RTX 4070 Ti SUPER: Spec2MolGen-v3 + SpecCrossRanker-v2 training, cuDNN SDPA NaN fix, EMA non-persistent buffer fix, and relative score gating"
author: Nguyenhuucong
date: 2026-11-29
branch: main
id: l-d091efa0
scope: repo
status: active
src: agent
---

## Decided
- Trained both `Spec2MolGen-v3` (`18 ep`, `56.8m`, `MFU=18.8%` vs 176 TF peak / ~38% vs FP32-acc, `best_ce=0.47407`) and `SpecCrossRanker-v2-NP` (`10 ep`, `44.6m`, `loss=0.6647`, `g_top1=0.9300`) on Vast.ai `RTX 4070 Ti SUPER` (`$0.2089/hr`, total session cost `$0.54` from `$5.30` -> `$4.76`), then destroyed instance cleanly.
- Verified zero-leak benchmarks:
  - `SpecCrossRanker-v2-NP` (`192-way zero-leak`): `overall_cos_mrr25` `0.84036 -> 0.88307` (`+0.0427`), `overall_xrank_mrr25` `0.83408 -> 0.88142` (Ep 08, `+0.0473`) / `0.87861` (Ep 10).
  - Unified GPU C3 (`N=128`, `Spec2MolGen-v3-EMA` + `NPScaffoldEditor` + `SpecCrossRanker-v2-NP-EMA` + `frag_rescore`): `formula gen_rec=0.1667` (with `tier_a_hard=0.05`), `mrr_xr=0.07863 -> mrr_xr_frag=0.10406` (`tier_b=0.2000`).
- Built & E2E-verified Stage-5 submissions `Phase F3` (`Ranks 1..2` locked + gentle `w=0.40` RRF) and `Phase G3` (`Ranks 1..3` locked + relative score-gated promotion/tail).

## Tried and ruled out
- **PyTorch 2.5.0+cu124 `SDPBackend.CUDNN_ATTENTION`**: backward pass with broadcast 4D additive `attn_mask` in `SpecCrossRankerV1.fusion_blocks` emitted `NaN` gradients on 2/8–4/8 batches (`loss=nan`, `g_top1=0.0632`). Disabling `CUDNN_ATTENTION` (`FLASH_ATTENTION` + `EFFICIENT_ATTENTION` + `enable_cudnn_sdp(False)`) yielded `0/8` NaN steps immediately.
- **Unfiltered `model.named_buffers()` when saving EMA `.pt`**: serialized 6 non-persistent LUT buffers (`mol_encoder.pair_lut`, `spd_lut80`, `bond_lut80`, `c80`, `cls_mask`, `pos63`), breaking `load_state_dict(..., strict=True)` until filtered by `state_keys = set(model.state_dict().keys())`.
- **Absolute logit floor `-0.50` for `PairCrossInteractionHead`**: raw `SpecCrossRanker-v2-NP` pair scores before `group_logit_scale` average `-1.27` on true matches (`-1.57` non-match median), so `-0.50` blocked 100% of insertions (`0 rows`). Replaced with relative gating (`ret_med - 0.15` floor, `+0.12` competitive margin).

## Watch out
- Always check actual `xrank` raw score distribution on validation queries before choosing Stage-5 score gates.
- `vastai destroy instance` prompts interactively `[y/N]`; pass `yes | env -u VAST_API_KEY vastai destroy instance <id>` when automating shutdown.
