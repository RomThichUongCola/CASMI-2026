---
title: "Class-3 edit labels pass the density gate, but the learned class head cannot beat the channel's candidate ordering"
author: Nguyenhuucong
date: 2026-11-16
branch: main
cost: { minutes: 1, tokens: 458 }
id: l-7ac4a6da
scope: repo
status: active
src: agent
---

## Decided

Keep the Class-3 edit-label recipe in scripts/build_c3_edit_labels.py (find_labels, zip_smiles,
norm_fragment): a label exists when the truth and a retrieved parent share one MMPA cut core and
the truth's substituent at that core is in the mined (context, substituent) vocabulary. On 29,372
train queries (543 eval keys removed) 4,751 = 16.18% are positive, giving 8,573 labels over 1,021
of 1,982 classes with at least two samples and 6,932 positive (query, parent) pairs. The data gate
passes.

Do NOT integrate the trained head (scripts/train_c3_edit_head.py) into the submission. The
pre-registered deployment gate, measured by scripts/eval_c3_edit_head.py, fails.

## Tried and ruled out

Class ranking inside one parent is real: scripts/eval_c3_edit_head_blend.py shows that blending
the head with the vocabulary prior at alpha=1.5 lifts MRR@25 from 0.0451 to 0.0654 (paired
clustered bootstrap 95% CI [+0.0055, +0.0354], P(better)=0.997) and top25 from 17.3% to 27.7% on
739 held-out pairs. Controls: permuting the spectrum between pairs collapses it to 0.0295,
parent-only reaches 0.0529, query-only 0.0651, so the spectrum carries the signal and the parent
adds almost nothing.

That gain does not reach the candidate list. With the channel's own ordering reproduced in the
same script (0.0957/0.0462/0.0956 against the stored 0.0968/0.0466/0.0956), no variant beats it
consistently: center1.5 gives +0.0095 / -0.0064 / -0.0108 across seeds 0/1/2, and multiplying the
channel score by p_model^beta gives +0.0007 / +0.0009 / -0.0055. Sign flips between splits.

Also ruled out: the pair head as an insertion gate (AUC 0.75 against 0.726 for parent_score
alone, so it mostly relearns retrieval confidence). And a plain support ordering, which beats the
channel by +0.023 on seed 0 but loses 0.011 and 0.017 on seeds 1 and 2, a reminder that 192
queries only resolves effects of roughly 0.02 and up.

## Watch out

The channel's fragment score, computed in _candidate_score in
scripts/eval_timstof_analog_editing.py, is
(0.4*parent_score + 0.6*Tanimoto(product, parent)) * (1 + min(0.25, 0.03*log1p(support))).
Recovered by solving from two stored candidates: 0.6472*1.1772 = 0.7619 and 0.7060*1.25 =
0.8825. A replica that omits the support factor scores 20-30% lower and makes any
"model beats support" comparison look true against a crippled baseline.

Three more replica faults, each of which flipped the answer before it was fixed: the 10 ppm mass
window must be applied BEFORE any top-k cut in scripts/eval_c3_edit_head.py (fragment masses are
additive, so this needs no product); one class must emit a candidate for EVERY core carrying its
context; and a replacement equal to the split's own substituent must be skipped or the parent
itself appears as a candidate with Tanimoto 1.0 and takes rank 1.

The support baseline's tie-break in train_c3_edit_head.py matters: the default np.argsort
(quicksort) gave 0.0520, the stable order that matches the mined vocabulary sort (-support, then
smiles) gives 0.0451. State the tie-break or the baseline is not a number.

On the Vast box, torch with 12 or more threads segfaults silently after the data loads; 8 threads
is stable.

Data and results: artifacts/c3_edit_labels/, artifacts/c3_edit_dataset/,
artifacts/c3_edit_head_eval_chan/report.json, docs/c3-edit-labels.md.
