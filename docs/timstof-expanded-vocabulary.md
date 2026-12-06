# Expanded timsTOF fragment vocabulary

Run date: 2026-11-12.

## Hypothesis and rule

The original one-cut vocabulary kept at most 40 substituents per attachment
context with support at least 5. The Class-3 coverage was limited by missing
substituents, not by the candidate mass gate. I expanded the gallery-mined
vocabulary to:

- support at least 3;
- at most 200 substituents per context;
- the same five-heavy-atom minimum core and eight-heavy-atom maximum
  substituent;
- the same parent retrieval, spectral reranking, two-step manual edits,
  exact-mass window, and candidate cap.

No target key or truth mass was used during generation. For the independent
seed-1/seed-2 checks, the vocabulary was mined from the union of the seed-0,
seed-1, and seed-2 gallery audits with all 543 query keys excluded.

## Measurements

All runs used the DreaMS adapter embeddings, eight parents, parent pool 256,
spectral rerank weight `0.25`, and a `10 ppm` candidate mass window.

| Split | Old vocabulary | Expanded vocabulary | MRR delta |
|---|---:|---:|---:|
| timsTOF seed 0 | `31/192` | **`41/192`** | `0.08067 -> 0.09684` |
| timsTOF seed 1 | `13/192` | **`19/192`** | `0.03929 -> 0.04658` |
| timsTOF seed 2 | `21/192` | **`32/192`** | `0.06557 -> 0.09564` |

The paired occurrence-level MRR delta over the three splits is `+0.017845`
with a bootstrap 95% CI `[+0.005741, +0.031125]`. The unique-key estimate is
`+0.013650`, CI `[+0.002116, +0.026071]`. Seed 0 gained 11 and lost 1 exact
hits; seed 1 gained 6 and lost 0; seed 2 gained 13 and lost 2.

Seed 2 is the cleanest confirmation because its query keys were excluded from
the vocabulary before mining and the result has a CI above zero.

An independent raw-InChIKey14 audit recomputed every target and candidate
directly from SMILES. It reproduced the same coverage transitions
(`31 -> 41`, `13 -> 19`, `21 -> 32`), so the gain is not caused by the older
RDKit tautomer-binding fallback.

## Artifacts

- Expanded seed-0 vocabulary:
  `artifacts/timstof_fragment_vocabulary_top200.json`
- Union-excluded vocabulary:
  `artifacts/timstof_union_fragment_vocabulary_top200.json`
- Seed-0 report:
  `artifacts/timstof_fragment_editing_adapter_top200_seed0.json`
- Seed-1 report:
  `artifacts/timstof_fragment_editing_adapter_union_top200_seed1.json`
- Seed-2 report:
  `artifacts/timstof_fragment_editing_adapter_union_top200_seed2.json`

## Runtime compatibility

The Vast instance uses an older RDKit build whose `TautomerEnumerator`
binding raises a Boost argument error. The evaluator now falls back to a raw
InChIKey14 when tautomer canonicalization is unavailable. This prevents a
silent all-`None` identity failure; the fallback is conservative and should
not be used to claim tautomer-standardized coverage.

## Decision

Promote the expanded vocabulary as an in-domain Class-3 candidate-generation
improvement. Do not treat it as a general MassBank or hidden-test claim until
the test channel is regenerated and the end-to-end audit is clean.
