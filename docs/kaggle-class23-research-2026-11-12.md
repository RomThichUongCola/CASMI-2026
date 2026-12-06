# CASMI 2026 Class 2/3 Kaggle research

Research cutoff: 2026-11-12T06:05Z

Competition: `enveda-CASMI26-molecule-id-mass-spectra`

Current known solution: public LB `0.487`.

Live leaderboard at cutoff:

| Rank | Team | Public LB |
|---:|---|---:|
| 1 | Shehab Alshehabi | `0.540` |
| 2 | democat | `0.539` |
| 3 | Oleksandr Parfionov | `0.534` |
| 4 | Savko | `0.527` |

Submission budget is 5 per day. This research report did not run a submission
command during the audit; the final gated candidate was submitted separately as
ref `58265197` on `2026-11-12` and was `PENDING` at handoff. The only file
intentionally written in the repository by this research is this report.

## 1. Bottom line

There is no post-2026-11-09 public notebook with a reproducible, independent
hidden-test gain that also clears the strict NIST gate. Most late notebooks are
forks, parameter sweeps, copies of the 0.487 recipe, or title claims without an
independent score.

The useful findings are:

1. **Class 3 formula partition is the cleanest cheap move.** Stable top-5
   msBuddy formula partitioning keeps every candidate and raises the 31-case
   proxy MRR from `0.057943` to `0.099707` with paired 95% CI
   `[+0.001235, +0.098423]`. It is neutral on MassBank splits A/B and timsTOF
   seeds 0/1. It is a reranker, not a candidate generator.
2. **Class 2 source-count mass prior has a clean, gated signal.** Using only
   `base` and `engine2` as supporting source lists, the rank-1 mass rule moves
   MassBank Class-2 MRR from `0.450920` to `0.461001`
   (`+0.010081`, 95% CI `[+0.002016, +0.020833]`); the real
   `library_max <0.9` gate leaves all four beneficial moves intact. It is an
   exact no-op on the 400-query timsTOF holdout. This is a leader correction,
   not a pure tail reranker.
3. **The six-source source-count tail partition is a leakage trap.** It looks
   strong on MassBank (`+0.020099`) but collapses the timsTOF holdout
   (`-0.107888`) because `pref` is near-oracle on that holdout. Do not use it.
4. **DreaMS base plus adapted-embedding RRF is the best measured Class-3
   candidate-generation experiment.** Aggregate MRR moves from `0.059139` to
   `0.066084` over 543 unique keys, but the encoder provenance is not
   record-level NIST-audited and the exact base checkpoint must be pinned before
   this can be recommended for submission.
5. **The clean b160w/b80s reranker is runnable and has exact artifacts, but no
   independent CASMI score.** It is a proposed tail experiment, not a claimed
   gain.

## 2. Evidence and gate

Evidence labels used below:

- **VERIFIED**: checked against the primary notebook, dataset, model card,
  source code, release, or a hash.
- **MEASURED**: computed locally with a paired evaluation and a recorded
  artifact.
- **UNCERTAIN**: the claimed gain, provenance, or input contract is not
  reproducible from public information.

The strict gate in this report is stronger than the organizer's stated rules:

- Exclude NIST and every NIST-derived spectrum, filtering dependency, model,
  and checkpoint.
- Exclude unresolved third-party weights that cannot be shown to be NIST-free.
- Do not use test labels or holdout keys.
- Do not call a visible-test smoke result a generalization score.
- Do not use a public license as a substitute for provenance.

This conflicts with discussion 757307, where the organizer says MassSpecGym and
MIST weights trained only on MassSpecGym are allowed:

<https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/757307>

The stricter user rule controls here. The existing provenance audit found that
MassSpecGym and NPLIB1 contain NIST-linked source records or NIST-derived
processing. See:

<https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/750330>

PubChem and COCONUT candidate indexes are separately allowed by discussion
757309:

<https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/757309>

Discussion 758233 asks for reproducibility of small fixed index lists shipped
inside public datasets and had no answer at the cutoff:

<https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/758233>

Discussion 756893 raises the same issue for shipped ranker tables without a
public generator:

<https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/756893>

## 3. Current 0.487 audit

Primary notebook:

<https://www.kaggle.com/code/alexchilton/casmi26-lb-0-487-peaks-to-structures-scorer>

- Owner: `alexchilton`.
- Last run: `2026-11-10T10:01:53Z`.
- Public and runnable on Kaggle T4, internet off.
- Notebook SHA-256:
  `380e2c820c2a47cfad268b75cdd0dfc564350b599b9b052a1915d292987113c5`.
- Public score: `0.487`, submission `58185447`.
- Exact train input: competition `train.parquet` plus the attached public
  candidate/model assets and external spectral libraries. Test labels are not
  read.
- The visible test overlaps training; the visible run is a smoke check, not a
  generalization estimate.

Effective configuration:

| Item | Value |
|---|---|
| `VARIANT` | `CUSTOM` |
| `w_top` | `0.25` |
| `w_mid` | `0.75` |
| `V8` | `MASS` |
| `RR8_ALPHA` | `1.0` |
| `POP_W`, `SPEC_W`, `NP_W` | `0.12`, `0.12`, `0.12` |
| mass center / free / full | `-1.5`, `3.0`, `8.0` ppm |
| mass penalty | `0.15` |
| mass leader offset / library gate | `5.0` ppm / `0.9` |
| external library `TAU` / `K_PEAKS` / `LIB_TAU` | `0.80` / `4` / `0.90` |
| public joint weight | not present |
| `c3ch` or fragment-vocabulary channel | not present |

The notebook already contains:

- a timsTOF mass prior on ranks 2-25;
- a guarded rank-1 mass replacement searching ranks 2-3;
- external-library rank-1 promotion;
- the public v80 neural scorer;
- no GLACIER or ICEBERG attachment.

Late code-identical copy:

<https://www.kaggle.com/code/ozertuu/casmi26-from-peaks-to-structures>

- Version `109`, last run `2026-11-12T00:35:19Z`.
- Full SHA-256:
  `f05099d8756a69335270ba2b4ab904b1568d2d0c1ce8a83c18715924a8c4e94c`.
- Its code cells are the same 0.487 recipe. It is not independent evidence.

## 4. Late public sweep

The newest/highest public notebooks and datasets were checked through the
Kaggle CLI and by pulling notebook source. Forks with identical code were
compared by notebook hash or cell content.

### 4.1 Late assets worth recording

| Asset, owner, ref, version/time | URL | Code and runnable state | License | Exact input and leak status | Role, runtime, memory | Local validation |
|---|---|---|---|---|---|---|
| `alexchilton/casmi26-lb-0-487-peaks-to-structures-scorer`; last run `2026-11-10T10:01:53Z` | <https://www.kaggle.com/code/alexchilton/casmi26-lb-0-487-peaks-to-structures-scorer> | Public notebook, T4, internet off, runnable; full SHA `380e2c820c2a47cfad268b75cdd0dfc564350b599b9b052a1915d292987113c5` | Public notebook Apache-2.0; upstream assets retain their terms | Competition train/test; attached v4g assets, MassBank harmonized library, extlib, v80 scorer; no test labels | Pipeline plus reranker; full scoring rerun takes hours; no measured 8 GiB VRAM result | Current baseline; offline evaluators below |
| `avazaku/casmi26-evidence-lab`; version `9`, last run `2026-11-11T08:54:32Z` | <https://www.kaggle.com/code/avazaku/casmi26-evidence-lab> | Public notebook, T4, internet off, runnable; full SHA `16a7b8dec3174d3ac454659a8792e47c369542158b265a8a7a213d1d3ba3d641` | Audit code declares Apache-2.0; upstream mixed | Competition train/test plus private MassSpecGym references for rank-2 rescue; no test labels, but strict gate fails on MassSpecGym | Pipeline plus neural scorer and reference reranker; no exact runtime/VRAM | Component diagnostic only; not a full-pipeline score |
| `ozertuu/casmi26-from-peaks-to-structures`; version `109`, last run `2026-11-12T00:35:19Z` | <https://www.kaggle.com/code/ozertuu/casmi26-from-peaks-to-structures> | Public notebook, T4, runnable; full SHA `f05099d8756a69335270ba2b4ab904b1568d2d0c1ce8a83c18715924a8c4e94c` | Apache-2.0 notebook; upstream mixed | Same 0.487 lineage; no test labels | Pipeline; no distinct runtime measurement | Code-identical to 0.487; not independent |
| `ozertuu/0-500-casmi26-dual-neural-physical-isomer`; version `21`, last run `2026-11-11T16:36:43Z` | <https://www.kaggle.com/code/ozertuu/0-500-casmi26-dual-neural-physical-isomer> | Public notebook, T4, runnable; full SHA `ab8126d11c8332c92042adc1d8b4a9762e83bd016773f375458620668c5583e2` | Apache-2.0 notebook; upstream mixed | Competition train/test plus v4g and extlib; no test labels | Pipeline with `V8=BOTH`, `RR8_ALPHA=0.20`; no independent runtime/VRAM | Title claim `0.500+`; no independent score or ablation, **UNCERTAIN** |
| `harshitkmr/casmi-ours-neural`; version `2`, last run `2026-11-11T15:42:55Z` | <https://www.kaggle.com/code/harshitkmr/casmi-ours-neural> | Public notebook, T4, internet off, runnable; full SHA `7fed17aa4866adf4c61dcc4f68241a05cf25a71487d2652cdabf9b559978d05b` | Apache-2.0 kit code; competition data terms | Competition `train.parquet` only for the new scorers; exact train SHA `9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98`; no external/test/pseudo labels | Reranker integration; exact artifacts below | No independent CASMI score; local CPU smoke only |
| `harshitkmr/casmi-ours-scorers-b`; version `3`, updated `2026-11-11T15:41:30Z` | <https://www.kaggle.com/datasets/harshitkmr/casmi-ours-scorers-b> | Public code, checkpoints, configs, training script; runnable | Apache-2.0 | Competition `train.parquet` only; `2,430,327` spectra / `273,833` identities; no external data, test data, pseudo labels, or third-party weights | `b160w` 5,892,896 params, 22.48 MiB fp32; `b80s` 2,963,840 params, 11.31 MiB fp32; training `6,405 s` + `1,361 s` on T4; prep `9,926 s` | Exact checkpoint hashes below; no CASMI score |
| `xiangqizhang/casmi26-isdb-astra`; version `1`, updated `2026-11-10T15:48:06Z` | <https://www.kaggle.com/datasets/xiangqizhang/casmi26-isdb-astra> | Public data and shipped code; runnable | CC BY 4.0 | Zenodo `14887271`, CFM-ID 4.4.7 predicted positive/negative spectra; `298,084` spectra / `150,455` structures; test spectra plus base submission; no test labels; shipped code does not exclude evaluation keys | Predicted-spectrum candidate/reranker index; `318-472 s` for 248 queries and `29 s` for 31 proxy queries; CPU/memory bound | Rejected by measured Class-2 and Class-3 results below |
| `markbarney/casmi26-massbank-open-202611`; updated `2026-11-10T06:53:22Z` | <https://www.kaggle.com/datasets/markbarney/casmi26-massbank-open-202611> | Public data; not a model | CC BY 4.0 dataset-level; per-record CC0 or CC BY | Official MassBank 2026.11, CASMI identifiers excluded; 12,842,886 bytes; dataset SHA `5b7f168cb4ef4162cf6ec7bb8884f4b8d9dcbbac5c28fd6d2b6bc29f0e16a06f`; no test labels | Reference/candidate coverage only; no measured independent gain | Candidate coverage audit, not a shortlist result |
| `wkdbskwsm/casmi26-train-coconut-analog-assets-001`; updated `2026-11-10T13:59:49Z` | <https://www.kaggle.com/datasets/wkdbskwsm/casmi26-train-coconut-analog-assets-001> | Public data and Python modules; runnable | `other`; competition train terms plus COCONUT CC0 | Competition train and COCONUT November 2026; no NIST or non-commercial third-party model assets claimed; no test labels | Candidate/reference analog source; no model runtime | Current pipeline already uses analog propagation; no controlled independent gain |
| `youyouwou/casmi26-v9np-bundle`; updated `2026-11-11T00:18:48Z` | <https://www.kaggle.com/datasets/youyouwou/casmi26-v9np-bundle> | Public model bundle and config; full training code not verified | CC0 metadata; competition data terms | Competition `train.parquet` only in the data audit, but initialized from `bgunshui/casmi26-scorer-v8-model/final_model.pt`; no hidden test read; initialization provenance unresolved | Reranker bundle; prep `1,137.6 s`, 14 fine-tune epochs, width `384`, 12 heads, 4 layers; VRAM unmeasured | **UNCERTAIN**; do not recommend without checkpoint provenance |
| `stardjyeah/casmi26-forward-gnn`; updated `2026-11-11T14:02:55Z` | <https://www.kaggle.com/datasets/stardjyeah/casmi26-forward-gnn> | Checkpoint plus README only; no featurizer, inference, or training code | CC0 | Competition `train.parquet` only claimed; 275,575 structures, one richest spectrum each; no hidden test | Forward spectrum GNN; 23,853,652-byte checkpoint; runtime/VRAM unmeasured | **UNCERTAIN**; cannot reproduce the feature contract |
| `stardjyeah/casmi26-ltr-ranker9`; updated `2026-11-11T18:19:02Z` | <https://www.kaggle.com/datasets/stardjyeah/casmi26-ltr-ranker9> | 19,857-byte checkpoint only; no feature builder, training code, or split | CC0 | Unknown | Reranker only; runtime/VRAM unmeasured | **UNCERTAIN**; do not recommend |
| `miaoyu/pmd-fpnet-casmi26`; updated `2026-11-10T07:48:12Z` | <https://www.kaggle.com/datasets/miaoyu/pmd-fpnet-casmi26> | 407,273,990-byte code/checkpoint bundle; empty description | CC0 | Training provenance not stated | Reranker/candidate scorer; runtime/VRAM unmeasured | **UNCERTAIN**; no reproducible training contract |
| `agentili/casmi26-fr-reranker-blend`; updated `2026-11-11T19:12:32Z` | <https://www.kaggle.com/datasets/agentili/casmi26-fr-reranker-blend> | Public files but missing provenance and hardcoded paths | `other` | Unknown | Reranker blend; runtime/VRAM unmeasured | **UNCERTAIN**; not runnable as a clean experiment |
| `studyexchange/enveda-casmi26-s46-iceberg-assets`; updated `2026-11-10T04:39:19Z` | <https://www.kaggle.com/datasets/studyexchange/enveda-casmi26-s46-iceberg-assets> | Public code and checkpoints; runnable | Unknown dataset license; upstream MIT notices | Explicit MassSpecGym `msg_all` ICEBERG 2.1 checkpoints | Forward spectrum simulator; not a generator/ranker for this task | **Excluded by strict NIST gate** |
| `cosmorin/muse-guard-enveda-20261112-scorer-v80-selftrain`; last run `2026-11-12T00:13:40Z` | <https://www.kaggle.com/code/cosmorin/muse-guard-enveda-20261112-scorer-v80-selftrain> | Public/runnable T4 script | Public notebook terms; Saner kit code | Competition `train.parquet` only, no external data or pseudo labels | Self-training scorer/reranker; no independent score or ablation | Clean watch item, not a shortlist experiment |

### 4.2 Code fingerprints and claim checks

`harshitkmr/casmi-ours-scorers-b` exact checkpoint fingerprints:

```text
b160w/final_model.pt  724ef22c0844d48d035c71642f1b34a19a4f242f6c4f6d42cd064019f54c3c45
b80s/final_model.pt   9a38c95ae15951a24fdb39dae013e9a3f0bb1f58e5a24f1a75c1e3a8817fad87
```

`b160w` config: seed `104`, width `288`, 6 heads, 4 layers, embedding
`192`, 99 refit epochs. `b80s` config: seed `105`, width `192`, 6 heads,
3 layers, embedding `192`, 80 refit epochs. Both use Morgan 2048-bit
fingerprints, 96 peaks, temperature `0.1`, and FP score weight `2.0`.

`harshitkmr/casmi-ours-scorers-b` does not publish a CASMI score. The
`0.725` diagnostic MRR on the kit's artificial candidate sets is a training
diagnostic, not a CASMI leaderboard result.

Local validation routing:

- Current 0.487: reproduce the existing notebook and isolate one post-processing
  layer at a time.
- `avazaku`: reproduce only the component diagnostic; do not use the
  MassSpecGym rescue branch.
- `ozertuu/0-500`: require an independent submission score and a single-factor
  ablation before treating the title claim as evidence.
- `harshitkmr`: run the proposed rank-2-25 tail evaluator in section 5.4.
- ISDB Astra: retain only as a rejected negative control.
- MassBank open: run a key-disjoint candidate-coverage audit, not a model
  benchmark.

`avazaku/casmi26-evidence-lab` exact measured diagnostic:

| Check | Result |
|---|---:|
| 991 identities, artificial 256-candidate lists, v80 component | MRR `0.660390 -> 0.663719` |
| Equal public/v80 joint blend | MRR `0.619594 -> 0.622716` |
| v80 versus equal blend | delta `+0.041003`, 95% CI `[+0.027405, +0.054794]`, 253 wins, 118 losses |

This is a component diagnostic, not full-pipeline evidence. The rank-2 rescue
uses private MassSpecGym references and `PUBLIC_JOINT_WEIGHT=0.0`. It is
**UNCERTAIN/excluded** under the strict gate. Do not use its `0.0` setting as a
shortlist item unless the exact candidate feature arrays can be materialized
without MassSpecGym.

`ozertuu/0-500-casmi26-dual-neural-physical-isomer` has a title claim, not a
measured submission result. The code sets `V8='BOTH'` and
`RR8_ALPHA=0.20`, but no independent score, ablation, or exact artifact
version was found. Byte-identical forks such as
`jayachandiran2605/casmi26-fork-dual-neural-0-500-baseline` and
`xiangqizhang/casmi26-oz500` are copies, not independent evidence.

`lucifer19/ionwraith-v11-evidence-guided-molecule-id` is the same 0.487
lineage with a different presentation. Its full SHA is
`8e575a7589b99b8e74022887370f85ef573b8cc165d0be72c972419d848b9f79`.
It does not provide a new measured mechanism.

`zz3t3rn41/casmi26-peaks-to-structures-v2` version 49, last run
`2026-11-11T11:47:48Z`, full SHA
`d5afb797383731d5a308a888cd2d2b5835e3a2b564235e4a9f33f2445599ef92`,
is a fork with extra inputs and no distinct reproducible gain.

`dbvzsbsbs/casmi26-blend-relay` only copies the first attached
`submission.csv` to `/kaggle/working/submission.csv`. It is not a research
asset and has no candidate generation or reranking logic.

`chr1snv/massspectosmiles` is a public de novo tutorial fork. It has internet
enabled, no public score, and is the generic spectrum-to-SMILES path already
rejected by the measured dead ends. Do not repeat it.

Most `bill123987/v589-*`, `rogersjohnson/*`, `liuzewen123/casmi26-*`, and
`k3rn3l/*` notebooks are parameter sweeps, placebos, or forks of the same
lineage. They do not contain a new measured mechanism.

## 5. Measured positives

### 5.1 Class 3: stable top-5 msBuddy formula partition

Model card:

<https://huggingface.co/computational-metabolomics/msbuddy>

- Repository SHA: `1b693fa401db2cef2b4cc79863ebca8051fcf164`.
- Last modified: `2026-11-10T11:08:00Z`.
- License: Apache-2.0.
- Exact package: `db0.2.4-ml0.3.0`.
- Role: formula ranking only, not a structure generator or reranker.
- Uses precursor m/z and declared adduct; the evaluator never reads
  `neutral_mass`.

Rule:

1. Keep all 25 candidates.
2. Put candidates whose formula is in the top-5 msBuddy formula list first.
3. Preserve the original order inside the matching and nonmatching groups.
4. Never hard filter.

31-case Class-3 proxy:

| Rule | Recall@25 | Top-1 | MRR@25 |
|---|---:|---:|---:|
| Baseline | `5/31` | `1/31` | `0.0579426233` |
| Stable top-5 formula partition | `5/31` | `2/31` | `0.0997067449` |

Paired MRR delta `+0.0417641216`, 95% CI
`[+0.0012347585, +0.0984225169]`; 4 better, 0 worse, 27 tied.

External checks:

| Split | Baseline MRR | Top-5 MRR |
|---|---:|---:|
| MassBank split A | `0.1112165` | `0.1112165` |
| MassBank split B | `0.1030134` | `0.1030134` |
| timsTOF seed 0 generated | `0.0773708` | `0.0773708` |
| timsTOF seed 1 generated | `0.0405878` | `0.0405878` |

Exact artifacts:

```text
artifacts/c3export_out/frozen_candidate_evidence.parquet
  21bb5f70aa49727622a957f60a17fd14bbe7b7d4e5f392b0c3d8fc39e470f2cc
artifacts/class3_proxy.parquet
  ca752ff82e1bc2b8dbb090f2d012513ea6c87295ecf995a15a957197476a3013
artifacts/msbuddy_formula/proxy_5ppm_halogen/per_query.csv
  5bda873c2c542bc3cf8b73ab572f592419c17c5154c59b3f37fdc2abc815f342
artifacts/formula_filtered_rig/proxy_partition/summary.json
  684992542ca1f7845c124e2012fb193daf4b3bfd7b94b68519f0e619753793fb
```

Runtime of the local evaluator: `2.33 s`. No GPU or significant VRAM.

This is the strongest clean, cheap experiment in this report. Its weakness is
the small 31-case proxy and the fact that it only changes ordering, not
candidate coverage.

### 5.2 Class 2: source-count mass prior

The clean measurement uses only the base order and the engine-2 membership
columns. It does not use `glacier_score`, `pref`, `tail`, or `overflow`.

Rule:

- Candidate set unchanged.
- Search ranks 2 and 3.
- Center `-1.5 ppm`.
- Free band `+/-3 ppm`.
- Leader offset `5 ppm`.
- Require support from at least two source lists.
- Honest source lists: `base` and `engine2`.
- Library gate `<0.9`.

248 MassBank Class-2 queries:

| Rule | MRR@25 | Coverage | Top-1 |
|---|---:|---:|---:|
| Base order | `0.4509199593` | `180/248` | `0.3427419355` |
| Base + engine2 source count | `0.4610006045` | `180/248` | `0.3588709677` |

Paired delta `+0.0100806452`, 95% CI
`[+0.0020161290, +0.0208333333]`; 4 better, 0 worse, 244 tied, 18 leader
moves, 0 truth-rank losses.

400-query timsTOF holdout:

| Rule | MRR@25 | Coverage | Top-1 |
|---|---:|---:|---:|
| Base order | `0.8052113095` | `400/400` | `0.6675` |
| Base + engine2 source count | `0.8052113095` | `400/400` | `0.6675` |

Paired delta `0.0`, 2 leader moves, 0 truth-rank losses.

If `pc` is added to the honest source count, the MassBank result is
`0.4589844755` (`+0.0080645161`, 95% CI
`[0.0, +0.0188172043]`) and the holdout remains unchanged. The two-source
`base+engine2` rule is stronger.

This is not a pure tail intervention. It is a guarded leader correction. The
current 0.487 notebook already has a mass rank-1 rule with `leader-off=5`,
searches ranks 2-3, and has no source-count gate. The proposed change is the
source-count gate, not the existence of a mass prior.

The candidate-row tables used for the pre-gate numbers do not contain
`library_max`. The real gate was therefore replayed from the local
`artifacts/baseonly_out/work` entropy-library cache with the same two-source
rule:

- `3/248` queries have `library_max >= 0.9`;
- the four beneficial queries (`c2p017`, `c2p034`, `c2p051`, `c2p177`) have
  gate values `0.00812`, `0.0`, `3.91e-9`, and `0.32761`;
- all four moves survive the gate, so the gated paired delta remains
  `+0.0100806452`, 95% CI `[+0.0020161290, +0.0208333333]`;
- candidate arrays remain unchanged and the gated report records `0`
  truth-rank losses.

The artifact is
`artifacts/c2_honest_mass_prior_gate/report.json`. The gate is not optional in
runtime; missing library evidence must leave the list unchanged.

Leakage warning:

The six-source count includes `pref`, `tail`, and `overflow`. A tail-only
stable partition using that count gives MassBank MRR `0.4710190`
(`+0.0200991`, 95% CI `[+0.0134025, +0.0275638]`) but the timsTOF holdout
collapses to `0.6973238` (`-0.1078875`). The reason is that `pref` is
near-oracle on the holdout. This is a rejected leakage trap, not a candidate.

Contaminated GLACIER surface:

The earlier source-supported rule on the tail-safe GLACIER order measured
`0.4775049 -> 0.4956501` (`+0.0181452`, 95% CI
`[+0.0080645, +0.0302419]`). This is not clean under the strict gate because
the Kaggle GLACIER package is explicitly a MassSpecGym checkpoint:

<https://www.kaggle.com/datasets/ahmedberatozer/casmi26-glacier>

Its metadata says: `GLACIER (ms-pred, MassSpecGym checkpoint, MIT)`. The
upstream `ms-pred` README also offers MassSpecGym-trained GLACIER weights.
Therefore this measurement is useful only as evidence that mass/source
evidence can help; it must not be used for a submission recommendation.

### 5.3 Class 3: DreaMS base plus adapted-embedding RRF

Public encoder:

<https://huggingface.co/roman-bushuiev/DreaMS>

- Repository SHA: `c81a62766b10dd1d39fcda3edec5ef88623e5f6b`.
- License: MIT.
- Exact base TorchScript file:
  `DreaMS_embedding_model_torchscript.pt`, 468,475,544 bytes, SHA-256
  `df69866990b194b27d5497e440f87f6ceca568ee512e7c22cb1f278721376f0c`.
- Alternative released base checkpoint:
  `embedding_model.ckpt`, 1,241,290,418 bytes, SHA-256
  `630ba2e5fd0d2ac288fe32772ed73f9bc7d0f4c45759490cc856a96087dd12f4`.
- The separate `embedding_model_massspecgym.ckpt` file is not the base
  checkpoint and must not be used.
- The official paper describes pretraining on GeMS, unannotated experimental
  spectra from MassIVE/GNPS. NIST20 appears for comparison and Atlas nodes,
  not as the base pretraining corpus in the paper. This is a better
  source-level story than MassSpecGym, but it is not a record-level NIST-free
  manifest. The strict gate remains conditional.

The local adapter report records the embedding arrays but not the encoder
filename that produced them. This is a reproducibility gap. A rerun must pin
either the TorchScript file or `embedding_model.ckpt` above and record the
hash; using the MassSpecGym file is a hard reject.

Local adapter:

```text
artifacts/dreams_adapter_120k_v1/best.pt
  19efac84e4d67655a2a9a4d0a5d36a581a9962484d8c914a61a9c79edd6fd19d
artifacts/dreams_adapter_seed2_excl_v1/best.pt
  f38a7b8f5caa4d5a284c3851b60021a8c24095f800e2f23e30c26a2c1c40afd4
```

Exact adapter input:

- `/workspace/gen_train_combined_50k_v5.parquet`;
- matching DreaMS embeddings;
- 498,562 spectra / 270,028 keys;
- 508 evaluation query keys excluded before splitting;
- train/validation/gallery are key-disjoint;
- no test labels.

Adapter training:

- 12 epochs, batch `512`, hidden `256`;
- about `147.2 s` on the remote RTX 3060;
- peak VRAM `0.048 GiB`;
- checkpoint selected by key-disjoint retrieval, not validation loss.

RRF report:

| Split | Base coverage | RRF coverage | Base MRR | RRF MRR |
|---|---:|---:|---:|---:|
| seed 0 | `26/192` | `31/192` | `0.077371` | `0.089497` |
| seed 1 | `12/192` | `13/192` | `0.040588` | `0.041505` |
| seed 2 | `18/192` | `21/192` | `0.053778` | `0.061287` |

Aggregate over 543 unique keys and 576 appearances:

- MRR `0.0591387 -> 0.0660837`;
- paired delta `+0.0069449`, 95% CI `[+0.0032626, +0.0113700]`;
- 18 keys better, 1 worse;
- coverage improves by 9 query appearances.

Important exclusions:

- Use `generated_top25`, not `mixed_union`. `mixed_union` regresses on seed 0
  and seed 1:
  - seed 0: `0.073591` versus base `0.077371`;
  - seed 1: `0.037688` versus base `0.040588`.
- The Class-3 proxy is still `0/31` exact coverage. This is a timsTOF
  candidate-retrieval result, not a hidden Class-3 result.
- `scripts/build_c3_channel_variant.py` inserts an unadapted Engine channel at
  rank 3. It does not implement the measured RRF and must not be used as-is.

Exact evaluator:

```bash
.venv/bin/python scripts/eval_c3_dreams_ensemble.py \
  --pair seed0 artifacts/timstof_fragment_editing_spectral025_pool256.json \
    artifacts/timstof_fragment_editing_adapter_seed0.json \
  --pair seed1 artifacts/timstof_fragment_editing_seed1_spectral025_pool256.json \
    artifacts/timstof_fragment_editing_adapter_seed1.json \
  --pair seed2 artifacts/timstof_fragment_editing_allgallery_dreams_seed2.json \
    artifacts/timstof_fragment_editing_allgallery_adapter_seed2.json \
  --out /var/tmp/casmi-research-2026-11-12/c3-dreams-ensemble-verify.json \
  --base-weight 0.5 --rank-constant 2 --n-boot 50000
```

Runtime: `4.27 s` for the evaluator. The encoder and candidate-generation
runtime is not measured end-to-end; keep the 8 GiB process cap and measure it
before integration.

### 5.4 Class 2: clean b160w/b80s tail reranker

This is a proposed experiment, not a measured gain. The exact artifacts are
clean and runnable.

Exact model files:

```text
b160w/final_model.pt  724ef22c0844d48d035c71642f1b34a19a4f242f6c4f6d42cd064019f54c3c45
b80s/final_model.pt   9a38c95ae15951a24fdb39dae013e9a3f0bb1f58e5a24f1a75c1e3a8817fad87
```

Local CPU smoke, using the 31-class proxy only to test loading and candidate
scoring:

| Model | Queries | Candidates | Time | Peak RSS |
|---|---:|---:|---:|---:|
| `b160w` | 31 | 775 | `43.4 s` | `450,268 KB` |
| `b80s` | 31 | 775 | `44.0 s` | `429,592 KB` |

The full 248-query / 15,695-candidate Class-2 inference has not been measured.
The 5.9M and 3.0M parameter models are small enough that an 8 GiB cap is
plausible, but it must be measured rather than assumed.

The clean evaluator was implemented and the tail ensemble was measured after
the research cutoff:

| Domain | Base MRR@25 | b160w + b80s tail MRR@25 | Paired delta | 95% CI |
|---|---:|---:|---:|---|
| MassBank Class-2, 248 queries | `0.450920` | `0.408232` | `-0.042688` | `[-0.060339, -0.025544]` |

Rank 1 and the candidate set were preserved exactly. The result rejects the
proposed tail ensemble for submission use; do not infer success from the
artificial diagnostic MRR `0.725`. The evaluator is
`scripts/eval_c2_scorer_b_tail.py`, with the report at
`artifacts/c2_scorer_b_tail_validation/report.json`. Peak CPU RSS on the full
run was about `0.80 GiB`; the GPU smoke allocated roughly `0.20 GiB` of VRAM
while the other owner process occupied the rest of the 12 GiB RTX 3060.

The proposed rule is:

- keep rank 1 fixed;
- score ranks 2-25 with each scorer;
- z-normalize each scorer within the molecule;
- average the two z-scores;
- rerank only ranks 2-25;
- never add or remove a candidate;
- fall back to the original list on any error.

No existing script implements this exact contract. The required script is:

```text
scripts/eval_c2_scorer_b_tail.py
```

Required inputs:

```text
--candidate-rows artifacts/c2_ltr_ranker/candidate_rows.parquet
--holdout-rows artifacts/c2_ltr_transfer_smoke/holdout_candidate_rows.parquet
--queries artifacts/validation_external.parquet
--holdout-queries holdout/query_keys.csv
--b160w /path/to/casmi-ours-scorers-b/b160w/final_model.pt
--b80s /path/to/casmi-ours-scorers-b/b80s/final_model.pt
--b160w-config /path/to/casmi-ours-scorers-b/b160w/config_used.json
--b80s-config /path/to/casmi-ours-scorers-b/b80s/config_used.json
--out /var/tmp/casmi-research-2026-11-12/c2-scorer-b-tail
```

Required assertions:

- every row key and candidate array is identical before and after;
- rank 1 is byte-identical to the control;
- each list has 1-25 unique, parseable candidates;
- no test or holdout key enters training;
- the exact checkpoint hashes above match;
- paired bootstrap is by molecule, not by candidate.

## 6. ISDB Astra rejection

Dataset:

<https://www.kaggle.com/datasets/xiangqizhang/casmi26-isdb-astra>

Source: Zenodo `14887271`, CFM-ID 4.4.7 predicted positive/negative spectra.

- Version `1`, updated `2026-11-10T15:48:06Z`.
- Size: `205,145,563` bytes.
- License: CC BY 4.0.
- `298,084` spectra and `150,455` structures.
- Role: predicted-spectrum reranker/candidate source, not a generator.
- Exact input: test spectra plus base submission; no test labels.
- Shipped code does not exclude evaluation keys, so leakage must be audited
  before any reuse.

Measured Class-2 domain:

| Metric | Value |
|---|---:|
| Base MRR | `0.4885936246` |
| Base coverage | `183/248` |
| Base top-1 | `90/248` |

All tested variants lost. The best-looking `full/.30` variant had paired delta
`-0.0114878`, 95% CI `[-0.016855, -0.006809]`, with `new_hits=0` for every
variant.

Class-3 proxy:

| Metric | Value |
|---|---:|
| Base coverage | `5/31` |
| Base top-1 | `1/31` |
| Base MRR | `0.0633189674` |
| Exact new hits | `0` |

The only neutral settings were `.50` and `.70`, which add no coverage. Runtime
was about `318-472 s` for 248 queries and `29 s` for 31 proxy queries, CPU and
memory bound. **Reject.**

## 7. Uncertain, excluded, and dead ends

### 7.1 Excluded by provenance or reproducibility

- `studyexchange/enveda-casmi26-s46-iceberg-assets`: MassSpecGym
  `msg_all` ICEBERG checkpoint. Strict gate fail.
- `ahmedberatozer/casmi26-glacier`: MassSpecGym GLACIER checkpoint. Strict
  gate fail.
- `avazaku/casmi26-evidence-lab`: private MassSpecGym reference rescue. Strict
  gate fail for the rescue branch; component diagnostic only.
- `youyouwou/casmi26-v9np-bundle`: competition train only in its audit, but
  initialized from an unverified third-party v8 checkpoint. Strict provenance
  unresolved.
- `stardjyeah/casmi26-forward-gnn`: checkpoint and README only. No exact
  featurizer, inference, or training code.
- `stardjyeah/casmi26-ltr-ranker9`: checkpoint only. No feature builder,
  training code, or split.
- `miaoyu/pmd-fpnet-casmi26`: 407 MB code/checkpoint bundle with no training
  provenance.
- `agentili/casmi26-fr-reranker-blend`: missing provenance and hardcoded
  paths.

### 7.2 Claim-only or copy-only late assets

- `ozertuu/0-500-casmi26-dual-neural-physical-isomer`: `0.500+` title, no
  independent score. **UNCERTAIN**.
- `jayachandiran2605/casmi26-fork-dual-neural-0-500-baseline` and
  `xiangqizhang/casmi26-oz500`: byte-identical forks of the title-claim
  notebook. Not independent evidence.
- `ozertuu/casmi26-from-peaks-to-structures` v109: code-identical to the
  0.487 recipe. Not independent evidence.
- `dbvzsbsbs/casmi26-blend-relay`: copies an attached submission file. Not a
  method.
- `cosmorin/muse-guard-enveda-20261112-scorer-v80-selftrain`: clean
  competition-train-only self-training script, but no independent score or
  ablation. Watch item only.

### 7.3 Existing measured dead ends

Do not repeat these as new experiments:

- MARLIN: `0/31` exact proxy hits; the adapted fingerprint head improved
  Tanimoto but still produced no exact hits.
- External 18M candidate pool: tiny Class-2 tail gain, rejected.
- Generic spectrum-to-SMILES generators: no reproducible positive transfer.
- Structure-only libraries: no candidate-generation or reranking gain.
- The six-source tail partition: strong MassBank number, catastrophic
  timsTOF transfer, leaky `pref` feature.
- The GLACIER-based Class-2 gain: contaminated by the MassSpecGym checkpoint.
- ISDB Astra: zero new exact hits and negative Class-2 transfer.

## 8. Ranked shortlist

No experiment below authorizes a submit command. All gates are offline gates.
The submission budget remains 5/day and was not consumed.

### 1. Class-3 DreaMS base plus adapted RRF candidate channel

**Type:** candidate generation/retrieval.

**Why first:** it is the only measured Class-3 candidate-generation experiment
with a paired gain, and it improves coverage rather than only reordering the
existing list.

**Exact evaluator:**

```bash
.venv/bin/python scripts/eval_c3_dreams_ensemble.py \
  --pair seed0 artifacts/timstof_fragment_editing_spectral025_pool256.json \
    artifacts/timstof_fragment_editing_adapter_seed0.json \
  --pair seed1 artifacts/timstof_fragment_editing_seed1_spectral025_pool256.json \
    artifacts/timstof_fragment_editing_adapter_seed1.json \
  --pair seed2 artifacts/timstof_fragment_editing_allgallery_dreams_seed2.json \
    artifacts/timstof_fragment_editing_allgallery_adapter_seed2.json \
  --out /var/tmp/casmi-research-2026-11-12/c3-dreams-ensemble-gate.json \
  --base-weight 0.5 --rank-constant 2 --n-boot 50000
```

**Required script change:** create a channel artifact keyed by `molecule_id`
that contains exactly the RRF top-25 generated candidates. Do not use
`scripts/build_c3_channel_variant.py` as-is. The new artifact must carry:

```text
molecule_id, rank, smiles, source, rrf_score, base_rank, adapted_rank
```

and must assert:

- each molecule has at most 25 unique candidates;
- rank 1 is not changed by a separate rank-1 overlay;
- `mixed_union` is absent;
- no candidate is outside the 10 ppm mass window;
- the base encoder hash is
  `df69866990b194b27d5497e440f87f6ceca568ee512e7c22cb1f278721376f0c`;
- the adapter hash is
  `19efac84e4d67655a2a9a4d0a5d36a581a9962484d8c914a61a9c79edd6fd19d`.

**Accept gate:**

- Same 25-slot contract.
- Aggregate paired MRR delta `>= +0.005`.
- Bootstrap 95% CI lower bound `> 0`.
- Coverage improves on the three seed splits.
- No seed loses more than one key.
- Class-3 proxy is not degraded.
- Runtime `< 1,500 s` and peak RSS/VRAM `< 8 GiB`.
- DreaMS base and adapter provenance is audited and NIST-free at the record
  level.

**Reject gate:**

- No new exact truth hits.
- `mixed_union` is used or regresses on two seeds.
- Any base/adapter hash differs.
- Provenance is unresolved.
- The channel changes more than the intended candidate-generation surface.

### 2. Class-3 stable top-5 msBuddy formula partition

**Type:** reranker, candidate set unchanged.

**Exact evaluator:**

```bash
.venv/bin/python scripts/eval_formula_filtered_rig.py \
  --evidence artifacts/c3export_out/frozen_candidate_evidence.parquet \
  --queries artifacts/class3_proxy.parquet \
  --per-query artifacts/msbuddy_formula/proxy_5ppm_halogen/per_query.csv \
  --out /var/tmp/casmi-research-2026-11-12/formula-partition-gate \
  --top-k 5 --mode stable_partition
```

**Required script change:** none for the offline evaluator. For the final
pipeline, add a stable partition step after the existing candidate order and
before submission serialization. The step must keep all candidates and must
not use formula labels.

**Accept gate:**

- No Recall@25 loss on MassBank A/B or timsTOF seed 0/1.
- Proxy paired MRR delta `>= +0.02`.
- Bootstrap 95% CI lower bound `> 0`.
- No hard filtering.
- Exact msBuddy package `db0.2.4-ml0.3.0` and the per-query hash
  `5bda873c2c542bc3cf8b73ab572f592419c17c5154c59b3f37fdc2abc815f342`.

**Reject gate:**

- Any split loses recall.
- CI includes zero.
- The candidate order cannot be reproduced from the exact msBuddy artifact.
- A candidate is removed or duplicated.

### 3. Class-2 honest source-count mass prior

**Type:** guarded leader correction; candidate set unchanged.

**Required script change in `scripts/eval_mass_rank_prior.py`:**

Replace the six-source `n_sources` column with an explicit honest count before
the evaluator reads it:

```python
HONEST_SOURCE_COLUMNS = ("rank_base", "rank_eng")
frame["n_sources"] = (
    frame.loc[:, HONEST_SOURCE_COLUMNS]
    .fillna(0)
    .gt(0)
    .sum(axis=1)
)
```

Do not include `rank_pref`, `rank_tail`, `rank_overflow`, `rrf_score`, or any
GLACIER column.

**Pre-gate reproduction commands (these do not include `library_max`):**

```bash
.venv/bin/python scripts/eval_mass_rank_prior.py \
  --table artifacts/c2_ltr_ranker/candidate_rows.parquet \
  --out /var/tmp/casmi-research-2026-11-12/c2-honest-mass-pre-gate \
  --search-ranks 3 --min-sources 2 --leader-off 5 --free 3

.venv/bin/python scripts/eval_mass_rank_prior.py \
  --table artifacts/c2_ltr_transfer_smoke/holdout_candidate_rows.parquet \
  --out /var/tmp/casmi-research-2026-11-12/c2-honest-mass-holdout \
  --search-ranks 3 --min-sources 2 --leader-off 5 --free 3
```

**End-to-end integration change:** in the Class-2 overlay, compute source
support from `base` and `engine2` only, preserve the existing
`library_max < 0.9` gate, preserve the candidate array, and record the
source count and leader move in the audit. The standalone runtime is
`kaggle/overlays/class2_honest_mass_prior.py`; the builder is
`scripts/build_class2_honest_variant.py`, producing
`kaggle/fork-c2honest-487`.

**Measured result:** the gated artifact is
`artifacts/c2_honest_mass_prior_gate/report.json` and
`artifacts/c2_honest_mass_prior_gate/audit.json`. It reproduces MRR
`0.4509199593 -> 0.4610006045`, paired delta
`+0.0100806452`, `4` better / `0` worse / `244` tied, `18` leader moves, and
`0` truth-rank losses.

Kaggle smoke v1 completed for `kaggle/fork-c2honest-487`; the log shows
`CLASS2_HONEST_MASS`, `candidate_set_unchanged=true`, no exception, and
`GLACIER` scoring 355 candidates. The visible audit has 12 `library_gate` rows
and 388 `too_short` placeholders, so it confirms fail-safe integration but does
not exercise a leader move. Submission ref `58265197` was sent after the smoke
run; it is `PENDING` and has no score yet.

**Accept gate:**

- Candidate arrays unchanged.
- Rank-1-frozen control does not regress.
- MassBank paired delta `>= +0.008`.
- Bootstrap 95% CI lower bound `> 0`.
- timsTOF holdout has zero truth-rank losses.
- Library gate and neutral-mass provenance reproduce.
- No `pref`, `tail`, `overflow`, or GLACIER feature is used.

**Reject gate:**

- Any truth-rank loss on the holdout.
- CI includes zero.
- Source count includes a leaky source.
- Candidate arrays or list lengths change.
- The current 0.487 notebook's mass rule cannot be isolated from the new gate.

### 4. Clean `b160w` plus `b80s` tail ensemble

**Type:** reranker only, ranks 2-25.

**Required new script:**

```text
scripts/eval_c2_scorer_b_tail.py
```

Use the inputs and assertions listed in section 5.4. The exact invocation is:

```bash
.venv/bin/python scripts/eval_c2_scorer_b_tail.py \
  --candidate-rows artifacts/c2_ltr_ranker/candidate_rows.parquet \
  --holdout-rows artifacts/c2_ltr_transfer_smoke/holdout_candidate_rows.parquet \
  --queries artifacts/validation_external.parquet \
  --holdout-queries holdout/query_keys.csv \
  --b160w /path/to/casmi-ours-scorers-b/b160w/final_model.pt \
  --b80s /path/to/casmi-ours-scorers-b/b80s/final_model.pt \
  --b160w-config /path/to/casmi-ours-scorers-b/b160w/config_used.json \
  --b80s-config /path/to/casmi-ours-scorers-b/b80s/config_used.json \
  --out /var/tmp/casmi-research-2026-11-12/c2-scorer-b-tail-gate
```

The scorer must use the exact kit `model.py`, `features.py`, and config files;
the checkpoint hashes must match `724ef22...` and `9a38c95...`.

**Accept gate:**

- Rank 1 is byte-identical to the control.
- Candidate arrays are identical.
- Paired MRR delta `>= +0.005` on both the 991-query diagnostic and the
  400-query timsTOF holdout.
- Bootstrap 95% CI lower bound `> 0` on both splits.
- Peak process RSS `< 8 GiB`.
- The gain is not explained by `pref`, `tail`, `overflow`, or library
  membership.

**Reject gate:**

- Feature or candidate alignment cannot be reproduced.
- Inference exceeds memory.
- Only one split improves.
- A checkpoint hash differs.
- Any candidate is added, removed, or moved into or out of rank 1.

## 9. Post-cutoff continuation (2026-11-12)

### DreaMS adapter v2 rejected

The larger key-disjoint adapter v2 was trained with 240k train rows, 4k
validation rows, a 60k gallery and 12 epochs. Its self-supervised validation
top-k Tanimoto rose to `0.249691`, but downstream timsTOF candidate quality did
not transfer:

| Split | Base | Adapter v1 | Adapter v2 |
|---|---:|---:|---:|
| seed 0 coverage | `26/192` | `31/192` | `29/192` |
| seed 0 generated MRR | `0.077371` | `0.080673` | `0.077703` |
| seed 1 coverage | `12/192` | `13/192` | `11/192` |
| seed 1 generated MRR | `0.040588` | `0.039286` | `0.038244` |

Adapter v2 added no exact hit on seed 0 that v1 did not already find, and lost
two hits there and two on seed 1. Validation Tanimoto is therefore not being
used as a deployment metric. Keep v1 as the submitted DreaMS channel and retain
v2 as negative evidence.

### msBuddy qtof formula partition

The stable top-5 formula partition was extended to the visible test set with
msBuddy `1.0.0`, `qtof` profile, 5 ppm candidate tolerance, 10 ppm MS/MS
tolerance and halogens enabled. The test input has 1,213 timsTOF spectra and
400 molecules; the resulting partition contains 1,993 rows.

The labeled proxy result remains `0.057943 -> 0.099707` MRR@25 with unchanged
recall and paired 95% CI `[+0.001235, +0.098423]`. The timsTOF seed 0/1 and
MassBank A/B recall are unchanged. On the saved 400-molecule test candidate
report, qtof formulas match candidates in 392 molecules and reorder 135 mixed
lists without changing the candidate multiset.

Runtime code is in `kaggle/overlays/c3_formula_partition.py`, the Kaggle dataset
is `nguynhucng/casmi26-c3-formula-partition`, and the detailed report is
`docs/c3-formula-partition.md`. This branch remains behind the end-to-end smoke
gate; no submission was sent from it.

### New public notebook audit

The latest post-cutoff notebooks (`guoz112/casmi26-zz-v51b-gpuimg`,
`lucifer19/ionwraith-v11-evidence-guided-molecule-id`, and
`ozertuu/0-500-casmi26-dual-neural-physical-isomer`) are forks of the same
0.465/0.487 lineage. Their advertised `0.500+` header is not an independently
verified score. The new code adds a calibrated external-library promotion over
Takumu Hata extlib plus MassBank harmonized spectra, and relies on the
`popwenman/casmi26-scorer-train-v80` kernel source.

The external-library tier is promising for Class 1/2 candidate ranking, but it
is not a Class-3 generator: it promotes a known reference structure. Its
record-level provenance, model split, and hidden-test transfer are not
established here. Do not integrate it into the strict branch until the library
licenses and training exclusion are audited and a key-disjoint evaluation
shows a paired gain.
