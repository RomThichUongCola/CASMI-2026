# CASMI-2026 Class 2/3 public-asset research

Cutoff: 2026-11-12. This document is a research sidecar only. No submission,
forecasting, or nonfiction code was changed.

Evidence labels:

- **VERIFIED**: checked against an official paper, repository, release asset,
  dataset record, or a locally reproduced audit.
- **PROPOSED**: an experiment implied by the verified facts. It is not a
  measured CASMI gain.
- **UNCERTAIN**: code or weights exist, but licensing, provenance, transfer, or
  the 8 GiB fit is unresolved.

The current public score is 0.487 versus 0.540 at the top. No number in
this report is a hidden-test gain. Published benchmark scores are source-paper
facts only.

## 1. Bottom line

1. **No currently public full generator meets all of the requested gates.**
   None is simultaneously formula-free, timsTOF-validated, NIST-excluded,
   reproducible, license-compatible, and known to fit the 8 GiB process cap.
   The missing clean generator checkpoint is the main hard limitation.

2. **FIDDLE `timsTOF` v2.3.0 is the strongest CASMI-specific public asset.**
   It is trained specifically for timsTOF data and explicitly handles 0.2 Da
   bins, 10 ppm precursor tolerance, timsTOF adducts, and mean stepped collision
   energy. It predicts formulas only. The code is Apache-2.0, but the release
   does not state a separate model-weight license. Obtain written weight-use
   approval before shipping it.

3. **MassSpecGym must be treated as NIST-derived/uncertain under the strict
   rule.** Its official construction notebook downloads
   `GNPS-NIST14-MATCHES.mgf` and `MassBank_NIST.msp`. The paper also says the
   NIST library is unavailable for ML and reports using NIST20 for filtering.
   The Hub package license cannot clear that source provenance. This downgrades
   every packaged MassSpecGym-trained model checked here.

4. **NPLIB1 must also be quarantined.** Its official CC BY 4.0 record contains
   832 exact spectrum IDs found in the public `GNPS-NIST14-MATCHES.mgf`. Of
   those, 648/14/73 fall in the public JESTR train/valid/test split and 97 are
   outside it. The remaining NPLIB1 spectra are not thereby proven clean.

5. **The clean usable path is data plus architecture, not packaged weights.**
   The best deployable-data option is Enveda-180, release `v1.0.0`, CC BY 4.0,
   timsTOF-native. The best near-term model test is FIDDLE formula evidence;
   the lowest-risk learned-model test is retraining a small MIT-licensed
   candidate ranker such as JESTR on Enveda-only data without its packaged
   NPLIB1 or MassSpecGym weights.

6. **FRIGID, MS-GPT, MARLIN, and TTT-MSMS are research upper bounds, not clean
   deployment recommendations.** Their public benchmark checkpoints depend on
   MassSpecGym/NPLIB1 spectra, and MARLIN's weights are additionally CC BY-NC.
   They can answer "is generation worth pursuing?" only in a quarantined
   experiment.

## 2. Strict provenance gate

### 2.1 What the gate means

A dataset or model is not clean merely because its distribution page has an
open license. The gate is:

1. The training spectra, labels, and pretraining corpus must have named and
   reproducible provenance.
2. NIST and NIST-linked or NIST-derived records must be excluded, not merely
   mentioned in a paper as unavailable.
3. Model weights need an explicit usable license or written permission. A code
   license does not automatically cover checkpoints.
4. A checkpoint must have public training or generator provenance sufficient
   to reproduce how it was produced.
5. The asset must be runnable within one RTX 3060 12 GB at a hard 8 GiB
   process cap, or be explicitly treated as unmeasured and gated.

### 2.2 MassSpecGym audit

**VERIFIED source facts**

- Dataset record:
  <https://huggingface.co/datasets/roman-bushuiev/MassSpecGym>
- Record license: MIT.
- Current Hub SHA:
  `018a9542378725cf5620423f930608730c36dd8c`.
- `MassSpecGym1.5.tsv`:
  - 261,197,365 bytes.
  - SHA-256
    `50cfdd1d22f79543c59555f9ce43c6893bd788a19a42b21fb4e2e3a54673c06a`.
  - 15 rows contain `NIST` in an InChIKey suffix.
  - No row contains the literal source field `GNPS-NIST14-MATCHES`, so string
    presence in the released TSV is not an adequate contamination audit.
- Official construction notebook, pinned commit
  `f259fe3780d5bd227fc6ece36ce6f397c2eef716`:
  <https://github.com/pluskal-lab/MassSpecGym/blob/f259fe3780d5bd227fc6ece36ce6f397c2eef716/notebooks/dataset_construction/1_Load_data_from_repositories.ipynb>
  - Downloads `GNPS-NIST14-MATCHES.mgf`.
  - Loads `MassBank_NIST.msp`.
- The MassSpecGym paper says NIST libraries are unavailable for machine
  learning because of licensing restrictions:
  <https://arxiv.org/abs/2410.23326>.
- The same paper reports using NIST20 as one of the filtering references. This
  creates an additional NIST-derived processing dependency even where a final
  spectrum is not a NIST library spectrum.

This is a direct contradiction between the high-level claim that NIST is not
available for ML and the public construction code. Under the requested strict
rule, MassSpecGym and assets trained on it are **not clean**. The MIT license on
the Hub record does not override source-record rights or remove NIST provenance.

Packaged assets downgraded by this finding include:

- MassSpecGym-specific MIST-CF checkpoints.
- JESTR MassSpecGym checkpoints.
- FLARE and its MassSpecGym checkpoint.
- FRIGID MassSpecGym MIST/ICEBERG components.
- MS-GPT MassSpecGym MIST and LoRA adapters.
- MassSpecGym-specific MIST encoders and adapters used by other methods.

### 2.3 NPLIB1 audit

**VERIFIED source facts**

- Official record:
  <https://doi.org/10.5281/zenodo.11237532>
- License: CC BY 4.0.
- `data_dict.pkl`:
  - 117,212,575 bytes.
  - MD5 `2b1d3c6f8c90b385a5c7ee50fa47dca3`.
  - SHA-256
    `b5d5583145541ca94a11e8aa56c0e71763f9cac0a15652f83dbe5ae8053f2ff3`.
- Direct audit: 10,709 spectra, 8,553 nonmissing full InChIKeys, and 5,416
  distinct formulas.
- Instrument counts:
  - 3,554 unknown LCMS.
  - 3,458 Bruker Q-ToF LCMS.
  - 2,144 Q-ToF LCMS.
  - 1,461 Orbitrap LCMS.
  - 91 ion trap LCMS.
  - 1 FTICR LCMS.
  - No timsTOF.
- Public GNPS comparison file:
  <https://gnps-external.ucsd.edu/gnpslibrary/GNPS-NIST14-MATCHES.mgf>
  - 26,513,973 bytes.
  - 5,763 spectra.
  - SHA-256
    `58d29499089374cd0f978b164218744dcb8a858ff0d816a6aecee929f260c061`.
- Exact `SPECTRUMID` overlap with NPLIB1: 832 spectra.
- Under the public JESTR split:
  - Train: 648 overlapping spectra.
  - Validation: 14.
  - Test: 73.
  - Outside the split: 97.

The file name is `GNPS-NIST14-MATCHES`, and the metadata says the spectra are
NIST14 matches. Even if these are experimental GNPS spectra rather than copies
of the NIST library, their NIST linkage means they cannot be proven NIST-free
from the public package alone. Exact-ID overlap is sufficient to fail the
strict gate.

Consequences:

- NPLIB1 is not a clean validation set for this task.
- NPLIB1-trained MIST, CANOPUS, JESTR, ICEBERG, FRIGID, MS-GPT, MARLIN,
  TTT-MSMS, and adapter checkpoints inherit the same unresolved provenance.
- Do not describe a benchmark score on NPLIB1 as evidence of a clean CASMI
  deployment path.

### 2.4 Other provenance findings

- **Enveda-180** is the cleanest timsTOF data source checked here:
  <https://zenodo.org/records/20436851>, release `v1.0.0`, CC BY 4.0.
- **MassBank-data 2026.03** has reproducible per-record provenance and licenses,
  but they are mixed. Spec2Formula's audited QTOF cohort alone includes 3,613
  CC BY-NC-SA records. Exclude the noncommercial records from a deployable
  training set.
- **DreaMS** is not one of the new candidate fixes below. Its official paper
  describes pretraining on GeMS, unannotated experimental spectra from the
  MassIVE/GNPS repository, rather than NIST library spectra. NIST20 appears in
  the paper for comparison and Atlas nodes. This is a better source-level
  provenance story than MassSpecGym/NPLIB1, but it is not a record-level
  guarantee for every GNPS file and does not remove the need for competition
  rule review. Primary sources:
  <https://github.com/pluskal-lab/DreaMS>,
  <https://zenodo.org/records/10997887>, and
  <https://doi.org/10.1038/s41587-025-02663-3>.

## 3. Local context

These are existing local measurements, not external claims:

- Class 2: tail-safe union plus GLACIER moved MRR@25 from 0.4509 to 0.4775,
  while a formula oracle reached 0.5560. A learned MassBank ranker improved
  MassBank MRR but regressed the 400-molecule timsTOF holdout from 0.8052 to
  0.7866. See [class2-candidate-union.md](class2-candidate-union.md) and
  [class2-ltr-ranker.md](class2-ltr-ranker.md).
- Class 3: msbuddy formula top-1 was 0.729/0.781 on two 192-query timsTOF
  splits, with top-25 coverage 1.0. Stable top-5 formula partitioning moved the
  31-case proxy MRR from 0.0579 to 0.0997. See
  [class3-solution-research.md](class3-solution-research.md).
- The current strongest Class-3 candidate channel is DreaMS plus the adapted
  embedding RRF. Across 543 unique query keys, MRR moved from 0.05914 to
  0.06608, paired delta `+0.00694`, 95% CI `[+0.00326, +0.01137]`. See
  [dreams-retrieval-adapter.md](dreams-retrieval-adapter.md).

The research priority is therefore candidate coverage and tail ranking, not
another round of rank-1 weight tuning.

## 4. Asset matrix

The "8 GiB view" is an engineering estimate unless a source measured it. No
asset below has an official RTX 3060 8 GiB end-to-end measurement.

| Asset | Role | Public code and checkpoint | License | Provenance gate | timsTOF relevance | 8 GiB and decision |
|---|---|---|---|---|---|---|
| FIDDLE timsTOF v2.3.0 | Formula ranking | Yes: code, TCN, rescorer | Code Apache-2.0; paper CC BY-NC-ND; weight license not stated | Enveda CASMI training data | Explicit timsTOF preprocessing | 21.0M TCN; likely fits, but unmeasured. **P0 after permission** |
| Spec2Formula | Formula ranking | Inference code and LFS checkpoints; no training code/data | Code MIT; weights and priors explicitly unlicensed | MassBank 2026.03, no NIST23 source; source records mixed-license | QTOF/Orbitrap only | 22.2M total; likely fits, but unmeasured. **Deferred** |
| JESTR | Candidate molecule ranking | Code and NPLIB1/MSG weights | Repository MIT | Packaged weights are NPLIB1/MSG | Raw binned spectra; no timsTOF validation | 20.6 MB per three-checkpoint set; likely fits. **Architecture-only clean retrain** |
| MIST-CF | Formula ranking | Code and NPLIB1/MSG checkpoints | Code MIT; Zenodo CC BY 4.0 | Packaged weights are NPLIB1/MSG | No timsTOF validation | Two MSG checkpoints total about 4.26 MB; likely fits. **Excluded as packaged** |
| FLARE | Candidate molecule ranking | Code and 83 MB checkpoint | README says MIT, but no LICENSE or HF license metadata | MassSpecGym | Needs peak formulas; no timsTOF validation | About 6.93M parameters; likely fits. **License blocked** |
| FRIGID | Formula-conditioned generation | Code; Apache DLM/ICEBERG; MIST weights separate | Code Apache-2.0; updated DLM/ICEBERG Apache-2.0; MIST MIT | Packaged benchmark path is NPLIB1/MSG | Needs formula and MIST-style peak annotations | Large DLM; batch 1 plausible but unmeasured. **Quarantine; clean retrain only** |
| MS-GPT | Formula-conditioned generation | Code, SJTU bundle, HF mirrors | Code Apache-2.0; author confirms weights/adapters Apache-2.0 | Benchmark MIST/adapter path is NPLIB1/MSG | Needs known formula and peak annotations | 150.1M model, 100-candidate default; batch 1 unmeasured. **Quarantine** |
| MARLIN | Formula-free generation | Code and Zenodo weights | Code Apache-2.0; weights/data CC BY-NC 4.0 | NPLIB1 benchmark path and DreaMS encoder | Raw peaks and precursor mass; no timsTOF validation | 247M decoder; measured `0/31` proxy at 64 decodes and `0/23` timsTOF at 32; peak `3.49 GiB`. **Rejected on transfer; noncommercial** |
| TTT-MSMS | Formula-conditioned generation | Code and four HF checkpoints | Code MIT; HF card OpenMDW-1.0; Zenodo archive metadata blank | Adapted weights are MSG/NPLIB1; pretraining simulation provenance uncertain | Raw MS/MS plus formula; no timsTOF validation | Each checkpoint about 1.87 GB; batch 1 unmeasured. **Deferred** |
| UltraMS | Spectrum embedding/search | Apache code and three HF checkpoints | Code/weights Apache-2.0; manifest CC BY 4.0 | Pretraining manifest has 2,314 case-insensitive NIST path hits | General MS/MS; no generator or ranker | About 200M, 0.8-1.2 GB weights; batch 1 likely fits. **Excluded** |
| MBGen | Formula-conditioned generation | Training code; no public checkpoint found | No repository license | Downloads NPLIB1 and MassSpecGym | No timsTOF validation | No deployable asset. **Unavailable** |
| MSGO | Formula-conditioned generation | MIT code; external Baidu weights | Software MIT; weight terms not stated | CFM-ID pseudodata; NPLIB1-derived baselines | No timsTOF validation | No reproducible 8 GiB measurement. **Deferred** |

## 5. Method details

### 5.1 FIDDLE timsTOF

**VERIFIED**

- Code: <https://github.com/JosieHong/FIDDLE>, Apache-2.0.
- Paper: <https://www.nature.com/articles/s41467-025-66060-9>.
- Release: <https://github.com/JosieHong/FIDDLE/releases/tag/v2.3.0>,
  published 2026-10-24.
- timsTOF asset:
  <https://github.com/JosieHong/FIDDLE/releases/download/v2.3.0/fiddle_timstof.zip>
  - 80,529,904 bytes.
  - SHA-256
    `b7f45b2952ea4b3b048a6d0b92cbdb1c5e96b9c0516a37f08c0736d8839bc78c`.
- Contents: `fiddle_tcn_timstof.pt` and `fiddle_rescore_timstof.pt`.
- The TCN checkpoint records 21,027,940 parameters. The rescorer has a
  67,840-parameter formula encoder and a 147,841-parameter rescore head.
- Input: MS/MS peaks, precursor m/z, adduct, collision energy, and instrument.
- Output: refined formulas ranked by the rescore model.
- Preprocessing: 0.2 Da bins, 10 ppm precursor tolerance, timsTOF adduct map,
  and `stepped_collision_energy: mean`.
- Training source: the Enveda CASMI 2026 training library. The public
  Enveda-180 record is CC BY 4.0:
  <https://zenodo.org/records/20436851>.
- Code is Apache-2.0. The paper is CC BY-NC-ND. The release does not state a
  separate weight license.

**Decision**

FIDDLE is the only verified timsTOF-specific public formula asset. It is useful
for both Class 2 tail evidence and Class 3 formula conditioning, but it is not a
structure generator. Weight permission is a hard preflight item.

### 5.2 Spec2Formula

**VERIFIED**

- Code and model card:
  <https://github.com/wangrss/Spec2Formula>
- Pinned audit commit:
  `01306defb31a71f81c46c8d0a37653c6648385a7`, 2026-10-14.
- Candidate ranker: 19,221,044 parameters.
- Evidence reranker: 2,982,019 parameters.
- Combined checkpoint and priors: about 89 MB.
- Repository code: MIT.
- Model assets: explicitly deferred and **not licensed** by the repository
  MIT license:
  <https://github.com/wangrss/Spec2Formula/blob/01306defb31a71f81c46c8d0a37653c6648385a7/checkpoints/default/LICENSE>.
- The repository says it contains inference code and frozen weights, not the
  training dataset or training pipeline.
- No peer-reviewed publication citation was available in the repository at the
  cutoff.
- Source data are pinned to MassBank-data 2026.03, commit
  `705afb7bccc3b2c42410a744eef73674716a60ef`. The author states that no NIST23
  source spectra are included.
- The audited QTOF cohort contains 3,613 CC BY-NC-SA records, so it is not
  uniformly commercial-use compatible.
- Default model supports `[M+H]+`, precursor m/z below 500, and top-k formula
  output.

**Decision**

The provenance story is materially better than MassSpecGym/NPLIB1, but the
weights are unlicensed and training code/data are absent from the repository.
Do not deploy or call it reproducible training evidence. Defer until the author
grants a weight license and the training generator is published.

### 5.3 JESTR

**VERIFIED**

- Code: <https://github.com/HassounLab/JESTR1>, MIT.
- Paper: <https://doi.org/10.1093/bioinformatics/btaf354>.
- Public repository contains both NPLIB1 and MassSpecGym checkpoint sets.
- Each three-file checkpoint set is about 20.6 MB total.
- Input is a raw binned spectrum plus candidate molecular graphs. It does not
  need per-peak formula annotations.
- The source paper reports MassSpecGym rank@1 of 15.62% for mass candidates and
  11.85% for formula candidates. NPLIB1 rank@1 is 45.76% in its benchmark
  protocol. These are not CASMI measurements.

**Decision**

The packaged weights fail the strict provenance gate. The MIT code is still a
good basis for an Enveda-only retrain because the model is small and raw-peak
input is compatible with timsTOF peaks. Do not use the checkpoint license as a
reason to reuse the benchmark weights.

### 5.4 MIST-CF

**VERIFIED**

- Code: <https://github.com/samgoldman97/mist-cf>, MIT.
- Original models/data:
  <https://doi.org/10.5281/zenodo.8151490>, CC BY 4.0.
- MassSpecGym exposes `models/mist_cf_msg.ckpt` (1,843,562 bytes) and
  `models/mist_cf_fast_filter.ckpt` (2,413,624 bytes).
- MIST-CF scores candidate formulas; it does not generate molecules.
- It uses peak subformula annotations and precursor-derived candidate formulas.
- The original path uses SIRIUS for deterministic formula enumeration:
  <https://github.com/sirius-ms/sirius>. Review AGPL-3.0 obligations before
  redistributing a combined notebook or container.

**Decision**

Small and likely to fit 8 GiB, but all public checkpoint routes are now
NPLIB1/MSG-linked. The code may be reused for a clean Enveda-only formula
ranker; the packaged checkpoints are excluded.

### 5.5 FLARE

**VERIFIED**

- Code/checkpoint:
  <https://huggingface.co/spaces/HassounLab/FLARE>
- Paper:
  <https://doi.org/10.64898/2026.01.27.702086>
- The repository README says MIT, but the HF Space tree contains no `LICENSE`
  or `CITATION.cff`, and the HF API reports no license.
- Checkpoint `pretrained_models/flare.ckpt` is about 83.2 MB and the model is
  about 6.93M parameters.
- It needs per-peak chemical formulas from a MIST-style assigner. The repository
  includes an msbuddy-predicted-formula route.
- It is trained and evaluated on MassSpecGym and therefore fails the provenance
  gate independently of the unresolved license.

**Decision**

Not deployable. A higher published MassSpecGym score does not override either
the NIST-linked training source or the missing weight license.

### 5.6 FRIGID

**VERIFIED**

- Code: <https://github.com/coleygroup/FRIGID>.
- The code license file is Apache-2.0:
  <https://github.com/coleygroup/FRIGID/blob/main/LICENSE/license_code.txt>.
- Paper: <https://arxiv.org/abs/2604.16648>.
- Updated DLM and ICEBERG checkpoints:
  <https://doi.org/10.5281/zenodo.23543494>, Apache-2.0.
  Archive size: 2,614,091,122 bytes.
- Updated MIST checkpoints:
  <https://doi.org/10.5281/zenodo.23303289>, MIT.
  `mist_msg_aug.ckpt` is 289,222,437 bytes.
- Input is a known formula plus a MIST-predicted fingerprint and MIST-style
  per-peak formulas. The full ICEBERG refinement path documents `[M+H]+`
  assumptions.
- Source-paper revised results are 8.21%/9.82% top-1/top-10 for FRIGID-base on
  MassSpecGym and 13.31%/20.15% on NPLIB1. Ten ICEBERG rounds give
  9.05%/12.23% and 14.16%/25.27%, respectively.
- The release archive does not include the NGBoost SAFE-length models needed by
  FRIGID-base.
- No official RTX 3060 or 8 GiB measurement was found.

**Decision**

The DLM itself is Apache-2.0 and molecule-only pretraining provenance is
potentially cleaner than the benchmark path. The packaged benchmark path is not
clean because its MIST and ICEBERG components are trained on NPLIB1/MassSpecGym.
A clean FRIGID-base experiment would require a clean fingerprint predictor and
length model trained on Enveda-only data, with ICEBERG omitted until clean
weights exist.

### 5.7 MS-GPT

**VERIFIED**

- Code: <https://github.com/VIKI623/MS-GPT>, Apache-2.0.
- Paper: <https://arxiv.org/abs/2607.23607>.
- Main SJTU bundle:
  <https://pan.sjtu.edu.cn/web/share/b1789d4d6ef298565f7f4e8c07603eb9>.
- Author-authorized mirrors:
  - <https://huggingface.co/nielsr/MS-GPT-MLM>
  - <https://huggingface.co/nielsr/MS-GPT-MIST-MassSpecGym>
  - <https://huggingface.co/nielsr/MS-GPT-Posterior-Adapter-MassSpecGym>
  - <https://huggingface.co/nielsr/MS-GPT-SAFE-GPT-Base>
- The author explicitly confirms Apache-2.0 for the model and LoRA adapters:
  <https://github.com/VIKI623/MS-GPT/issues/1#issuecomment-5130759988>.
- Model size: about 150.1M parameters.
- Default candidate pool: 100, formed from 20 posterior queries times 5 samples.
- Input requires known formula, adduct, and per-peak formula annotations.
- Source-paper results: NPLIB1 17.09%/27.59% and MassSpecGym 10.22%/13.21%
  top-1/top-10 under the known-formula protocol.
- The benchmark-specific MIST encoders and posterior adapters are trained on
  NPLIB1 or MassSpecGym.

**Decision**

The license is comparatively clear, but the usable benchmark checkpoints fail
the provenance gate and require oracle formula for headline results. A batch-1
smoke could measure generation cost under 8 GiB, but it cannot support a clean
CASMI deployment claim.

### 5.8 MARLIN

**VERIFIED**

- Code: <https://github.com/du-lab-data-science/MARLIN>, Apache-2.0.
- Paper: <https://arxiv.org/abs/2607.04774v2>, revised 2026-10-25.
- Weights/data: <https://doi.org/10.5281/zenodo.23632849>,
  CC BY-NC 4.0, archive size 1,856,304,504 bytes.
- Formula-free path: raw peaks -> DreaMS fingerprint -> SAFE block diffusion
  conditioned on fingerprint and neutral precursor mass.
- The measured-mass shell constrains heavy-atom mass but is not a chemical
  formula. Final candidates still need mass agreement and parsing.
- Decoder size: about 247M parameters.
- Default released inference uses 384 decodes per spectrum. The paper reports
  about 34 seconds per spectrum on an L40S, not on a 3060.
- The benchmark path uses NPLIB1 and a DreaMS encoder. The weights are
  noncommercial.

**Decision**

Technically the closest public formulation to unknown-formula Class 3, but
noncommercial weights and NPLIB1 provenance block deployment. The 384-decode
paper budget is not a safe 8 GiB default. Any test is quarantined upper-bound
research only.

**Measured local result**

- Pinned `transformers==4.38.2` and `tokenizers==0.15.2` were required. On
  Transformers 5.22, the no-KV path passed a sparse tensor into a dense
  cross-attention `Linear`, and the KV path called the removed
  `BertSelfAttention.transpose_for_scores` API.
- With the released fine-tuned DreaMS backbone, the 31-case Class-3 proxy
  produced 3/10/19 accepted candidates at 8/32/64 decodes, covering 1/3/5 of
  the 29 processed spectra. Exact InChIKey14 coverage was `0/31`, top-1
  `0/31`, and MRR@25 `0`, at every budget after tautomer standardization.
- Peak allocated VRAM was `2.20/2.75/3.49 GiB`; reserved peaks were
  `2.27/2.97/3.90 GiB`. This establishes that small-budget inference fits the
  8 GiB process cap, but it does not validate the 384-decode paper budget.
- On the first 31 timsTOF seed-0 queries at 32 decodes, 8 adducts were outside
  the supported positive set, 23 processed, 1 candidate was accepted, and none
  matched. On a 16-query subset where the baseline already had truth but not at
  rank 1, 3 adducts were unsupported, 13 processed, and the only candidate was
  wrong.
- The released fingerprint head itself loses domain: binary Tanimoto is only
  `0.218` on timsTOF seed 0. A new 4096-bit MARLIN-compatible head, trained by
  `scripts/train_marlin_fp_head.py` on 29,629 timsTOF-native rows after
  excluding every seed-0/seed-1/proxy/MassBank key, reaches `0.304` on seed 0
  and `0.302` on seed 1.
- The adapted head still produced `0/31` exact proxy hits at 32 decodes. At its
  selected threshold `0.5` it produced 3 candidates; at a denser `0.3`
  threshold it produced 4. Fingerprint conditioning improved, but the decoder
  remains the hard blocker.

The model is therefore rejected for the current integration path: low candidate
acceptance, no exact coverage, and no complementary hit on baseline-covered
timsTOF cases. Predictions are preserved in
`artifacts/marlin_c3proxy_n32`, `artifacts/marlin_c3proxy_n64`,
`artifacts/marlin_timstof_seed0_first31_n32`, and
`artifacts/marlin_timstof_baseline_hits16_n32`. The adapted head and training
report are in `artifacts/marlin_timstof_fp_head_v1`; adapted-head predictions
are in `artifacts/marlin_c3proxy_timstofhead_n32` and
`artifacts/marlin_c3proxy_timstofhead_t030_n32`.

### 5.9 TTT-MSMS

**VERIFIED**

- Code:
  <https://github.com/rxn4chemistry/MultimodalAnalytical/tree/ttt-msms>,
  MIT.
- Weights:
  <https://huggingface.co/laura-mismetti/ttt-msms>.
  The HF model card declares OpenMDW-1.0. The Zenodo archive metadata for
  <https://zenodo.org/records/22961942> has no license field.
- Four checkpoints: `msg/pt`, `msg/ttt-msg`, `nplib1/pt`, and
  `nplib1/ttt-nplib1`.
- Each checkpoint is about 1.87 GB; each zipped benchmark archive is about
  3.4 GB.
- Input is raw MS/MS plus a known molecular formula; output is SMILES via beam
  search.
- Source-paper headline top-1 is 3.16% on MassSpecGym and 12.88% on NPLIB1.
- The adapted checkpoints are trained on MassSpecGym/NPLIB1.
- Pretraining uses simulated spectra from the multimodal spectroscopic dataset:
  <https://zenodo.org/records/14770232>, CDLA-Sharing-1.0, described by the TTT
  repository as generated with CFM-ID.
- The public record does not establish enough about the CFM-ID model and source
  molecule/spectrum lineage to clear the strict NIST gate.
- No official RTX 3060 or 8 GiB measurement was found.

**Decision**

The `pt` checkpoints are not automatically clean just because the adapted
benchmark weights are separate. Simulation provenance must be cleared first.
Batch-1 inference is plausible but unmeasured; training or test-time tuning on
one 3060 under 8 GiB is not a near-term deployable assumption.

### 5.10 UltraMS

**VERIFIED**

- Code: <https://github.com/Dsadd4/UltraMS>, Apache-2.0.
- Three public checkpoints:
  - <https://huggingface.co/dsadd4/UltraMS-Unsupervised>
  - <https://huggingface.co/dsadd4/UltraMS-MoNA-Contrastive>
  - <https://huggingface.co/dsadd4/UltraMS-Search>
- Weight licenses: Apache-2.0.
- About 200M parameters; released checkpoint storage is 0.8-1.2 GB each.
- It is an embedding and spectral-search model, not a structure generator or a
  candidate-structure ranker.
- Latest file manifest:
  <https://doi.org/10.5281/zenodo.24096318>, CC BY 4.0.
- Manifest audit:
  - 824,828 file USIs.
  - MD5 `01b676e118461651154c8ca5591685b0`.
  - 2,314 lines have a case-insensitive `NIST` path/name hit.

**Decision**

High-quality engineering and likely batch-1 friendly, but not the missing
generator. The NIST path hits are not a complete record-level contamination
proof, but they are enough that the packaged checkpoint cannot be cleared under
the strict gate without author attestation and an explicit exclusion manifest.

### 5.11 MBGen and MSGO

**MBGen**

- Paper: <https://doi.org/10.1609/aaai.v40i2.37074>.
- Repository: <https://github.com/Exchen0/MBGen>.
- The official paper points to `biomed-AI/MBGen`, but that repository is a fork
  of `Exchen0/MBGen`.
- No repository license was found.
- No release assets or public checkpoint were found.
- Training scripts download both NPLIB1/CANOPUS and MassSpecGym.
- The README provides training commands but not a reproducible released
  generator.

MBGen is **explicitly unavailable** for deployment under the requested rules.

**MSGO**

- Paper:
  <https://www.nature.com/articles/s42256-025-01140-5>.
- Code: <https://github.com/aaronma2020/MSGO>, MIT.
- Software archive: <https://doi.org/10.5281/zenodo.17182996>, MIT.
- The README links PFAS and lipid weights through Baidu, not a stable official
  model release with explicit weight licensing.
- It uses CFM-ID-generated pseudodata and NPLIB1-derived baselines.
- No timsTOF validation or 8 GiB measurement was found.

MSGO is **deferred**, not a clean checkpoint recommendation.

### 5.12 Other scanned options

- **MS-BART**:
  <https://github.com/OpenDFM/MS-BART>. The code has no license file, although
  the [Figshare weights/data](https://doi.org/10.6084/m9.figshare.30393544) are
  CC BY 4.0. The README points at the deprecated FRIGID MIST archive. Paper:
  <https://arxiv.org/abs/2510.20615>. Not a clean deployment dependency.
- **MS2Forge**: <https://github.com/huaqiyao/MS2forge>. It has MIT code and
  Google Drive weights, but no official paper was found at the cutoff and the
  weight license is not stated. Exclude.
- **MSFlow** was withdrawn after a potential data-leakage issue:
  <https://arxiv.org/abs/2602.19912>.
- **SpecBridge** was withdrawn after a preprocessing/evaluation problem:
  <https://arxiv.org/abs/2601.17204>.
- **FACET** has a useful formula-enumeration formulation, but no public code or
  checkpoint was located:
  <https://arxiv.org/abs/2611.01352>.

## 6. Dataset versions and leakage rules

### 6.1 Versions to pin

- Enveda-180: `v1.0.0`, Zenodo record 20436851, CC BY 4.0.
- MassSpecGym: Hub SHA
  `018a9542378725cf5620423f930608730c36dd8c`, use the
  `MassSpecGym1.5.tsv` files, not unversioned legacy files.
- NPLIB1: Zenodo record 11237532, `data_dict.pkl` MD5
  `2b1d3c6f8c90b385a5c7ee50fa47dca3`.
- MassBank-data: release 2026.03, commit
  `705afb7bccc3b2c42410a744eef73674716a60ef`, per-record licenses.

### 6.2 Experiment rules

1. **NIST exclusion is transitive.** Exclude direct NIST libraries, NIST-linked
   GNPS matches, NIST-derived filtering, and any checkpoint trained through
   those sources. Do not use a Hub license as provenance evidence.
2. **Do not treat MassSpecGym or NPLIB1 as clean controls.** They are useful for
   reproducing published papers, but not for a strict CASMI deployment claim.
3. **Split by molecule, not just spectrum.** Use full InChIKey, connectivity
   InChIKey, scaffold, and preferably MCES neighborhood exclusion.
4. **Deduplicate spectra.** Check spectrum hash, exact and connectivity
   InChIKey, precursor m/z, adduct, collision energy, and instrument.
5. **No oracle inputs in deployment claims.** Formula, fingerprint, and peak
   annotations must be predicted at inference time. Oracle-formula runs are
   upper bounds only.
6. **No hard formula filtering.** Use formula scores to reorder, partition, or
   condition generation, but retain a tail-safe fallback because local Class-3
   tests showed hard filtering can lose truth.
7. **Report coverage and ranking together.** Track candidate coverage,
   `Recall@25`, top-1, MRR@25, valid unique candidate count, and mass error.
8. **Protect Class 2 rank 1.** Apply learned tail rankers to positions 2-25 or
   use a guarded fusion rule until a clean timsTOF split proves otherwise.
9. **Check competition terms.** Public weights can still be ineligible under
   CASMI/Kaggle external-data, pretrained-model, or redistribution rules. A
   public license is not the same as competition eligibility.
10. **Do not tune on the public LB.** Use a key/scaffold-disjoint local split
    and preserve paired confidence intervals.

## 7. Actionable experiment ranking

### P0. FIDDLE timsTOF formula evidence and top-k conditioning

**Why first**

- Only verified timsTOF-native asset in this audit.
- Tiny relative to a generator.
- Formula top-k is useful for both Class 2 tail evidence and Class 3
  conditioning.

**Preflight**

- Obtain written permission for the `fiddle_timstof.zip` weights or a rules
  determination that their use is allowed.
- Pin the release asset SHA-256.
- Confirm that the released model's Enveda training rows do not overlap the
  local evaluation structures.

**Experiment**

1. Convert a key/scaffold-disjoint timsTOF development subset to FIDDLE input.
2. Run batch 1 under a hard 8 GiB cap and record process RSS, GPU peak memory,
   and seconds per spectrum.
3. Measure top-1/top-3/top-5/top-20 formula coverage and macro accuracy.
4. Compare with the existing msbuddy channel on exactly the same query keys.
5. For Class 3, feed FIDDLE top-5 into the stable formula partition and compare
   paired `Recall@25` and `MRR@25` before and after.
6. For Class 2, use formula evidence only as a tail-safe feature or partition.

**Gate**

No downstream integration unless formula top-k improves on the same timsTOF
keys without reducing candidate coverage. Weight permission is a hard blocker.

### P1. Enveda-only retrain of a small JESTR-style candidate ranker

**Why**

- JESTR code is MIT, raw-peak based, and very small.
- The packaged checkpoints are contaminated, but the architecture and training
  code can be retrained from a clean corpus.
- Enveda-180 is CC BY 4.0 and timsTOF-native.

**Proposed experiment**

1. Use the main agent's current Class 2 and Class 3 candidate pools as negatives
   and labels, with all truth-containing structures tracked.
2. Generate training spectra only from Enveda-180 and the permitted CASMI
   training library, not NPLIB1 or MassSpecGym.
3. Split by full InChIKey, connectivity InChIKey, and scaffold. Remove exact
   spectrum duplicates before training.
4. Train a small JESTR-like reranker with batch sizes 1, 4, and 8 under the
   8 GiB cap. The released three-checkpoint set is only about 20.6 MB, so the
   data pipeline is more likely to dominate than GPU weight memory.
5. Evaluate Class 2 positions 2-25 and Class 3 generated/candidate pools
   separately.

**Gate**

Require paired tail MRR improvement with no leader loss on Class 2, and paired
recall/MRR improvement with unchanged or better candidate coverage on Class 3.
Report a coverage first baseline before any rerank score.

### P2. Clean FRIGID-base component experiment

**Why**

- DLM and code are Apache-2.0.
- Molecule-only pretraining provenance is potentially clean.
- The benchmark-contaminated part is separable in principle: MIST fingerprint
  predictor, peak annotations, and ICEBERG.

**Proposed experiment**

1. Train a clean small fingerprint predictor on Enveda-only spectra and
   structure labels, or use the existing clean fingerprint channel.
2. Use FIDDLE top-k formulas instead of oracle formulas.
3. Run FRIGID-base without ICEBERG, batch 1, under the 8 GiB cap.
4. Treat this as a new checkpoint with explicit training provenance, not as the
   public benchmark FRIGID checkpoint.

**Gate**

Do not promote unless the clean component checkpoint is reproducible, the
formula and fingerprint paths are predicted rather than oracle, and generation
adds exact or structurally useful candidates to the Class-3 pool. This is a
medium-cost research option, not a ready deployment.

### P3. Quarantined generator upper bounds

Run only if the main agent needs a ceiling answer and the results are clearly
labeled non-deployable:

- FRIGID-base with oracle formula and its public MIST/ICEBERG path.
- MS-GPT with oracle formula, batch 1, and 100 candidates.
- MARLIN DreaMS was already run at 8/32/64 decodes and produced zero exact
  hits; do not spend more GPU on this checkpoint.
- TTT-MSMS `pt` batch 1 only after simulation provenance is cleared.

Do not mix these scores with clean experiments. Do not use them to select a
submission component unless the provenance decision changes.

### Priority summary

| Priority | Asset | Reason |
|---:|---|---|
| 1 | FIDDLE timsTOF | P0, but weight-use permission required |
| 2 | JESTR architecture retrain | Clean only if trained from Enveda-only data |
| 3 | FRIGID-base clean component | Medium cost; clean MIST/length model required |
| 4 | Spec2Formula | Weights unlicensed; no public training pipeline |
| 5 | FLARE | Missing license and MassSpecGym provenance |
| 6 | UltraMS | Not a generator/ranker; NIST path hits in pretraining manifest |
| 7 | MBGen | No checkpoint and no repository license |
| 8 | MSGO | Weight terms unresolved and CFM-ID pseudodata provenance |
| 9 | MARLIN/MS-GPT/TTT packaged checkpoints | NPLIB1/MSG provenance; noncommercial or simulation blockers |

There is no measured claim here that any of these experiments will close the
0.487-to-0.540 gap. The immediate research value is to establish clean formula
coverage and a clean candidate ranker before spending GPU time on a generator
whose provenance cannot be shipped.

## 8. Primary sources

### Data and provenance

- Enveda-180: <https://zenodo.org/records/20436851>
- MassSpecGym dataset:
  <https://huggingface.co/datasets/roman-bushuiev/MassSpecGym>
- MassSpecGym paper: <https://arxiv.org/abs/2410.23326>
- MassSpecGym construction notebook:
  <https://github.com/pluskal-lab/MassSpecGym/blob/f259fe3780d5bd227fc6ece36ce6f397c2eef716/notebooks/dataset_construction/1_Load_data_from_repositories.ipynb>
- NPLIB1: <https://doi.org/10.5281/zenodo.11237532>
- GNPS NIST14 matches:
  <https://gnps-external.ucsd.edu/gnpslibrary/GNPS-NIST14-MATCHES.mgf>
- MassBank-data: <https://github.com/MassBank/MassBank-data>
- TTT simulated spectra: <https://zenodo.org/records/14770232>
- UltraMS pretraining manifest:
  <https://doi.org/10.5281/zenodo.24096318>

### Formula and ranking

- FIDDLE: <https://github.com/JosieHong/FIDDLE>
- FIDDLE paper: <https://www.nature.com/articles/s41467-025-66060-9>
- FIDDLE v2.3.0:
  <https://github.com/JosieHong/FIDDLE/releases/tag/v2.3.0>
- FIDDLE timsTOF asset:
  <https://github.com/JosieHong/FIDDLE/releases/download/v2.3.0/fiddle_timstof.zip>
- Spec2Formula: <https://github.com/wangrss/Spec2Formula>
- JESTR: <https://github.com/HassounLab/JESTR1>
- JESTR paper: <https://doi.org/10.1093/bioinformatics/btaf354>
- MIST-CF: <https://github.com/samgoldman97/mist-cf>
- MIST-CF release: <https://doi.org/10.5281/zenodo.8151490>
- FLARE: <https://huggingface.co/spaces/HassounLab/FLARE>
- FLARE paper:
  <https://doi.org/10.64898/2026.01.27.702086>
- SIRIUS: <https://github.com/sirius-ms/sirius>

### Generation

- FRIGID: <https://github.com/coleygroup/FRIGID>
- FRIGID paper: <https://arxiv.org/abs/2604.16648>
- FRIGID updated checkpoints:
  <https://doi.org/10.5281/zenodo.23543494>
- Updated MIST checkpoints:
  <https://doi.org/10.5281/zenodo.23303289>
- MS-GPT: <https://github.com/VIKI623/MS-GPT>
- MS-GPT paper: <https://arxiv.org/abs/2607.23607>
- MS-GPT license confirmation:
  <https://github.com/VIKI623/MS-GPT/issues/1#issuecomment-5130759988>
- MARLIN: <https://github.com/du-lab-data-science/MARLIN>
- MARLIN paper: <https://arxiv.org/abs/2607.04774>
- MARLIN weights: <https://doi.org/10.5281/zenodo.23632849>
- TTT-MSMS code:
  <https://github.com/rxn4chemistry/MultimodalAnalytical/tree/ttt-msms>
- TTT-MSMS weights:
  <https://huggingface.co/laura-mismetti/ttt-msms>
- TTT-MSMS archive: <https://zenodo.org/records/22961942>
- MBGen paper: <https://doi.org/10.1609/aaai.v40i2.37074>
- MBGen code: <https://github.com/Exchen0/MBGen>
- MSGO code: <https://github.com/aaronma2020/MSGO>
- MSGO archive: <https://doi.org/10.5281/zenodo.17182996>
- MSGO paper:
  <https://www.nature.com/articles/s42256-025-01140-5>
- MS-BART code: <https://github.com/OpenDFM/MS-BART>
- MS-BART paper: <https://arxiv.org/abs/2510.20615>
- MS-BART weights/data: <https://doi.org/10.6084/m9.figshare.30393544>
- MS2Forge: <https://github.com/huaqiyao/MS2forge>

### Withdrawn or unavailable

- MSFlow: <https://arxiv.org/abs/2602.19912>
- SpecBridge: <https://arxiv.org/abs/2601.17204>
- FACET: <https://arxiv.org/abs/2611.01352>
