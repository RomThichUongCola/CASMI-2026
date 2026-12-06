# Class 3 post-2026-11-09 methods research

Research date: 2026-11-12  
Scope: unknown small-molecule structure from precursor m/z plus MS/MS, at most
25 SMILES, scored by tautomer-standardized InChIKey14 MRR@25.  
Hardware: one RTX 3060 12 GB with a hard process cap below 8 GiB.  
Status: research only. No submission code, candidate file, or notebook was
modified.

Evidence labels used below:

- **VERIFIED**: checked against the primary paper, repository, release, data
  record, or raw source metadata.
- **MEASURED**: computed locally from a downloaded primary-source file.
- **UNCERTAIN**: the claim, asset, provenance, or transfer is not reproducible
  from public information.

No score in this report is a hidden-test gain.

## Bottom line

1. **No newly released public formula-free or formula-conditioned
   spectrum-to-structure generator clears all deployment gates.**
   No arXiv, OpenReview, PMLR, NeurIPS, ICLR, ICML, JASMS, Nature-journal,
   GitHub, Hugging Face, Zenodo, or Figshare item found in the
   2026-11-10 through 2026-11-12 window has public weights, a usable model
   license, NIST-free provenance, timsTOF evidence, and measured sub-8-GiB
   inference.

2. **OmniSpecGen is the only genuinely new architecture lead.**
   It studies where to fuse modality-specific encoders inside a diffusion
   spectrum-to-structure model. It is a post-cutoff OpenReview revision, but
   the PDF and supplement are inaccessible here, no code repository or weights
   were found, and its training corpus and exact modalities are not public in
   the accessible metadata. It is **UNCERTAIN** and not runnable now.

3. **CTRL-CFG is a decoder component, not a Class-3 generator.**
   Its OpenReview record was revised after the cutoff, but the method itself
   is from the July 2026 UAI TPM workshop. It can improve the probability that
   an autoregressive model emits grammar-valid SMILES; it cannot recover a
   structure that the upstream generator never proposes. No code was found.
   Do not substitute its Gemma 4 E2B/E4B experiment for a measured runnable
   CASMI component.

4. **The useful new data lead is a refreshed MassBank-to-PubChem index.**
   The 2026-11-09 snapshot has 144,692 spectra and 20,925 unique substances.
   Compared with the existing local `artifacts/massbank_all.parquet`, it adds
   59,949 accessions and 9,388 InChIKey14 values, including 31 new CC BY
   timsTOF records covering 28 keys. This is a candidate-coverage asset, not a
   structure generator. Mixed licenses and record-level provenance prevent
   treating it as a clean unrestricted training source.

5. **The post-cutoff public experiment record contains a useful negative
   result.** A model-free fragment plus neutral-loss spectral KNN reranker
   (`frapercan/casmi26` E004) improved the non-timsTOF natural-product cell by
   a statistically inconclusive +0.0090 MRR but regressed the 245-query
   timsTOF cell by -0.0708 MRR. This is not a reason to re-run ordinary
   spectral-neighbor transfer.

6. **No new release was found for the previously audited methods.**
   FRIGID, MS-GPT, MARLIN, TTT-MSMS, MS-BART, MS2Forge, FIDDLE, and related
   repositories had no commits or releases after 2026-11-09 that change the
   prior deployability findings. Their previous exclusion or quarantine
   decisions are therefore not repeated here.

## Search coverage

The following primary-source searches were performed:

| Source class | Result in the cutoff window |
|---|---|
| arXiv | No new mass-spectrometry-to-molecule generator. The only mass-spectrometry abstracts found were unrelated physics/metabolomics work. |
| OpenReview | Two relevant updated records: OmniSpecGen and CTRL-CFG. OpenReview API and PDF access was blocked by a Cloudflare challenge on 2026-11-12. |
| PMLR, NeurIPS, ICLR, ICML | No post-cutoff spectrum-to-structure method or checkpoint announcement found. |
| JASMS, Analytical and Bioanalytical Chemistry, Nature-family Crossref | One relevant collision-energy spectral-library paper and one gated TIMS-FTICR analytical paper; neither releases a model. |
| GitHub commits and releases | New `frapercan/casmi26` experiment registry and code branch; no new public weight bundle. All prior target repositories were checked for post-cutoff commits and releases. |
| Hugging Face | The only relevant update was `computational-metabolomics/msbuddy` on 2026-11-10, still formula-only and already audited. |
| Zenodo | New ETPlib spectral-library record, four new mass-spectrometry data records, and the MassBank-to-PubChem snapshot. No new small-molecule generator weights. |
| Figshare | New journal supplements and analytical datasets; no deployable spectrum-to-structure model. |
| Author pages | Martin Takac's publication page confirms the OmniSpecGen title, authors, and 2026 arXiv-preprint label, but exposes no code or weights. |

## Retained post-cutoff methods and assets

### 1. OmniSpecGen

**Primary URL:** <https://openreview.net/forum?id=Z98FvFm6Qp>  
**Author confirmation:** <https://mtakac.com/Publications> (entry [241])  
**Release date / revision:** OpenReview `mdate` converted to
`2026-11-11T07:57:59Z`. This is a post-cutoff revision; the original
submission date could not be recovered because the forum and API return a
Cloudflare challenge here.

**What is new:** The author page title is "OmniSpecGen: Where to Fuse
Multimodal Spectra for Molecular Structure Prediction". The abstract describes
four fusion stages inside a common diffusion architecture for de novo
structure prediction from arbitrary subsets of heterogeneous spectral
modalities. The authors report that fusing modality-specific representations
before pooling was the best of the four variants.

**Code and weights:** No public code repository, model card, checkpoint, or
release asset was found in GitHub, Hugging Face, Zenodo, Figshare, or the
author page. The OpenReview page advertises a supplement and PDF, but both
returned HTTP 403 on 2026-11-12. No runnable implementation is available.

**License:** OpenReview metadata reports CC BY 4.0. That covers the submission
metadata/paper only; no independent checkpoint license was found.

**Exact model inputs:** Public metadata confirms "arbitrary subsets of
heterogeneous spectral modalities", modality-specific encoders, and a
diffusion decoder. The exact modality list, precursor/adduct handling, peak
preprocessing, and whether timsTOF data are accepted are **not public in the
accessible metadata**. Do not assume this is an MS/MS-only model.

**Training corpus provenance:** **UNCERTAIN / not disclosed** in accessible
metadata. The supplement was not retrievable, and no data statement or corpus
manifest was exposed. This fails the reproducibility requirement.

**NIST status:** **Unknown / quarantine.** Because the corpus is unavailable,
NIST or NIST-derived records cannot be excluded. This is a strict-gate failure.

**Reported metrics:** Only the qualitative claim that the best fusion stage
outperforms the current state of the art across the evaluated multimodal
configurations is accessible. No exact top-1, top-10, MRR, InChIKey14, or
per-modality numbers were exposed. Mark any benchmark claim **UNCERTAIN**
until the paper and supplement are readable.

**Parameter count / download size:** Not disclosed; no public checkpoint.

**Sub-8-GiB evidence:** None. Diffusion inference may fit, but there is no
official measurement, no weight size, and no batch-1 memory report. Treat as
unmeasured and blocked.

**Can it create new structures?** Yes in principle: it is a generative
molecular decoder, not a fixed-library ranker. It cannot be evaluated on CASMI
until a reproducible implementation exists.

**Verdict:** **UNCERTAIN, not runnable.** Watch for code, weights, data
statement, and memory measurement. Do not reserve GPU time now.

### 2. CTRL-CFG: tractable constrained generation with LL(1) grammars

**Primary URL:** <https://openreview.net/forum?id=cfImU3X4f7>  
**Accessible paper:** <https://starai.cs.ucla.edu/papers/MaeneTPM26.pdf>  
**Author publication page:**
<https://web.cs.ucla.edu/~guyvdb/publications/browse.php?bib=guyvdb.bib&key=MaeneTPM26>  
**Release date:** The paper is dated July 2026 (UAI TPM workshop). The
OpenReview record was revised after the cutoff, with `mdate`
`2026-11-11T10:24:10Z`. It is a post-cutoff revision of a pre-cutoff method,
not a new post-cutoff generator.

**What is new:** CTRL-CFG extends HMM-surrogate grammar control from regular
languages to LL(1) grammars. It uses a fixed look-ahead window to approximate
the probability that the next continuation remains grammatical. The paper
demonstrates it as a Hugging Face logits processor on SMILES generation.

**Code and weights:** No public CTRL-CFG code repository was found. The method
is a logits processor and has no trained CTRL-CFG weights; it uses an upstream
autoregressive language model.

**License:** The OpenReview metadata reports CC BY 4.0 for the paper. The
upstream Gemma model has separate terms.

**Exact model inputs:**

- An LL(1) grammar, with the paper instantiated on a SMILES grammar.
- An autoregressive token sampler and the current prefix.
- A distilled HMM surrogate with `h=512` and 45 EM steps.
- A look-ahead depth `k`; evaluated from `k=1` through `k=8`.
- The upstream model is Gemma 4 E2B-it; the larger comparison is E4B-it.

**Training corpus provenance:** CTRL-CFG itself is not trained on a molecular
dataset. The HMM surrogate is distilled from 90,000 Gemma continuations per
molecular class. The benchmark has three classes: acrylates, chain extenders,
and isocyanates; `N=256` molecules per class.

**NIST status:** Not applicable. No NIST library or NIST-derived weights are
used in the reported experiment.

**Reported metrics:** The paper reports a better validity-diversity
frontier than greedy grammar masking and unconstrained sampling, and reports
that CTRL-CFG approaches rejection sampling at higher throughput. At matched
validity and entropy, the E2B-it model with `k=4` was 8.3% faster than the
larger E4B-it model. Exact numerical tables were not extracted for CASMI;
there is no MRR@25 or InChIKey14 result.

**Parameter count / download size:** No CTRL-CFG parameter count. The
experiment uses Gemma 4 E2B-it and E4B-it; exact counts are not stated in the
paper. No checkpoint is supplied. Download size depends entirely on the
upstream LLM.

**Sub-8-GiB evidence:** None. Runtime was measured on one L40S, batch size 1,
with throughput but no VRAM measurement. A full Gemma 4 run is not a safe
8-GiB recommendation for the RTX 3060. The grammar-mask idea is transferable,
but it is not a Class-3 structure generator.

**Can it create new structures?** Only as a decoder constraint on an upstream
generator. It cannot create a correct structure that the upstream model does
not propose, and it cannot rank a fixed candidate library.

**Verdict:** **Component only, UNCERTAIN transfer.** Use the grammar-checking
idea as a small post-filter if it can be implemented locally; do not port the
Gemma experiment.

### 3. Model-free fragment plus neutral-loss KNN reranker

**Primary URL:**
<https://github.com/frapercan/casmi26/commit/b6192f608b6baa53c76f07727a5b845ee90d4f94>  
**Registry file:**
<https://github.com/frapercan/casmi26/blob/main/registry/explorations/E004.json>  
**Release date:** 2026-11-10.

**What is new:** A post-cutoff public experiment evaluation of a reranker
that searches the training-visible spectral index with a classic fragment plus
neutral-loss cosine, then transfers structure similarity to candidate
molecules. It is model-free and does not require a new neural checkpoint.

**Code and weights:** The experiment is stored in the public repository, but
the repository has no LICENSE file and no packaged model weight. This is code
plus an experimental report, not a deployable asset.

**License:** No repository license was declared. The README states that the
competition data is CC BY-NC 4.0 and must not be committed. Do not treat the
repository as MIT, Apache, or otherwise reusable without permission.

**Exact inputs:**

- Query MS/MS peak m/z and relative intensity.
- Precursor m/z for neutral-loss binning.
- Candidate structures and Morgan radius-2 fingerprints.
- A spectral index of 1,865,951 training-visible spectra, asserted free of
  the evaluation-cell structures.

**Training corpus provenance:** Competition training-visible spectra. The
index excludes the evaluation cell by construction, but the upstream
competition corpus is not proven NIST-free.

**NIST status:** **UNCERTAIN / fail strict gate.** No independent NIST-free
source manifest is supplied for the index.

**Reported metrics:**

- Non-timsTOF natural-product cell: paired MRR delta `+0.0090`, 95% CI
  `[-0.0092, +0.0262]`, `n=801`.
- timsTOF cell: paired MRR delta `-0.0708`, 95% CI
  `[-0.0990, -0.0430]`, `n=245`.

The timsTOF regression is decisive for the present hardware/domain.

**Parameter count / download size:** Zero learned parameters. The index size
is not a model download, but its full in-memory representation and peak RSS
were not measured.

**Sub-8-GiB evidence:** None. It is likely small enough for an index-only
probe, but the 1.87-million-spectrum index must be measured before use.

**Can it create new structures?** No. It only reranks candidates already in a
structure pool.

**Verdict:** **Reject as a positive Class-3 move.** Keep only as a negative
control. This directly contradicts the assumption that ordinary spectral
neighbor transfer will help the timsTOF test domain.

### 4. Instrument-conditioned encoder / world model

**Primary URL:**
<https://github.com/frapercan/casmi26/commit/2c3f4fc2f8774fbfdb14c98f8aa1e5c811901157>  
**Implementation branch:**
<https://github.com/frapercan/casmi26/tree/e005-inst>  
**Pre-registration:**
<https://github.com/frapercan/casmi26/blob/main/registry/explorations/E005.json>  
**Release date:** 2026-11-10.

**What is new:** E005 freezes an instrument-conditioned ranking experiment:
the spectrum encoder receives an instrument-class condition in the precursor
token, and the forward world model receives a FiLM-style instrument condition.
The intended comparison includes a timsTOF-conditioned arm, an
Orbitrap/QTOF-conditioned arm, and an "all queries as Orbitrap" control.

**Code and weights:** The code changes exist on the `e005-inst` branch, but no
public checkpoint or run result was found. The repository has no license.

**License:** No repository license. The branch is not a distributable asset.

**Exact inputs:**

- MS/MS spectrum, precursor token, and m/z/intensity peaks.
- Instrument class: timsTOF, Orbitrap, QTOF, trap, or other.
- Candidate structure representations used by the ranker.
- World-model conditioning during scoring.

**Training corpus provenance:** Competition training data, including the
Enveda subset. The author's own registry warns that all library timsTOF data
are Enveda-180 and therefore carry a drug-like chemistry confound.

**NIST status:** **UNCERTAIN.** No NIST-free manifest or explicit exclusion
statement was supplied.

**Reported metrics:** None. The experiment was frozen before training, and the
later public proposal states that E005 was stopped at step 18,400 without a
resume. Do not report this as a successful timsTOF fine-tune.

**Parameter count / download size:** The base model described in the same
public repository is about 18.5M trainable parameters. The exact E005
conditioning overhead and checkpoint size are not published.

**Sub-8-GiB evidence:** None. The small base model is plausible on the
3060, but instrument conditioning and the evaluation batch size were not
measured under the hard cap.

**Can it create new structures?** No. It ranks candidates; it is a candidate
reranker or a component for one.

**Verdict:** **Unfinished, UNCERTAIN.** Useful only as a gated reranker
experiment, not as evidence that timsTOF fine-tuning works.

### 5. MassBank to PubChem refreshed candidate index

**Primary URL:** <https://doi.org/10.5281/zenodo.24100740>  
**Record:** <https://zenodo.org/records/24100740>  
**Supporting code:**
<https://gitlab.com/uniluxembourg/lcsb/eci/pubchem/-/tree/master/massbank_eu>  
**Release date:** 2026-11-10.

**What is new:** A refreshed MassBank EU snapshot mapped to PubChem
substances. The main summary file is 106,112,311 bytes; the unique-substance
CSV is 4,395,031 bytes. The record contains spectra, structures, InChIKeys,
adducts, instrument/ionization metadata, collision-energy fields, and top five
peaks.

**Code and weights:** The GitLab script exists to generate the mapping. The
GitLab project declares no license. The Zenodo record is data, not a model.

**License:** The Zenodo record is CC BY 4.0, but the exported rows retain
per-record MassBank licenses. Measured row counts:

- CC BY: 72,073
- CC BY-SA: 23,543
- CC0: 7,019
- CC BY-NC-SA: 33,476
- CC BY-NC: 8,432
- CC BY-NC-ND: 149

**Exact inputs and outputs:** Input is a MassBank record plus its PubChem
substance mapping; output is a candidate structure plus spectral metadata.
There is no spectrum-to-structure model.

**Training corpus provenance:** 144,692 spectra and 20,925 unique substances.
Against the existing local `artifacts/massbank_all.parquet`:

- 59,949 new accessions.
- 9,388 new InChIKey14 values.
- 291 rows whose instrument text contains timsTOF.
- 31 new timsTOF rows, all CC BY, covering 28 keys.
- Restricting new rows to CC BY, CC BY-SA, and CC0 leaves 34,057 rows and
  7,206 new InChIKey14 values.

**NIST status:** No literal standalone "NIST" token was found in the exported
summary fields by a case-insensitive token audit, but the upstream record
provenance and the mixed-license set are not independently proven NIST-free.
Strict-gate status is **UNCERTAIN** until per-record source checks are done.

**Reported metrics:** None. It is a library snapshot, not a benchmark paper.

**Parameter count / download size:** Zero parameters. The main CSV is about
101 MiB, the unique-substance CSV is about 4.2 MiB, and the full-substance CSV
is about 5.2 MiB. No model download.

**Sub-8-GiB evidence:** No model, so the cap applies to the data index. The
CSV itself is small, but a peak-index build was not measured. Require a
measured peak RSS below 8 GiB before integration.

**Can it create new structures?** No. It can only add known structures to a
candidate pool and provide spectra for retrieval.

**Verdict:** **Useful cheap candidate-coverage audit only after license and
provenance filtering.** Do not present it as a new generator.

### 6. Post-cutoff journal and data leads that do not qualify

| Lead | Date | What was released | Why it does not qualify |
|---|---:|---|---|
| Mueller and Hopfgartner, "Three-dimensional mass spectral libraries..." DOI `10.1007/s00216-026-06913-4` | 2026-11-11 | CC BY 4.0 paper; 40 standards plus 9 plasma standards; collision-energy profiles from 10 to 115 eV | Data are available only on request, no code or model, acquisition requires APPI/ESI with collision-energy stepping, no downloadable library or candidate generator. |
| Gated TIMS-FTICR bio-oil paper DOI `10.1021/jasms.6c00284` | 2026-11-11 | Analytical method paper | No small-molecule MS/MS generator, no code, no weights, and the instrument setup is not available in the fixed CASMI data. |
| ETPlib DOI `10.5281/zenodo.22960106` | 2026-11-10 | CC BY 4.0 suspect spectral library | Files are embargoed until 2027-11-10; hidden data volume is 5,030,655 bytes. Only precursor SMILES and ETP formula/name annotations are promised; ETP structures are not generally released. |
| EAD accumulation-time record DOI `10.5281/zenodo.24135916` | 2026-11-11 | Raw ZenoTOF EAD/CID data, CC BY 4.0 | Acquisition-rule study. No model, no code, no candidate generation, and the spectra are not the fixed CASMI inputs. |
| `computational-metabolomics/msbuddy` HF model | 2026-11-10 | Apache-2.0 packaged formula model | Formula-only; already audited. No new structure generator or candidate reranker. |
| `frapercan/casmi26` commit `c10730d...` | 2026-11-12 | Public design note for conservative novelty-gated guesses and rank-2-to-25 overlays | No license, no public checkpoint, no run result. The author estimates only +0.0005 to +0.0015 and explicitly says nothing was launched. This is a hypothesis, not evidence. |

## Excluded prior methods and date audit

The requested exclusions were checked for post-cutoff changes. No commit or
release after 2026-11-09 was found for the following:

- FRIGID
- MS-GPT
- MARLIN
- TTT-MSMS
- MS-BART
- MS2Forge
- FIDDLE
- Spec2Formula
- JESTR

MSFlow (February 2026) and SpecTUS (July 2026) are pre-cutoff; MSFlow's paper
also conflicts with its repository license, and SpecTUS is EI-only with final
NIST20 weights unavailable. They are not re-audited here.

The existing reports already establish the NIST/NPLIB1 provenance failures for
MassSpecGym-trained and NPLIB1-trained checkpoints. No post-cutoff release
removes those failures.

## Ranked experiment shortlist

Only experiment 4 is approved as a core expensive run. Experiment 5 is a
watch item and must not consume GPU time until its release gate passes.

### 1. Tail-only novelty injection

**Cost:** Cheap CPU; no new model or large data download.  
**Input:** Existing valid 25-SMILES lists plus existing analog, fragment-edit,
or vocabulary generators.  
**Rule:** Preserve ranks 1 through 19. Only replace or fill ranks 20 through
25 with new, mass-consistent, formula-consistent, RDKit-valid,
tautomer-standardized InChIKey14-deduplicated candidates.

**Accept gate:**

- Every submitted candidate parses with RDKit and is unique after the
  evaluator's tautomer-standardized InChIKey14 normalization.
- Each list has at most 25 entries and every precursor mass is within 10 ppm.
- On both timsTOF seed-0 and seed-1 key-disjoint splits, the paired MRR@25
  delta has a 95% bootstrap lower bound of at least 0, and at least one new
  exact InChIKey14 hit is added on each split.
- MassBank key-disjoint splits A and B show no MRR@25 regression.
- No NIST or unresolved-provenance candidate is injected.

**Reject gate:** Any split regression, zero new exact hits on either
timsTOF split, any invalid/deduplicated candidate, any change above rank 20,
or any NIST-gated source.

### 2. Grammar and mass-shell pass over existing generator outputs

**Cost:** Cheap CPU; no Gemma 4 run and no new download.  
**Input:** The existing analog/fragment/vocabulary generator outputs and the
precursor mass or candidate formula.

**Accept gate:**

- 100% of emitted strings are RDKit-valid and deduplicated after InChIKey14
  normalization.
- Every retained candidate satisfies the mass-shell rule at 10 ppm, or the
  exact candidate formula when a formula is supplied.
- On both timsTOF key-disjoint splits, paired MRR@25 does not regress and at
  least one exact candidate is newly recovered or strictly moved upward
  without losing any previously recovered query.
- No source with unresolved NIST provenance is used.

**Reject gate:** Any parse failure, any timsTOF split regression, no new
recovered or improved exact key, or a grammar pass that changes the candidate
order without paired evidence.

### 3. Filtered MassBank timsTOF coverage audit

**Cost:** Cheap to moderate; 106 MiB download, no model.  
**Unique advantage:** 31 new CC BY timsTOF records and 28 new timsTOF keys
over the local 84,959-spectrum MassBank snapshot.

**Preconditions:** Use only per-record CC BY, CC BY-SA, or CC0 rows; reject
any row with unresolved NIST linkage; keep all query and gallery keys disjoint
from every evaluation split.

**Accept gate:**

- Adds at least one new exact InChIKey14 hit on timsTOF seed 0 and at least one
  on seed 1, or at least two new exact hits across the union with at least one
  on each seed.
- MRR@25 does not regress on either timsTOF split or either MassBank
  key-disjoint split.
- Measured peak process RSS stays below 8 GiB with batch size 1.

**Reject gate:** No new exact key, only formula or mass-window coverage, any
non-permissive row, any proven NIST or NIST-derived record, any split
regression, or peak RSS at or above 8 GiB.

### 4. Small timsTOF-native listwise reranker over arbitrary candidates

**Cost:** Expensive: one RTX 3060 training run plus batch-1 evaluation. This
is the first of at most two expensive experiments.  
**Input:** Existing spectrum embeddings or peak encoder, precursor/adduct
features, and arbitrary candidate structures from the existing generator or
candidate pool. Candidate descriptors may include Morgan fingerprints,
formula/mass, and InChIKey14 identity. No new large download.

**Accept gate:**

- On both timsTOF seed-0 and seed-1 key-disjoint splits, the paired MRR@25
  delta has a 95% bootstrap lower bound strictly greater than 0.
- Recall@25 or exact candidate coverage does not fall on either split.
- MassBank key-disjoint splits A and B do not regress.
- Peak process RSS is below 8 GiB in a measured batch-1 run.
- The gain is not explained by train-membership or library-popularity leakage.

**Reject gate:** Either timsTOF split is non-positive or its confidence
interval includes zero; coverage falls; either MassBank split regresses;
peak RSS is at least 8 GiB; provenance is unresolved; or the model only reranks
structures from a fixed library.

### 5. Conditional OmniSpecGen release test

**Status:** Watch item, not runnable on 2026-11-12. It would consume the second
expensive-experiment slot only if the following gates pass.

**Preconditions:**

- Public code and weights with an explicit usable license.
- A public training-corpus manifest that excludes NIST and NIST-derived data.
- A documented input schema including precursor m/z plus MS/MS, and a clear
  timsTOF preprocessing path.
- Published exact metrics plus a reproducible inference command.
- Measured batch-1 peak RSS below 8 GiB on the RTX 3060.

**Accept gate after preconditions:** It must add at least one new exact
InChIKey14 hit on both timsTOF key-disjoint splits without reducing MRR@25 or
candidate coverage, and must run with no hidden download or online service.

**Reject gate:** Missing code/weights, unknown or NIST-linked corpus,
unmeasured memory, no exact timsTOF evidence, any split regression, or a
dependency that exceeds the 8 GiB process cap.

## Post-audit local follow-up: sodium-salt coverage

After the literature audit, a local candidate-coverage experiment found a
distinct failure mode that no generator or reranker addressed: three Class-3
proxy truths are sodium salts with formulas outside the formula-channel top-25.
A compact 1,145-structure subset of COCONUT November 2026, filtered to exactly
one sodium atom, was injected only into ranks 20-25 under a 2 ppm mass gate.

On the 31-case end-to-end proxy export this moves Recall@25 from `5/31` to
`8/31` and MRR@25 from `0.057943` to `0.062705` (paired `+0.004762`, 95% CI
`[0, +0.010983]`). No hit is lost and ranks 1-19 are unchanged. The same rule
is an exact no-op on MassBank splits A/B and timsTOF seeds 0/1; timsTOF seed 2
has one eligible sodium candidate but no rank change.

This is a targeted coverage fix, not a public generator result and not a
leaderboard claim. The compact dataset has not been published and the built
notebook has not been run on Kaggle. See `docs/c3-sodium-salt-tail.md`.

## Sources

- OmniSpecGen forum: <https://openreview.net/forum?id=Z98FvFm6Qp>
- OmniSpecGen author listing: <https://mtakac.com/Publications>
- CTRL-CFG forum: <https://openreview.net/forum?id=cfImU3X4f7>
- CTRL-CFG paper: <https://starai.cs.ucla.edu/papers/MaeneTPM26.pdf>
- CTRL-CFG publisher metadata:
  <https://web.cs.ucla.edu/~guyvdb/publications/browse.php?bib=guyvdb.bib&key=MaeneTPM26>
- E004 result:
  <https://github.com/frapercan/casmi26/commit/b6192f608b6baa53c76f07727a5b845ee90d4f94>
- E004 registry:
  <https://github.com/frapercan/casmi26/blob/main/registry/explorations/E004.json>
- E005 pre-registration:
  <https://github.com/frapercan/casmi26/commit/2c3f4fc2f8774fbfdb14c98f8aa1e5c811901157>
- E005 code branch:
  <https://github.com/frapercan/casmi26/tree/e005-inst>
- E005 registry:
  <https://github.com/frapercan/casmi26/blob/main/registry/explorations/E005.json>
- Post-cutoff CASMI proposal:
  <https://github.com/frapercan/casmi26/commit/c10730d6618728c3ac567624167adb45f33fbe0a>
- MassBank snapshot:
  <https://zenodo.org/records/24100740>
- MassBank export code:
  <https://gitlab.com/uniluxembourg/lcsb/eci/pubchem/-/tree/master/massbank_eu>
- Three-dimensional collision-energy library:
  <https://doi.org/10.1007/s00216-026-06913-4>
- Gated TIMS-FTICR paper:
  <https://doi.org/10.1021/jasms.6c00284>
- ETPlib:
  <https://zenodo.org/records/22960106>
- EAD accumulation-time data:
  <https://zenodo.org/records/24135916>
- msbuddy model card:
  <https://huggingface.co/computational-metabolomics/msbuddy>
