# Class-3 unlabeled timsTOF data and coverage audit

Research date: 2026-11-12

Scope: CASMI-2026 Class 3, candidate and parent coverage for timsTOF MS/MS.
This report is a delta audit, not another broad external-asset survey. The
completed surveys in `class3-coverage-research-2026-11-12b.md`,
`class3-methods-research-2026-11-12.md`, `external-ms-data-search.md`, and
`kaggle-external-data-research.md` are treated as prior work.

Evidence labels:

- **VERIFIED**: stated by a primary release, repository, API, or paper.
- **MEASURED**: counted from the released file or archive during this audit.
- **INFERENCE**: engineering judgment from the verified evidence.

## Direct answer

**Yes, additional legitimate public unlabeled timsTOF data exist.** The best
new source is the patRoon 3.0 evaluation release: six Bruker timsTOF Pro 2
runs with 67,523 MS2 precursor spectra, a CC BY 4.0 data license, searchable
centroid mzML, and no structure table. Several CC0 MassIVE datasets add
another 23,956 to 152,494 repository-reported spectra, although their counts
are not MS2-only unless audited.

**No, those datasets do not directly add Class-3 structure labels or new
parent structures.** They can support representation learning or spectral
vocabulary adaptation, which may improve selection from the existing frozen
parent gallery. They cannot raise the reachability ceiling imposed by that
gallery and the current fragment editors. Any claim of increased exact
candidate coverage remains an experiment, not a verified transfer result.

**Enveda-180 is not the missing unlabeled corpus.** Its latest public release
is a genuinely timsTOF, CC BY 4.0 library, but it is fully structure-labeled
and its competition slice is already a major part of `train.parquet`.
Re-ingesting it as a new supervised corpus is not justified.

**TIMS-Bench is relevant but is not a clean corpus.** Its archive contains
ten public TIMS studies, but also an explicit NIST SRM ground-truth set and a
NIST reference-library file. The strict NIST rule excludes the bundle and its
derived annotation or embedding products.

**Final recommendation:** run one bounded, CPU-first experiment:
retrain Spec2Vec from scratch on patRoon's unlabeled timsTOF spectra, fuse its
top parents with the existing DreaMS parents, and keep the current fragment
editors unchanged. Stop if held-out parent recall does not improve. Do not
ingest TIMS-Bench, GeMS-A10, or a large mixed repository wholesale. If the
objective is guaranteed new parent structures rather than better use of the
existing gallery, no amount of additional unlabeled data is justified.

## 1. Enveda released data and the timsTOF subset

### Latest Enveda-180 release

**VERIFIED**

- Record: [Enveda-180, latest Zenodo revision](https://zenodo.org/records/21346580)
  and [concept DOI](https://doi.org/10.5281/zenodo.20436850).
- Latest record DOI: `10.5281/zenodo.21346580`.
- Publication date: 2026-07-13; record created/updated 2026-07-14.
- Version history: first public version 2026-05-29, second version 2026-07-06,
  latest revision 2026-07-13.
- Data license: CC BY 4.0. Code license: MIT.
- Code: [enveda/enveda-180](https://github.com/enveda/enveda-180), pinned at
  commit `2fb7a301470d3ead68769e07bdf736749f67182f`.
- Paper DOI: [10.26434/chemrxiv.15004319/v1](https://doi.org/10.26434/chemrxiv.15004319/v1).
- `enveda-180-filtered.parquet.gz`: 366,300,248 bytes, MD5
  `8a802a360735c9c330c5a1fbf75f00f2`.

**MEASURED** from the released filtered Parquet:

- 1,175,202 spectra and 184,944 unique full structures.
- 921,935 positive-mode and 253,267 negative-mode spectra.
- Every row reports `instrument = Bruker timsTOF Pro 2` and
  `instrument_type = Q-TOF`.
- Every row has a SMILES, full InChIKey, formula, adduct, precursor, peaks,
  collision energy, retention time, and CCS. It is a labeled library, not an
  unlabeled release.

The current competition corpus is also timsTOF-heavy. A local audit of
`train.parquet` (SHA-256
`9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98`)
found:

- 2,539,608 total spectra.
- 1,153,785 `enveda-180` spectra and 1,184 `enveda-np-examples` spectra.
- 1,154,969 timsTOF spectra in total, all from those two Enveda sources.

The competition data page is the
[official CASMI-2026 data source](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data).

**INFERENCE:** Enveda-180 is valuable as an instrument-matched, labeled
external source, but it is not an "additional unlabeled corpus." It can be
deliberately stripped of labels for self-supervised adaptation, but its
chemistry is largely Enamine/drug-like and it overlaps heavily with the
competition train. The earlier supervised Enveda experiment already showed
improved mass calibration without exact Class-3 hits
([project measurement](enveda-external-experiment.md)); repeating that path is
not a new coverage experiment.

**Decision:** do not re-run supervised Enveda ingestion for coverage. Use
Enveda only if a label-free CE/adduct consistency experiment needs
instrument-matched paired spectra, and exclude held-out query molecules from
the adaptation split.

## 2. Additional public unlabeled timsTOF spectra

### 2.1 patRoon 3.0 evaluation data: strongest new source

**VERIFIED**

- Record: [patRoon 3.0 evaluation and demonstration data](https://zenodo.org/records/19492366).
- DOI: `10.5281/zenodo.19492366`.
- Release date: 2026-04-24.
- License: CC BY 4.0.
- `brukerEff.zip`: 1,309,254,409 bytes, MD5
  `752099a7ed8d0317a59b446ab4cb7063`.
- The record describes spiked wastewater-treatment-plant effluent and blank
  samples acquired on a Bruker timsTOF Pro 2.0.

**MEASURED** from the ZIP manifest and Bruker `analysis.tdf` tables:

- Six raw `.d` runs, six centroid mzML files, and six additional ion-mobility
  mzML files.
- The six centroid mzML files total about 558 MB and are individually about
  88-97 MB uncompressed.
- The six `Precursors` tables contain 67,523 MS2 precursor spectra:
  10,925; 11,119; 11,068; 11,233; 11,668; and 11,510 per run.
- The visible archive structure contains raw data and mzML derivatives only;
  it exposes no structure-level or spectrum-level SMILES/InChIKey table.

Primary download:
<https://zenodo.org/api/records/19492366/files/brukerEff.zip/content>

**INFERENCE:** this is a good domain-adaptation corpus. It is instrument
matched, has searchable centroid MS2, and is small enough to stream one run at
a time. Its chemical domain is environmental rather than drug-like, and it has
no structure truth. No NIST material is disclosed in the record, but that is
an absence of disclosure rather than a formal NIST-free certification.

**Decision:** use as the primary unlabeled external corpus for one
representation/vocabulary adaptation experiment.

### 2.2 MassIVE public timsTOF studies

All records below are public without a paid account. MassIVE reports a total
spectrum count, but does not split that field into MS1 and MS2. Treat the
numbers as repository-reported totals, not MS2-only counts.

| Record | Date | Instrument | License | Verified file/count facts | Label status | Decision |
|---|---|---|---|---|---|---|
| [MSV000089284](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000089284), DOI [`10.25345/C5BK16T1K`](https://doi.org/10.25345/C5BK16T1K) | DOI published 2022; record created 2022-04-20 | Bruker timsTOF Pro | CC0 1.0 | 73 files, 1.26 GB; manifest exposes 36 distinct mzML files; 54,814 repository-reported spectra | No structure labels; Riccia liverwort samples | Secondary natural-product diversity |
| [MSV000090052](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000090052), DOI [`10.25345/C5QV3C76C`](https://doi.org/10.25345/C5QV3C76C) | DOI published 2022; record created 2022-08-01 | Bruker timsTOF fleX | CC0 1.0 | 63 files, 1.29 GB; two distinct mzML runs; 23,956 repository-reported spectra | No structure labels; Komagataella phaffii metabolite samples | Small calibration set only |
| [MSV000101043](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000101043), DOI [`10.25345/C5154F318`](https://doi.org/10.25345/C5154F318) | DOI published 2026; record created 2026-03-05 | Bruker timsTOF fleX | CC0 1.0 | 100 files, 57.96 GB; manifest exposes 33 distinct mzML files; 152,494 repository-reported spectra | No structure labels; Streptomyces secondary metabolomes | Use at most 3-6 runs in a later diversity arm |

**VERIFIED:** none of these three records names a NIST sample, NIST reference
material, or NIST-derived library in its public description.

**INFERENCE:** `MSV000089284` and `MSV000090052` are small enough to test
ingestion and overlap handling, but their biological/natural-product domain is
a different kind of mismatch from Enveda. `MSV000101043` has useful
secondary-metabolite diversity, but the full 58 GB should not be loaded or
processed for a first pass.

### 2.3 A useful timsTOF plant benchmark, but not first choice

The MassIVE record
[MSV000090327](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000090327)
is a CC0, timsTOF fleX Piper-plant study with 2,054 files and a 21.68 GB
repository size. The TIMS-Bench MZmine harmonization contains 41,609 feature
rows, of which 16,325 have assigned MS2 spectra. That is a processed feature
count, not a raw spectrum count.

**INFERENCE:** it is legitimate unlabeled timsTOF data, but it is larger and
less convenient than patRoon for a first experiment and more chemically
specialized than the MassIVE natural-product sets. Keep it as a reserve
corpus, not part of the initial run.

## 3. Sources that must not be treated as clean corpora

### 3.1 TIMS-Bench

**VERIFIED**

- [TIMS-Bench v1.0.0 data](https://zenodo.org/records/20816379), DOI
  `10.5281/zenodo.20816379`, released 2026-06-23, CC BY 4.0.
- [Code](https://github.com/enveda/tims-bench), Apache-2.0.
- The single ZIP is 9,122,277,960 bytes with MD5
  `89c87d04ffe2d2314f0ed474c2e11e8d`.
- The record includes ten public TIMS datasets, three ground-truth datasets,
  and a reference-library directory.
- The ground-truth list explicitly includes `NIST_SRM`; the library directory
  includes `nist_srm_spikein_lib.pq` and a shared
  `all_sorted_library_spectra.parquet` of about 2.2 GB.

**Decision:** exclude the TIMS-Bench bundle from training, retrieval, and
filter selection. Exclude its annotation and DreaMS-embedding products because
the NIST-free provenance of the complete reference library is not stated.
Individual raw/harmonized public dataset directories can be traced back to
their upstream MassIVE records, but that provides no unique advantage over
downloading the clean upstream record directly.

### 3.2 MassIVE NIST SRM timsTOF records

[MSV000084402](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000084402)
is a timsTOF Pro dataset explicitly described as NIST1950 SRM samples. Its
license is CC0, but the strict policy is about NIST provenance, not copyright.
Its TIMS-Bench MZmine harmonization has 11,227 feature rows and 1,890 assigned
MS2 features.

**Decision:** exclude.

### 3.3 MetaboLights MTBLS12332

**VERIFIED**

- [MTBLS12332](https://www.ebi.ac.uk/metabolights/MTBLS12332), public
  2025-08-11, revision 1.
- License: EMBL-EBI Terms of Use.
- Raw release: 1,252 Bruker `.d.zip` runs across positive/negative HILIC and
  reversed-phase assays.
- Instrument and method: Elute UHPLC coupled to a Bruker timsTOF Pro in PASEF
  mode.
- The study's MetaboLights protocol says annotation searched Bruker MetaboBASE,
  Bruker NIST 2020, MS-DIAL authentic-standard libraries, and HMDB.

The raw spectra are experimental, but the released annotation workflow is
NIST-dependent. Using only the raw `.d` files would require re-centroiding and
re-annotation from scratch and would still not supply structure labels.

**Decision:** quarantine. Do not use the MAF annotations or any filtered
feature table. A raw-only rescue is possible but is not the cheapest first
experiment.

### 3.4 Metabolomics Workbench ST002402

**VERIFIED**

- [ST002402](https://www.metabolomicsworkbench.org/data/DRCCMetadata.php?StudyID=ST002402),
  released 2023-01-04, version 1.
- License: CC BY-NC-ND.
- 964 samples.
- Sample factors include `NIST Human Plasma`.

**Decision:** exclude because the study includes NIST reference material and
the ND license is incompatible with deriving and redistributing a modified
training corpus without separate review.

### 3.5 GeMS-A10

**VERIFIED**

- [GeMS-A10 converted to MGF](https://zenodo.org/records/19980668), published
  2026-05-02, MIT declared.
- 24 zstd-compressed MGF parts, about 21.35 GB compressed.
- 23,517,534 source rows and 22,033,827 unique MS2 spectra after SPLASH
  deduplication.
- The release explicitly omits polarity and instrument identity.

**INFERENCE:** this is useful for broad unlabeled pretraining, but it is not a
timsTOF-focused corpus and does not resolve the Class-3 parent bottleneck.
Use it only in a later arm after the small timsTOF-specific experiment has
shown a measurable parent-recall gain.

## 4. What unlabeled data can and cannot change

Let `G` be the frozen structure-bearing parent gallery and let `E` be the
existing fragment editors. For a query `q`, the exact Class-3 candidate set is
still bounded by `Reach(G, E, q)`.

Unlabeled spectra can change the representation used to rank `G`. They cannot
add a structure to `G`, expand the fragment vocabulary in `E`, or create a
structure-labeled parent that was absent from all allowed libraries. Therefore:

- **Parent-retrieval coverage** can in principle improve.
- **Candidate-generation exact coverage** can improve only indirectly, when a
  better parent is selected for the existing editor.
- **Reachability coverage** cannot improve without new structures, a new
  generator, or a larger editing vocabulary.

This distinction is essential. A successful unlabeled-data run is evidence
for better retrieval from the current gallery, not evidence that the gallery
has been expanded.

## 5. Recommended reproducible experiment

### 5.1 Experiment name

`C3-UNLAB-TIMS-01`: label-free timsTOF vocabulary adaptation followed by
parent fusion and unchanged fragment editing.

### 5.2 Inputs and split

1. Use patRoon `brukerEff` centroid mzML only. Do not use the raw `.d` files in
   the first pass.
2. Extract MS2 spectra with precursor m/z, precursor charge when present,
   collision energy when present, and fragment m/z/intensity. Keep at most 100
   fragment peaks per spectrum.
3. Keep the external corpus unlabeled. Do not attach SMILES, InChIKeys,
   formulas, or sample-derived compound identities.
4. Use the existing timsTOF seed splits and Class-3 proxy only for evaluation.
   Keep truth keys, truth structures, and truth masses in a separate evaluator
   process that is not imported by the inference process.
5. Build a common exclusion set from:
   - every held-out timsTOF query and gallery key;
   - the Class-3 proxy;
   - all already audited competition evaluation unions;
   - any exact spectral overlap found by SPLASH or a documented binned-peak
     hash.
6. Use the visible test file only as an inference query set. It may expose
   `molecule_id`, `spectrum_id`, precursor, adduct, peaks, and acquisition
   columns. It must never expose recovered truth keys or recovered neutral
   masses.

### 5.3 Arms

| Arm | Representation | Training data | Purpose |
|---|---|---|---|
| A | Existing DreaMS embeddings | Existing allowed competition gallery | Frozen baseline |
| B | Spec2Vec trained from scratch | patRoon unlabeled timsTOF MS2 only | Pure external-domain test |
| C | Spec2Vec trained from scratch | patRoon plus allowed unlabeled gallery spectra | Gallery-domain test |
| D | Reciprocal-rank fusion of A and B/C | No additional labels | Test whether the improvement is complementary |

Spec2Vec is the first choice because its official training path needs spectra,
not structures. The API creates a `SpectrumDocument` from peak m/z values and
learns fragment co-occurrence with Word2Vec. The official README demonstrates
from-scratch training with `train_new_word2vec_model`, iterations
`[10, 20, 30]`, and `allowed_missing_percentage=5.0` at scoring time:
<https://github.com/iomega/spec2vec>.

Use the code and package from the official repository. Do not start from the
pre-trained GNPS AllPositive model for the strict arm; train from scratch on
the NIST-audited unlabeled corpus.

### 5.4 Candidate procedure

1. For every held-out query, retrieve the top 64 gallery parents with DreaMS
   and the top 64 with the new Spec2Vec model.
2. Fuse the two ranked lists with reciprocal-rank fusion.
3. Keep exactly eight parents per molecule.
4. Run the existing manual two-step and one-cut fragment editors without
   changing their vocabulary.
5. Gate products using neutral mass derived only from the visible precursor
   m/z and visible adduct. Use a 10 ppm window.
6. Sanitize with one pinned RDKit version, deduplicate by tautomer-standardized
   InChIKey14, and cap the final list at 25 candidates.

### 5.5 Measurements

Report all of the following before looking at any hidden-test result:

- Parent Recall@8, @25, and @64 on the held-out timsTOF splits.
- Exact generated coverage after the unchanged editors.
- MRR@25 and paired confidence intervals by molecule.
- Number of parents newly gained and lost versus arm A.
- Median candidate count and valid-candidate rate.
- Peak process RSS and GPU memory for each arm.
- Overlap rate between adaptation spectra and every evaluation split.

### 5.6 Success and stop gates

Proceed beyond the seed-0 pilot only if:

- Parent Recall@8 or @25 improves on seed 0 by at least two absolute
  percentage points over arm A; and
- The exact generated coverage does not lose more than one existing hit; and
- The result is not explained by exact spectrum overlap.

Then repeat on seeds 1 and 2. A full promotion requires:

- an exact-coverage gain on at least two of three seeds;
- no seed losing more than one hit;
- a paired MRR result that does not regress; and
- peak RSS below 7.5 GiB with a hard abort at 8 GiB.

If the seed-0 pilot does not improve parent recall, stop. Do not compensate by
adding more unlabeled repositories; the problem is then the gallery/editor
ceiling, not corpus volume.

## 6. Resource estimate

The estimates below separate verified sizes from engineering estimates.

| Item | Verified fact | Inference or gate |
|---|---|---|
| patRoon download | 1.31 GB ZIP; six centroid mzML files total about 558 MB | Stream one run; do not keep all raw and derived files in memory |
| patRoon MS2 count | 67,523 MS2 precursors across six runs | Enough for a CPU vocabulary adaptation pilot |
| Spec2Vec package | Official GNPS model assets total about 286 MB; from-scratch training needs no model download | CPU-only; estimated 2-4 GiB RSS for 67k spectra with a 100-peak cap |
| Parent retrieval | Existing [multi-spectrum proxy](class3-coverage-research-2026-11-12b.md) previously measured 1.52 GiB peak RSS and 19m15s | Reuse that measured path; add only the new model-loading cost |
| DreaMS embeddings | Existing TorchScript model is about 468 MB; current pipeline uses batch 16 | Frozen inference should fit 12 GB VRAM; no DreaMS fine-tuning in this experiment |
| Full MassIVE `MSV000101043` | 57.96 GB and 33 mzML files | Do not process wholesale; sample 3-6 runs only if arm B succeeds |
| TIMS-Bench | 9.12 GB bundle with NIST content | Do not extract as a training corpus |

Every run must record peak RSS with `resource.getrusage` and CUDA peak memory
from PyTorch. Abort at 7.5 GiB process RSS or 11.5 GiB VRAM. No primary source
establishes sub-8-GiB RSS for a full DreaMS fine-tune, so do not fine-tune the
116M-parameter backbone in this first experiment.

## 7. Leakage checks

The experiment is invalid if any of the following occurs:

- The inference process can read InChIKey, SMILES, formula, truth neutral mass,
  hidden labels, or recovered test keys.
- Spec2Vec or any adapter is trained on visible-test spectra or on a held-out
  query's spectra.
- A truth-derived parent list is used as a candidate source.
- A parent is added because its structure is already known from the evaluator.
- The external corpus overlaps an evaluation spectrum and is not removed or
  reported separately.
- Mass is computed from a truth formula or truth neutral mass rather than the
  visible precursor/adduct.
- Candidate filters or checkpoints have undisclosed NIST provenance.
- Candidate and query structures are canonicalized under different RDKit or
  InChI versions.

Before launching:

- freeze the data SHA-256, model package version, source commit, RDKit version,
  and random seed;
- compute the overlap report first;
- keep the evaluator in a separate process;
- write the candidate output before loading any truth table;
- store a hash of the candidate output so the evaluation cannot alter it.

## 8. Final recommendation

1. **Run `C3-UNLAB-TIMS-01` once, using patRoon only.**
   It is the only new public corpus that combines exact timsTOF domain,
   searchable centroid MS2, manageable size, permissive CC BY 4.0 terms, and no
   disclosed NIST dependency.

2. **Add MassIVE `MSV000089284` and `MSV000090052` only as an ablation.**
   They are useful if patRoon alone is too narrow or overfits its wastewater
   chemistry. Verify exact overlap and MS2-only counts before use.

3. **Do not use the TIMS-Bench bundle or its derived annotations and
   embeddings.** The archive contains NIST SRM truth and a NIST library file,
   and its shared library's complete NIST-free provenance is not established.

4. **Do not re-run supervised Enveda ingestion for Class-3 coverage.**
   Enveda-180 is already the dominant timsTOF portion of the competition train,
   and the earlier external-data experiment did not produce exact hits.

5. **Do not integrate GeMS-A10 or full `MSV000101043` now.**
   They add volume and domain breadth without solving the structure-label
   limitation. Reconsider only after a small timsTOF adaptation run shows a
   real parent-recall gain.

6. **If the requirement is new structures rather than better retrieval, stop
   searching for more unlabeled data.** The next justified direction is a
   structure-generating or fragment-vocabulary method, with the same truth
   escrow and resource gates. Additional unlabeled spectra alone cannot create
   new parent structures.

## Primary sources

Enveda and CASMI:

- [Enveda-180 latest record](https://zenodo.org/records/21346580)
- [Enveda-180 concept DOI](https://doi.org/10.5281/zenodo.20436850)
- [Enveda-180 code](https://github.com/enveda/enveda-180)
- [Enveda-180 paper](https://doi.org/10.26434/chemrxiv.15004319/v1)
- [CASMI-2026 competition data](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data)

Unlabeled timsTOF:

- [patRoon 3.0 evaluation data](https://zenodo.org/records/19492366)
- [MassIVE MSV000089284](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000089284)
- [MassIVE MSV000090052](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000090052)
- [MassIVE MSV000101043](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000101043)
- [MassIVE MSV000090327](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000090327)

Method:

- [Spec2Vec code and training examples](https://github.com/iomega/spec2vec)
- [Spec2Vec pre-trained model record](https://zenodo.org/records/4173596)
- [Spec2Vec paper](https://doi.org/10.1371/journal.pcbi.1008724)

Excluded or quarantined:

- [TIMS-Bench data](https://zenodo.org/records/20816379)
- [TIMS-Bench code](https://github.com/enveda/tims-bench)
- [MassIVE MSV000084402, NIST1950 SRM](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000084402)
- [MetaboLights MTBLS12332](https://www.ebi.ac.uk/metabolights/MTBLS12332)
- [Metabolomics Workbench ST002402](https://www.metabolomicsworkbench.org/data/DRCCMetadata.php?StudyID=ST002402)
- [GeMS-A10 MGF](https://zenodo.org/records/19980668)
