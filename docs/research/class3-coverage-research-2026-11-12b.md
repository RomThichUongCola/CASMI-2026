# Class-3 coverage research, 2026-11-12b

Research date: 2026-11-12  
Current score: `0.487`; leaderboard results cited elsewhere are still pending.  
Scope: candidate recall and coverage for Class 3 on timsTOF spectra.

Status: research only. No submission, notebook, overlay, model, or candidate
code was modified.

## Hard gates

- NIST and NIST-derived spectra, filters, code weights, and fine-tuned models
  are excluded.
- The visible test path may use `molecule_id`, `spectrum_id`, peaks,
  `precursor_mz`, `adduct`, and other visible acquisition columns. It must not
  use a recovered truth key or truth neutral mass.
- The output is one list of 1-25 unique, valid SMILES per molecule.
- The full process tree must stay below 8 GiB.
- Formula reranking is already implemented and measured as neutral on timsTOF
  seeds, so it is not treated as the missing coverage mechanism.

## Bottom line

| Rank | Experiment | Expected value | Feasibility | Decision |
|---:|---|---|---|---|
| 1 | Per-molecule consensus over per-spectrum and per-adduct candidate lists | High | High | Recommended now |
| 2 | Parent-pair two-site R-group recombination from the saved gallery parents | Medium-high | Medium | Run after experiment 1 |
| 3 | Two-site editing with a capped COCONUT-derived vocabulary | Medium | Medium | Run only if experiment 2 shows reachable double-boundary cases |

The main new result is experiment 1. On a key-disjoint timsTOF proxy with
multiple spectra per molecule, giving each parent set the same eight-parent
budget raised exact generated coverage from `11/191` for the best single
spectrum to `24/191` for multi-spectrum reciprocal-rank fusion (RRF). RRF
gained 14 exact structures and lost one. It ran in `1154.7 s` and peaked at
`1,596,832 KiB` (`1.52 GiB`), comfortably inside the two-hour and 8 GiB gates.

This is candidate-generation coverage, not a leaderboard score prediction.

## Measured local evidence

### Visible test shape

The visible test contains:

- `1,213` spectra for `400` molecules;
- spectra per molecule: min `1`, median `3`, maximum `9`;
- `345/400` molecules have at least two spectra;
- `108/400` molecules have at least two adducts;
- `298/1,213` records have comma-separated collision energies, consistent
  with stepped-energy acquisitions;
- adduct counts: `[M+H]+` 959, `[M-H]-` 193, `[M+CH2O2-H]-` 31,
  `[M+Na]+` 22, `[M+NH4]+` 4, `[M+K]+` 2, `[M+Cl]-` 2.

The current deployed query builder collapses spectra to molecule-level mean
embeddings and keeps one representative spectrum for raw-spectrum reranking.
That discards adduct and acquisition-condition diversity before candidate
generation.

### Current generated-channel coverage

The DreaMS base plus adapted channel covers:

| Split | Exact generated coverage |
|---|---:|
| timsTOF seed 0 | `31/192` |
| timsTOF seed 1 | `13/192` |
| timsTOF seed 2 | `21/192` |

The protected fusion over 543 evaluation keys had MRR delta
`+0.003444`, 95% CI `[+0.001350, +0.006120]`, with 9 new hits and 0 lost hits.
That is useful ranking evidence, but it leaves most Class-3 structures outside
the generated list before top-25 ordering is considered.

### Parent similarity is a strong coverage predictor

For the seed-0 adapter report, top-25 generated coverage by maximum parent
Tanimoto is:

| Maximum parent Tanimoto | Queries | Top-25 hits | Hit rate |
|---|---:|---:|---:|
| `<= 0.3` | 38 | 0 | 0% |
| `0.3-0.5` | 60 | 1 | 1.7% |
| `0.5-0.6` | 28 | 2 | 7.1% |
| `0.6-0.7` | 34 | 11 | 32.4% |
| `> 0.7` | 32 | 17 | 53.1% |

Candidate expansion must therefore find better parent spectra or recover
structures that are two edits away, not simply rerank the same weak parents.

### Two-boundary headroom

The local maximum-common-substructure audit over the seed-0 saved parents found:

- `54/192` targets reachable with at most one substituent boundary;
- `39/192` targets requiring two attachment points;
- `95/192` targets requiring three or more boundary changes;
- 34 double-boundary targets are currently missed;
- 18 of those 34 have maximum parent Tanimoto at least `0.5`.

The strict exact-two-boundary check found 18 cases, but the current timsTOF
one-cut vocabulary contains neither required truth substituent in those cases.
This is direct evidence that the current vocabulary, not only the parent
retriever, limits two-site coverage.

The formula audit points in the same direction. Of 509 misses across the three
timsTOF seeds, 503 had at least one truth fragment present in the current
vocabulary, but 501 were not reachable by a one-cut replacement from a
same-formula library parent. Formula inference is not the bottleneck.

### Multi-spectrum proxy

The proxy used only public Enveda records and the seed-0 key split. The target
key was consulted only after candidate generation.

Protocol:

- 191 of 192 seed-0 molecules were present in the Enveda index;
- up to four largest spectra per molecule, preferring distinct adducts;
- 713 query spectra total;
- raw binned-peak cosine against same-ionization gallery spectra within
  `+/-250 Da` of the query-derived neutral mass;
- top 64 gallery keys per spectrum, then exactly eight parents per molecule;
- the same two existing editors, manual two-step edits and one-cut fragment
  replacement, for every policy;
- valid RDKit products, `10 ppm` candidate mass window, tautomer-standardized
  InChIKey14 deduplication.

| Parent policy | Exact generated | Median candidates | Gain vs best single | Loss vs best single |
|---|---:|---:|---:|---:|
| Best single spectrum, top 8 | `11/191` | 2 | - | - |
| Multi-spectrum RRF, top 8 | `24/191` | 3 | 14 | 1 |
| Round-robin union, top 8 | `19/191` | 4 | 11 | 3 |

RRF is better than a simple union because it rewards parents recovered by more
than one acquisition condition and avoids letting one spectrum consume the
parent budget.

Measured artifact:

```text
/tmp/c3_multispectrum_proxy.json
SHA-256 d23985d9f16f491ffdd47120d6252e30beb0c1ccf864490db13337bb63c56940
runtime 1154.7 s
peak RSS 1,596,832 KiB
```

## Ranked experiments

### 1. Multi-spectrum and per-adduct candidate consensus

**Hypothesis.** Different adducts, collision energies, and stepped-energy
acquisitions produce complementary parents and fragments. Fusing candidates
after generation preserves that complementarity; averaging embeddings before
retrieval destroys it.

**Protocol.**

1. Keep all 1,213 visible spectra only in the research query path.
2. Compute per-spectrum base and adapted DreaMS embeddings. The current
   `scripts/build_c3_test_query_table.py` already computes all spectrum
   embeddings before molecule aggregation; a temporary research copy must
   write them instead of discarding them.
3. Select at most four spectra per molecule, preferring distinct adducts and
   then larger peak lists.
4. Generate a candidate list per selected spectrum.
5. Fuse candidate lists with RRF. Score each adduct group equally, not each
   spectrum, so a molecule with many repeated energies cannot dominate.
6. Use the median neutral mass derived from visible `precursor_mz + adduct`
   for the molecule mass gate. Do not use a recovered truth mass.
7. Require RDKit sanitization, `10 ppm`, InChIKey14 deduplication, and a final
   cap of 25 unique SMILES.

**Success gate.**

- Exact generated coverage increases on at least two of three timsTOF seeds.
- No seed loses more than one existing hit.
- Paired MRR@25 is non-inferior, with a useful target of at least `+0.005`.
- Peak RSS remains below 8 GiB and the run completes below two hours.

**Exact inputs and commands.**

```bash
# Visible data profile, using no truth columns.
.venv/bin/python - <<'PY'
import pandas as pd
te = pd.read_parquet(
    "data/raw/test.parquet",
    columns=["molecule_id", "spectrum_id", "adduct",
             "collision_energy_orig", "instrument_type"],
)
g = te.groupby("molecule_id").agg(
    n=("spectrum_id", "size"), n_adduct=("adduct", "nunique")
)
print(len(te), te.molecule_id.nunique())
print(g.n.quantile([0, .25, .5, .75, 1]).to_dict())
print("multi-spectrum", int((g.n >= 2).sum()))
print("multi-adduct", int((g.n_adduct >= 2).sum()))
PY
```

Current per-spectrum embedding inputs:

```bash
.venv/bin/python scripts/build_c3_test_query_table.py \
  --test data/raw/test.parquet \
  --model data/external/dreams_hf/DreaMS_embedding_model_torchscript.pt \
  --adapter artifacts/dreams_adapter_120k_v1/best.pt \
  --out /tmp/c3_multispectrum_seed0 \
  --device cpu --batch-size 16 --n-peaks 100
```

This command currently writes molecule aggregates. Use a temporary research
copy for the experiment; do not change the submission builder. The measured
proxy above can be rerun with the exact protocol recorded in
`/tmp/c3_multispectrum_proxy.json`.

**Do not call `scripts/enveda_visible400.py` for this experiment.** That
training diagnostic reconstructs truth keys by exact spectrum matching and is
not a legal visible-test path.

### 2. Parent-pair two-site R-group recombination

**Hypothesis.** A target requiring two substitutions may have one required
substituent in parent A and the other in parent B. Recombining two gallery
parents with a shared two-cut scaffold can cover targets absent from every
single parent without mining any external data.

**Protocol.**

1. Load the eight saved gallery parents from
   `artifacts/timstof_fragment_editing_spectral025_pool256.json`.
2. Reuse the two-cut helper in
   `/tmp/c3_dual_rgroup_reachability.py::double_cut_splits`.
3. Group parents by `(two-cut core, attachment context 1, attachment context 2)`.
4. For each parent pair, construct both crossovers:
   `parent A substituent 1 + parent B substituent 2`, and the reverse.
5. Rebuild with RDKit, sanitize, calculate exact mass, and retain only products
   within `10 ppm` of the visible precursor/adduct-derived mass.
6. Deduplicate by tautomer-standardized InChIKey14 and cap the final list.

No new model, external library, truth mass, or hidden key is needed. The search
space is bounded: at most `8 choose 2 = 28` parent pairs and two crossovers per
query.

**Expected value.** The MCS audit found 34 missed double-boundary targets, 18
with a parent at Tanimoto at least `0.5`. This is the cheapest test of whether
the two-boundary signal is actionable.

**Primary implementation references.**

```bash
sed -n '1,240p' /tmp/c3_dual_rgroup_reachability.py
.venv/bin/python /tmp/c3_dual_rgroup_reachability.py
cat /tmp/c3-dual-rgroup-reachability.json
```

The second command reproduces the reachability audit. Candidate construction
must be a separate `/tmp` research runner; it is not part of submission code.
Add a unit test that two-cut core and side dummy labels are preserved before
trusting any product count.

### 3. Capped COCONUT-expanded two-site vocabulary

**Hypothesis.** The strict exact-two-boundary misses lack the truth
substituents in the current one-cut timsTOF vocabulary. A larger clean
structure vocabulary can supply both missing substituents.

Use COCONUT 2.0 before the 18M candidate pool because COCONUT is small,
explicitly licensed, and natural-product oriented.

**Protocol.**

1. Sample `120,000` COCONUT structures deterministically, excluding all seed
   query keys.
2. Mine one-cut fragments with `support >= 3`, at most `200` replacements per
   attachment context, core at least 5 heavy atoms, and substituent at most 12
   heavy atoms.
3. For each parent, enumerate one-site replacements and index them by exact
   mass delta.
4. Pair site A and site B deltas whose sum matches the target-parent mass delta
   within `10 ppm`, instead of taking a full Cartesian product.
5. Sanitize, deduplicate by InChIKey14, and evaluate exact generation only
   after the final candidate list exists.

**Exact setup commands.**

```bash
.venv/bin/python - <<'PY'
import json
import pandas as pd

query_report = json.load(open(
    "artifacts/timstof_fragment_editing_spectral025_pool256.json"
))
query_keys = {str(row["key"]) for row in query_report["rows"]}
coconut = pd.read_parquet(
    "artifacts/datasets/kaggle/coconut_candidates/coconut_structures.parquet",
    columns=["key", "smiles"],
)
coconut["key"] = coconut["key"].astype(str)
gallery = coconut[~coconut["key"].isin(query_keys)]
gallery = gallery.sample(n=min(120000, len(gallery)), random_state=20261112)
gallery.to_parquet("/tmp/coconut_vocab_gallery.parquet", index=False)
json.dump(
    {"gallery_keys": gallery["key"].tolist(),
     "query_keys": sorted(query_keys)},
    open("/tmp/coconut_vocab_coverage.json", "w"),
)
assert not set(gallery["key"]) & query_keys
print(len(gallery), "gallery structures")
PY

.venv/bin/python scripts/mine_fragment_vocabulary.py \
  --train /tmp/coconut_vocab_gallery.parquet \
  --coverage /tmp/coconut_vocab_coverage.json \
  --out /tmp/coconut_vocab_support3_top200.json \
  --key-column key --workers 6 --chunk-size 1000 \
  --min-support 3 --top-k-per-context 200 \
  --min-core-heavy-atoms 5 --max-substituent-heavy-atoms 12
```

Then run the two-site delta-pair runner against the same seed-0 and seed-1
proxy rows. Do not promote the vocabulary if it adds candidates without
paired exact hits or if median candidates exceed the 25-slot budget after
deduplication.

The fast COCONUT sample is intentional. A support-1, top-2000, 16-heavy-atom
mine of all COCONUT rows was started locally and stopped after 16 minutes
without output; it is not a two-hour experiment.

## Primary-source screening

These are the only new assets retained from the source pass. None is allowed
into the submission path without the stated gate.

| Asset | What is useful | Strict gate | Decision |
|---|---|---|---|
| MetGenX | Spectrum-to-template retrieval, then structure-to-structure generation | Paper fine-tunes on NIST20 and evaluates on NIST plasma/urine data; weights have no declared Zenodo license | Do not deploy code weights; reuse only the template idea |
| MS2LDA 2.0 / MAG | Mass2Motif annotation and structure retrieval from Spec2Vec | MAG is positive-mode only; MoNA/MassBank/GNPS training provenance is not record-level NIST-free | Quarantine; not a first-choice coverage source |
| FOAM | Formula-constrained graph genetic algorithm with spectral simulation | README requires 20 GB RAM minimum; paper uses NIST20 and MassSpecGym, NIST weights are gated, and public checkpoints are MassSpecGym | Reject for this hardware and NIST rule |
| COCONUT 2.0 | Clean, downloadable natural-product structures | CC BY 4.0, but attribution is required | Safe for the capped vocabulary experiment |
| candidate18m | 17.6M PubChem plus 435k COCONUT structures, exact-mass indexed | Kaggle metadata claims CC0, but upstream PubChem/COCONUT provenance still needs audit | Do not promote directly; optional later vocabulary source |
| Enveda-180 public | Public spectra and structures with no competition labels | CC BY 4.0; official host confirms external-data permission | Safe for the key-disjoint proxy |

Direct candidate18m lookup found `0/192` seed-2 targets, so adding the pool as
another library ranker is not a coverage experiment. Use only its structures
as a possible fragment source.

Primary links:

- MetGenX paper:
  <https://www.nature.com/articles/s41467-026-72149-6>
- MetGenX code:
  <https://github.com/ZhuMetLab/MetGenX>
- MetGenX weights and database:
  <https://doi.org/10.5281/zenodo.18907370>
- MS2LDA 2.0 paper:
  <https://www.nature.com/articles/s41467-026-75038-0>
- MS2LDA code:
  <https://github.com/vdhooftcompmet/MS2LDA>
- MS2LDA models:
  <https://zenodo.org/records/15688609>
- FOAM paper:
  <https://arxiv.org/abs/2602.07709>
- FOAM code:
  <https://github.com/coleygroup/foam>
- FOAM auxiliary weights:
  <https://doi.org/10.5281/zenodo.18502041>
- COCONUT 2.0:
  <https://doi.org/10.5281/zenodo.13692394>
- candidate18m:
  <https://www.kaggle.com/datasets/rishavae/casmi-2026-candidate-database>
- Enveda public source package:
  <https://doi.org/10.5281/zenodo.21346580>
- Official external-data clarification:
  <https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745148>

### MetGenX details

The paper describes:

- spectral similarity search to retrieve structurally related templates;
- 3,898-bit template features from fingerprint, molecular formula, and formula
  difference;
- a structure-informed encoder-decoder with database-restricted and
  database-free modes;
- a LightGBM reranker over template similarity features.

The paper is CC BY-NC-ND 4.0. The code README uses the same license. The Zenodo
record contains `MetGenX.zip`, `1,265,197,262` bytes, MD5
`9a0fca70f5e8350a273e4280d50facb2`, with no declared license.

The paper explicitly fine-tunes on NIST and uses NIST reference and plasma/urine
records. The checkpoints are therefore excluded. The reusable idea is the
template retrieval mechanism, not the released model.

### MS2LDA 2.0 / MAG details

The code is MIT. The Zenodo model record is CC BY 4.0. The Spec2Vec archive is
`1,992,840,216` bytes, MD5 `544b17ef61028d1cd0e0ca9c18e23c1b`.

The paper reports positive-mode-only MAG training and an 8 GB RAM run for a
2,714-feature dataset. That is a full-analysis figure, not a measured
sub-8-GiB inference figure for this pipeline. Training uses a combination of
MoNA, MassBank, GNPS, and related libraries; the record-level NIST status is
not established. Do not treat CC BY on the aggregate as NIST-free provenance.

### FOAM details

FOAM is MIT code and publishes two small MassSpecGym checkpoints, but its README
states a 20 GB minimum RAM recommendation. It also evaluates on NIST20 and
MassSpecGym, and the README says the NIST weights are not publicly released.
The public scoring path is not a clean fit for the 8 GiB or NIST gates.

## Leakage, licensing, and hardware

### Leakage

- `scripts/enveda_visible400.py` reconstructs truth keys from the public visible
  test by exact spectrum matching. It is a training diagnostic only and must
  never be called in the visible experiment path.
- The proxy above uses public training keys for grouping and evaluation only
  after candidate generation. `parent_keys` come from the gallery and exclude
  the query key.
- The visible-test neutral mass must come from visible precursor and adduct
  fields. A median over visible spectra is acceptable; a recovered key or
  truth mass is not.
- The final candidate list must not be extended by exact spectrum matching
  against `data/raw/train.parquet`.

### Licensing

- Enveda-180 public source package: CC BY 4.0; competition labels are not
  included, and the official host discussion confirms external-data use.
- COCONUT 2.0: CC BY 4.0. Preserve attribution if any derived vocabulary ships.
- candidate18m: Kaggle metadata declares CC0 1.0, but it aggregates PubChem and
  COCONUT. The CC0 packaging declaration does not erase upstream attribution.
- MetGenX: CC BY-NC-ND 4.0 code and paper, no declared weight license, plus
  NIST training. Excluded.
- MS2LDA: MIT code, CC BY 4.0 model record, but unresolved record-level NIST
  provenance. Quarantined.
- FOAM: MIT code, CC BY 4.0 auxiliary weights, but NIST/MassSpecGym scoring
  dependence and 20 GB RAM recommendation. Excluded.

### Hardware

The measured multi-spectrum proxy used CPU sparse spectral search, 1.6 GiB peak
RSS, and `19m 15s`. Experiment 1 can therefore finish in under two hours.
Experiments 2 and 3 are RDKit CPU work and should remain below 4 GiB when
workers are capped. MetGenX, MS2LDA MAG, and FOAM have no measured safe
sub-8-GiB inference path for this task and should not be launched speculatively.

## Recommended experiment under two hours

Run experiment 1 as a research proxy first, using the exact protocol and
artifact:

```text
/tmp/c3_multispectrum_proxy.json
```

It already finishes in `19m 15s` with `1.52 GiB` peak RSS. The gate is:

1. Re-run or extend it to seed 1 and seed 2.
2. Keep the eight-parent budget fixed.
3. Require a net exact-coverage gain with at most one lost hit per seed.
4. Only then build a temporary per-spectrum visible-test channel.
5. Fuse the channel into the existing 25-slot path without changing the
   submission code in this research branch.

The first visible pilot should be capped at 96 molecules with at least two
spectra. Do not run the full neural candidate generator first. The raw-spectrum
proxy is the time-boxed test of the mechanism.

## Verification performed

- Visible-test counts were computed from `data/raw/test.parquet` without truth
  columns.
- The multi-spectrum proxy reported zero query-key leakage by construction:
  query keys were removed from the gallery before spectral search.
- Candidate generation used query-derived neutral mass, `10 ppm`, valid RDKit
  products, and InChIKey14 deduplication.
- The best-single and multi-spectrum policies used the same eight-parent budget.
- Peak RSS and wall time were recorded from `resource.getrusage`.
- Input and output hashes are recorded above and in the research artifacts.

## File changed

- `docs/class3-coverage-research-2026-11-12b.md`
