# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

Working tree for the Kaggle competition **`enveda-CASMI26-molecule-id-mass-spectra`** (Code Competition, deadline 2026-12-14, metric **MRR@25**). Given MS/MS spectra of an unknown molecule, return an ordered list of up to 25 candidate SMILES; answer is graded by the reciprocal rank of the first candidate whose tautomer-standardised InChIKey14 matches.

Three tracks share this tree and they must not be confused:

- `src/casmi/` — a **local reimplementation** of the retrieval/ranking problem, used for offline experiments and the local harness.
- `kaggle/` — **Kaggle notebook directories** that are pushed and run on Kaggle's GPU workers. These are what actually score; nothing in `src/` is part of a submission.
- `scripts/{prepare_gen_train,train_gen_bf16,eval_gen_class3}.py` — the **Class-3 spectrum-to-SMILES generator** track. Its training and proxy evaluation are standalone and do not feed a submission until integrated into a notebook overlay.

The public pipeline the current best notebook descends from is a fork of `younggraham/casmi26-lb472` (itself `sanpier`'s 0.468 consensus layer over a pinned 0.465 base). The embedded pipeline inside those notebooks is **not** in this repo; it is materialised at runtime from a base64 blob plus SHA-256 pins.

## Commands

The repository environment is managed by `uv` (Python 3.13, mặc định). Use `.venv/bin/python` for scripts and tests because the system Python does not have the project dependencies.

```bash
.venv/bin/python experiments/<dir>/<script>.py   # run a living experiment script
.venv/bin/python scripts/<script>.py             # builder/gate scripts (unchanged)
.venv/bin/python -m unittest discover -s tests -p 'test_*.py'
.venv/bin/python -m pipeline_sim.run +stage=s00  # pipeline_sim stage (see STAGES.md)
uv add <pkg>                                     # add a dependency (pyproject.toml + uv.lock)
ruff check <path>                                # lint (auto-fix: ruff check --fix)
ty check <path>                                  # type check
tools/sync_vast1.sh up|down|status               # rsync code to / cache from vastai
```

## Reorg map (2026-12-10) — đường dẫn cũ → mới

| Cũ | Mới |
|---|---|
| `scripts/bench_*` | `archive/bench/` |
| `scripts/audit_*`, `adversarial_*` | `archive/audit/` |
| `scripts/_h17_*`, `_fclc_*`, `_smoke_*`, `_test_*` (dead) | `archive/gates/` |
| `scripts/train_*` (dead) | `archive/train_old/` |
| `scripts/eval_*`, `score_*` (dead) | `archive/eval_old/` |
| `scripts/build_*`, `phase_*` (dead) | `archive/build_old/` |
| còn lại (dead) | `archive/misc/` |
| 19 living scripts (finetune/eval/train/score/submit) | `experiments/{glacier,iceberg,h20_stacker,dreams_gine,c3_crossmass,h21_score,submit_ops}/` |
| `docs/*.md` nghiên cứu | `docs/research/` |

Living scripts và các script được CLAUDE.md/tests nêu tên giữ nguyên `scripts/`. Learning
trỏ tới đường dẫn cũ: dùng `git log --follow` hoặc bảng trên. File context copy-cho-chatbot:
`docs/CONTEXT.md`; bài toán: `docs/PROBLEM.md`.

### Dọn dẹp 2026-12-11 — vị trí mới và git

- `holdout/`, `holdout_v2/` → `data/holdout{,_v2}/` (`data/` gitignore; 5 script đọc
  `truth.csv`/`query_keys.csv` đã cập nhật).
- `train/` → `experiments/spectrum_model/` (checkpoint `.pt` untracked, còn trên đĩa).
- `artifacts/`, `kaggle/c3-runtime-expanded-v1/assets{,.tar}`, `ours_bundle/`,
  `experiments/spectrum_model/*.pt` đã untrack khỏi git — file vẫn nằm trên đĩa.
- `.git` đã rewrite bằng `git-filter-repo --strip-blobs-bigger-than 5M`: 28 GB → 264 MB,
  140 commit giữ nguyên. Remote `origin` vẫn giữ history cũ (`0f9d404`); mọi `git push`
  từ local là force-push lịch sử khác — phải được xác nhận trước.

Local smoke tests (no competition data needed):

```bash
.venv/bin/python scripts/_test_class3_rig.py     # class-3 rig on a synthetic fixture
.venv/bin/python scripts/test_overlay_local.py   # overlay semantics on a synthetic frame
```

The configured Kaggle CLI account is `nguynhucng`; verify it with
`kaggle config view` before publishing or submitting. On this checkout the
credential is `~/.kaggle/access_token` (the old account-289 path no longer
exists):

```bash
kaggle kernels push -p kaggle/submit-<name>   # run a notebook (GPU)
kaggle kernels status <owner>/<kernel>
kaggle competitions submit -c enveda-CASMI26-molecule-id-mass-spectra \
    -k cngnguynhuuz/<kernel> -f submission.csv -v <version> -m "<why>"
kaggle datasets create|version -p <dir>       # publish/update a dataset (e.g. a model pack)
```

`kaggle competitions submissions` reports stale `PENDING`; read status via the API instead:
`/api/v1/competitions/submissions/list/enveda-CASMI26-molecule-id-mass-spectra` with an `Authorization: Bearer` header.

## Architecture

### Notebook construction, not notebook editing

Submission notebooks are **generated** by builder scripts, never hand-edited. Each builder reads a source notebook, asserts its anchor string occurs **exactly once**, patches it, and writes a new directory under `kaggle/`:

- `scripts/build_submission_notebook.py` — constant patches (`--set 'CELL|OLD|NEW'`), cell replacement, dataset add/drop.
- `scripts/build_variant_notebook.py` — same idea for **holdout** notebooks (see below).
- `scripts/build_p2s_variant.py` — the current frontier; only rewrites `CUSTOM = dict(w_top=…, w_mid=…, rescue=…)` in the consensus config cell.
- `scripts/build_*_variant.py` (enveda, gk20/gk40, genfix, c3ch, c3sc, rr overlay, …) — one builder per overlay experiment. Each appends a self-contained cell and wraps it in `try/except` so a broken overlay degrades to the base submission instead of erroring the kernel.

The "assert anchor matches exactly once" rule is load-bearing: a silent patch miss produces a submission identical to the base and burns a GPU run while looking like a null result.

### Two kinds of notebook — do not mix them

- `kaggle/holdout/`, `kaggle/var-*` — **for measuring**. They replace `test.parquet` with a synthetic set we hold answers for. Submitting them is a category error.
- `kaggle/submit-*`, `kaggle/fork-*` — **for submitting**. Built from a clean source with no holdout cell, so Kaggle's scoring rerun sees the real hidden set.

### Where the answer actually lives

The failure mode of this competition is **ranking, not candidate coverage**. On holdout, coverage is ~100% in both Class 1 and Class 2 and the answer is never worse than rank 4–8; all loss is in which candidate sits at rank 1. Consequences that shape every experiment:

- A rank-1 flip is worth 0.5 for that molecule — the largest single move, and the most expensive mistake. Changes that touch rank 1 need a strong, measured justification.
- Changes confined to ranks 2–25 move a molecule by at most ~0.2 and typically ~0.05.
- The classes are **Class 1** (reference spectrum exists in train), **Class 2** (no reference spectrum, structure is in the contest's PubChem/COCONUT candidate pools), and **Class 3** (structure absent from those contest candidate pools, so generation is the remaining route). Class 3 is where the remaining points live; all public notebooks are saturated on Class 1/2.
- Treat Class 3 as a **contest-pool label, not a timeless "absent from the internet" claim**. Re-check external-library overlap before training or claiming de novo coverage; the full November 2026 COCONUT release already overlaps 4/31 cases in `artifacts/class3_proxy.parquet`.

### Measurement discipline

Public LB holds ~124 of the 400 molecules, so **one molecule ≈ 0.008** and any movement below ~0.008 is not resolvable. This drives two rules:

1. Measure offline first. `src/casmi/harness.py` builds Class 1/2/3 scenarios by manipulation; `scripts/build_holdout.py` builds a deterministic end-to-end holdout that `scripts/compare_holdout.py` diffs **pairwise per molecule**, which is the only tool sensitive enough for small effects.
2. Read the public frontier before designing anything. See `docs/nhat-ky.md` and `.trail/learnings/`.

### Local library (`src/casmi/`)

- `retrieval.py` — spectral matching (cosine with m/z tolerance, sqrt intensity normalisation, shared peak preprocessing for query and reference).
- `metrics.py` — MRR@25 plus an explicit coverage × conditional-rank decomposition, so a ranking gain and a coverage loss cannot cancel invisibly.
- `harness.py` — the three-class scenario generator; the docstring states the exact data manipulation behind each class.
- `analog.py`, `analog_edit.py`, `fragment_edit.py`, `index.py`, `splits.py`, `data.py`, `chem.py`, `validation.py` — analog propagation, controlled SMARTS/fragment editing, spectral index, fold construction, data loading, RDKit helpers, validation.

Competition data is **not** vendored: `data/` and `artifacts/*.{npy,parquet,bin}` are gitignored and downloaded or regenerated from `scripts/` (see `.gitignore`).

### Overlays

`kaggle/overlays/` holds standalone overlay modules (`formula_diversify.py`, `fwd_tiebreak_12.py`, `fwd_tiebreak_ice.py`, `global_fwd_rerank.py`) that are injected as extra cells. A well-formed overlay:

- finds its inputs with `glob.glob('/kaggle/input/**/<file>', recursive=True)` rather than hard paths, because Kaggle mounts differ between commit and scoring runs;
- never re-runs the pipeline — it post-processes `submission.csv` in place;
- writes a JSON audit next to the submission (`enveda_overlay.json`, `rr_overlay.json`, …) so a silent no-op is visible in the kernel log.

### Class-3 generator

The generator is a compact encoder-decoder trained from binned MS2 peaks plus precursor mass, neutral mass, adduct, collision energy, and instrument. `scripts/prepare_gen_train.py` builds compact spectrum/structure rows; `scripts/train_gen_bf16.py` trains with BF16 on a single 12 GB RTX 3060; `scripts/eval_gen_class3.py` runs beam search and reports InChIKey14 Recall@25, top-1, and MRR on the 31-case proxy.

### Class-3 generator: six interventions, one fixed point (CLOSED)

Measured 2026-11-15 on `artifacts/gen_train_cnn150k.parquet`: 150,000 real spectrum-structure
pairs, one structure per spectrum, structure-disjoint val, zero proxy overlap. Every run
converges to an unconditional SMILES language model and ignores its input.

| input representation | objective | delta loss under shuffling | first-token L1 |
|---|---|---|---|
| bin, `Linear(2000->d)`, memory length 1 | CE | -0.00005 | 0.0017 |
| bin, conv to 125 tokens | CE | 0.0000 | 0.00486 |
| peak tokens | CE + InfoNCE | 0.00036 | 0.01647 |
| peak tokens | CE + margin (penalty 1.0 nat) | 0.00014 +- 0.0007 | 0.01045 |
| peak tokens + decoder skip | CE + Morgan fingerprint | -0.00028 +- 0.00058 | 0.01974 |

Gate is delta >= 0.20 nats; nothing clears it. In-domain coverage@200 is 0/200 and Class-3
proxy coverage@200 is 0/31 for every run that finished.

The reason is structural, not a tuning miss. **Encoder collapse is a stationary point of every
objective whose target is a function of the model itself.** The margin loss penalises
`relu(margin + CE(correct) - CE(shuffled))`; once `memory(correct) == memory(shuffled)` the
gradient of that difference with respect to the encoder is exactly zero, so the penalty cannot
pull the encoder apart. Token CE and an InfoNCE whose structure side is the mean of the model's
own token embeddings share that fixed point: the latter sat at exactly log(batch) for six
epochs, because those embeddings have cosine 0.9970 between different molecules.

The fixed point disappears when each structure owns a **free learnable vector**. A CLIP-style
contrastive between the pooled spectrum memory and a per-inchikey14 embedding table falls
5.50 -> 4.21 -> 2.20 -> 0.43 -> 0.10 in 60 steps on a 96-row batch. Options are
`--struct-contrast-weight` and `--struct-dim`; the table is 126k x 256, about 32M parameters.
This is the design the public notebook `arsenii228` uses for its v2 encoder (0.057 -> 0.089).

Peak tokens do carry the signal at initialisation: the first-token distributions of four
different val molecules sit at L1 = 0.6616, and training erases that (L1 0.011 by epoch 4). The
data is exonerated and so is the input representation; what fails is the training signal
available at this scale.

Two instrument corrections, both of which produced wrong claims before they were caught.
A delta measured with a single permutation is noise: at initialisation it reads +0.0349 with
one permutation and -0.0032 +- 0.0059 with eight, so delta close to zero at initialisation is
expected and is not a sign of failure; L1 is the meaningful initialisation statistic. And the
gate permuted `peaks` without permuting `peak_mask`, so with spectra holding 5 to 128 peaks the
mask stopped matching the permuted rows and the probe was corrupted. Both now shuffle the mask.

Two escapes were implemented and both failed, for informative reasons. The Morgan-fingerprint
target is an absolute objective whose gradient does not vanish at collapse, but its head reads
a **plain mean** over ~83 peak tokens, and averaging away the peaks averages away the
information the target needs: `fp_loss` sat at 0.8558, 0.8661, 0.8600 across eight epochs. The
decoder skip (`--decoder-skip`) gives the memory a direct path into the decoder hidden states
instead of cross-attention only, but a constant memory produces a constant bias, so it does not
break the fixed point either.

The decisive run: a working per-structure contrastive. With `struct_emb` given its own learning
rate of 3e-3 and removed from weight decay, `struct_loss` falls 4.9318, 4.5836, 4.1457, 3.8474,
3.6057 across five epochs against log(96) = 4.564, so the memory really does start carrying
structure identity. Over the same epochs the decoder moves the other way: shuffle delta stays
at zero (-0.00017, +0.00018, +0.00025 against a shuffle std of about 0.0005) and the first-token
L1 falls 0.02104, 0.01232, 0.00834.

The encoder and the decoder are decoupled. A memory that carries structure does not make the
decoder use it; the decoder minimises token CE with the unconditional SMILES distribution
whatever the memory holds, and a richer memory is simply ignored. The bottleneck is the
decoder's use of conditioning, not the availability of information in the encoder.

Two engineering lessons from that run. Weight decay on a 126k-row embedding table is harmful:
each row is touched about once per epoch, so decay pulls the rare rows to zero exactly when they
need to separate. And a local convergence test that reuses the same 96 rows 60 times says
nothing about convergence over 126,705 structures.

### Class-3 generator: conditioning dropout — sensitivity without relevance (CLOSED)

`--condition-dropout` gives the model a real unconditional branch, so classifier-free guidance
becomes possible: `logits = logits_uncond + w*(logits_cond - logits_uncond)`. This was the one
intervention aimed at the decoder's *use* of conditioning rather than at the encoder.

Four independent probes, two corpora, agree. Mean `|logits_cond - logits_uncond|` is
0.26-0.33 against a 0.05 gate, and removing **only the peak tokens** leaves 41-50% of that, so
the spectrum does drive a large part of the conditioning signal. The earlier framing that the
decoder ignores the spectrum is too coarse.

What the model does with it is the problem. The unconditional branch predicts the correct
SMILES **better** at every measurement — 150k epoch 1 (1.0258 vs 1.0335), 150k epoch 2
(0.84526 vs 0.84816), 60k epoch 2 (1.07920 vs 1.08686), 60k epoch 4 (0.87910 vs 0.88387) —
and dropping the peaks moves the CE by only +0.0006 to +0.0009. Sensitivity is present,
relevance is not.

Guidance cannot rescue that. Teacher-forced CE rises monotonically in `w` for full guidance
and for peak-only guidance, at every checkpoint: at 60k epoch 2, full guidance goes
1.08686 -> 1.09741 -> 1.11259 -> 1.15773 -> 1.31971 at w = 1, 1.5, 2, 3, 5. Amplifying a
direction that does not predict the structure only hurts.

The prerequisite for revisiting CFG is `CE_cond < CE_uncond`. Four measurements say it never
happens at this scale. `scripts/probe_c3_cfg.py` reports all of it, plus three instrument
repairs worth remembering: a parquet slice rebuilds the vocabulary and silently corrupts CE
(9.45 against a 1.05 validation — pass the stored `stoi`); peak features for 150k rows is
~1.3 GB and took a 15 GB box to zero memory, killing another job on it (`--limit` defaults to
20000 and truncates before any features are built); and `tail -22` on the probe output hides
the four CE lines that carry the verdict.

### Class-3 generator: formula conditioning also fails to help (CLOSED)

Third condition offered to the model, after mass (used, ridge probe 0.1333) and the spectrum
(used in a direction that does not predict structure). `--formula-conditioning` appends a
14-wide composition vector — twelve element counts, heavy-atom count, double-bond equivalents —
to the metadata, so the model gets exact composition rather than a single scalar mass. On 30k
timsTOF spectra with real adducts, 12 epochs, probed at six checkpoints:

| epoch | CE_uncond - CE_cond | CE without formula - CE | CE without peaks - CE |
|---|---|---|---|
| 1 | -0.00523 | -0.00056 | +0.00596 |
| 2 | -0.01036 | -0.00044 | -0.00037 |
| 4 | -0.00293 | +0.00037 | -0.00053 |
| 6 | -0.00099 | +0.00022 | -0.00101 |
| 8 | -0.00394 | +0.00077 | -0.00344 |
| 12 | -0.00194 | -0.00052 | -0.00062 |

The formula delta oscillates around zero (-0.0006 to +0.0008) with no trend, and so does the
peak delta. Reading the epoch 4 and 8 points as "formula turns useful, peaks turn harmful" was
over-reading two consecutive checkpoints; epoch 12 reversed both. Two points are not a trend.

What never changes sign is `CE_uncond < CE_cond`, at all six checkpoints across 12 epochs. A
richer discrete condition does not rescue conditioning, which strengthens the conclusion: this
is not a poverty-of-signal problem but the objective driving the model to the unconditional
distribution.

MIST (coleygroup/MIST, MIT, explicitly permitted by the host in discussion 757307) was also
tried and does not transfer. `mist_msg_noaug.ckpt` predicts 4096-bit Morgan fingerprints from
spectra, not SMILES. On the 31-case proxy, 29 queries are runnable and 2 are dropped because
MIST's ion list has no negative-mode `[M+CH3COO]-`. Soft Tanimoto to the truth fingerprint:
median **0.1224**, mean 0.1163, max 0.1440; hard Tanimoto median 0.1389. Our own trained
predictors reach 0.21-0.29 on the same proxy, so MIST is worse and would make the rerank worse
than the 0.0579 baseline.

The reason is measured: MIST's core input is a subformula assignment per peak, and on these
MassBank QTOF spectra only **13.9 of about 53 peaks** receive one, because
`assign_subformulae` at 20 ppm cannot place the rest. MIST needs low-resolution-rich, high
peak-count spectra of the kind MassSpecGym contains; the proxy is not that.

Do not spend more GPU on objectives for this decoder. The remaining options are a pretrained
molecule language model conditioned on formula, or the retrieval-plus-edit channel that is
already the measured strong in-domain path.

Gate instrument warning: one random permutation carries noise as large as the effect (same
checkpoint gave 0.00048 / 0.00068 / 0.00139). `scripts/gate_c3_conditioning.py` now averages
`--shuffle-repeats 16` seeded permutations and reports the standard deviation. Any shuffle
probe must perturb the representation the model actually consumes — `--condition-margin-weight`
was a no-op for peak tokens until it was patched to shuffle them.

Read `docs/research/class3-generator-input-pathway.md`.

### Class-3 generator: the input pathway was the bottleneck

Measured 2026-11-15. The small seq2seq generator never used its spectrum at all. On
`artifacts/gen_run_cov150k` (150,000 real spectrum-structure pairs, 8.1M params), replacing
the whole spectrum with zeros changed token loss by **-0.00005** nats, and shuffling spectra
between rows changed it by **-0.00009**. The first-token distribution of four different val
molecules was identical to L1 = **0.0017**. Val loss fell smoothly (0.870 to 0.666) while the
model learned only the SMILES marginal.

Cause: `Seq2Seq.encode_condition` sends the 2,000-bin spectrum through a single
`Linear(2000 -> d_model)` into an encoder run at sequence length **1**. With memory length 1,
decoder cross-attention degenerates to a constant added per example at each layer — measured
position-wise std `1.4e-08` versus `0.0125` for memory length 8. The decoder has nowhere to
align a spectral fragment with a part of the SMILES.

This is a **model** failure, not data: the training set is 150,000 real spectra with one
structure per spectrum, the val split is structure-disjoint (0 of 7,500 structures seen in
train) and has 0 key overlap with `artifacts/class3_proxy.parquet`. It also explains every
earlier negative on this path: DreaMS conditioning moving loss by 0.000126, and the
correct-versus-shuffled margin failing.

Second, separate bug: `artifacts/gen_train_150k.parquet` has no adduct/instrument/neutral_mass
columns, so `adduct_id("")` is 0 (`padding_idx`, a zero vector) and every adduct embedding row
1..N never receives gradient. Evaluating that checkpoint on the Class-3 proxy injects
**untrained random** adduct and instrument vectors into the conditioning: SMILES validity is
50-57/100 on val rows (adduct empty, instrument `Other`) but only 2-4/100 on proxy rows. Any
proxy number produced from a checkpoint trained without an adduct column is confounded.

Use `scripts/gate_c3_conditioning.py` before any coverage claim. Its pre-registered gate is
delta token loss under shuffled spectra `>= 0.20` nats, between-query first-token L1 `>= 0.05`,
and sampled SMILES validity `>= 0.80`. Measure coverage with
`scripts/eval_c3_sampler_coverage.py`, which samples N sequences per query in one forward per
step; `beam_search` in `eval_gen_class3.py` runs one forward per beam per step, so width 200 is
200 forwards per step, and beam search measures the mode rather than the support. Keep the
`--encoder linear` default; `--encoder cnn` gives the decoder 125 memory tokens instead of 1.
Read `docs/research/class3-generator-input-pathway.md`.

### Class-3 generator: an oracle structure condition proves the decoder is the wall

Six interventions concluded that the decoder minimises the unconditional SMILES distribution
whatever the memory holds, but that was inferred from a memory that only *nearly* carried
structure. Measured 2026-11-16 with `--oracle-fp-condition`: the decoder cross-attends to the
true Morgan fingerprint of the structure instead of the spectrum memory, so the question becomes
"can the decoder use a correct structural condition at all", with the encoder out of the picture.

30k timsTOF spectra, 30k-row parquet, 3 epochs, 128 val rows, RTX 3060:

| condition | CE |
|---|---:|
| true fingerprint of the molecule | 0.77662 |
| fingerprint zeroed | 0.77593 |
| fingerprint of a different molecule | 0.77739 |

The gap against no conditioning is **-0.00069**, and shuffling it costs +0.00078 — both at noise
level. Handing this decoder the correct answer as a fingerprint changes nothing.

`CE_memory_pho` reads 2.56 in the same probe, but that path was not trained in this run and is
out of distribution; it is not a finding.

This settles the question the six interventions left open and rules out the whole encoder line: a
better encoder cannot help a decoder that ignores structure even when it is exact. The only
remaining Class-3 route is a decoder whose dependence on structure is structural rather than
learned — a copy/edit decoder over a retrieved parent, where each output token is either copied
from the parent or emitted. A 12-epoch run on 256 val rows moves the three numbers to 0.62581 / 0.60563 / 0.62938, so the
gap is **-0.02018** -- conditioning on the correct answer is very slightly *worse* than none,
and never approaches the gate. `fp_cond.weight` moves `max|dW| = 0.122` against an initial
`max|0.039|`, so the layer trains and the null is not a dead layer.

Reproduce with `scripts/probe_c3_oracle_fp.py`; the flag is
`--oracle-fp-condition` and the gate is 0.20 nats. Read `docs/research/c3-edit-selector-result.md` for the
ranking half of the same wall.

### Copy/edit decoder and its parent-oracle gate: the copy cannot localise the edit

Built after the oracle-fingerprint null, `scripts/train_copy_edit.py` puts the structure in the
*output* space instead of a memory: at each step the distribution spans `[emit a token | copy
from position j of a retrieved parent]`, the pointer-generator form, so the parent cannot be
ignored for free. Parent = binned-spectrum cosine neighbour from an 8k train gallery.

Six epochs, 12k timsTOF rows, gate = parent-shuffled CE minus parent-true CE (0.20 nats):

| epoch | CE parent true | shuffled | zeroed | shuffle gap |
|---|---:|---:|---:|---:|
| 1 | 1.1526 | 1.1580 | 1.3191 | +0.0054 |
| 6 | 0.7893 | 0.7990 | 0.8959 | +0.0097 |

Zeroing the parent costs 0.107 nats while shuffling it costs 0.010, so the copy channel is live
but uses the parent for what SMILES look like in general, not for which molecule this is.

`scripts/probe_copy_edit_parent.py` separates a broken mechanism from a broken retriever by
handing the decoder the *best possible* parent: the gallery structure with the highest Morgan
Tanimoto to the answer (median 0.458). Against 256 val rows at epoch 6:

| parent | CE | delta vs true |
|---|---:|---:|
| best-possible (oracle), Tanimoto 0.458 | 0.78235 | - |
| shuffled | 0.79723 | +0.01488 |
| none | 0.89606 | +0.11371 |

The oracle parent buys 0.007 CE over the spectrally retrieved one and lifts the shuffle gap only
from 0.0097 to 0.0149. **Retrieval is not the bottleneck** -- an ideal retriever would add almost
nothing -- and even the oracle parent is an order of magnitude below the gate. Copying cannot
localise which part of the parent to change.

Do not spend more GPU on token-level copy. What the measurement asks for is a pair representation
that names the edit rather than the position. But note where that converges: a small discrete set
of edit operations relative to a parent is exactly the fragment-vocabulary channel, whose blocker
is *selection*, already closed with seven feature families failing and a ceiling of +0.0034 on
the leaderboard. Treat "rewrite the pair representation" as unexplored only if it produces a
different selection signal, not merely a different encoding of the same candidate set.

### Class-3 generator: measured boundary

Treat validation loss as an optimization diagnostic only. It is teacher-forced token
likelihood, so it does **not** measure beam-search quality, candidate diversity, mass
agreement, or MRR. Select checkpoints by `MRR`, `Recall@25`, unique valid candidates,
and mass error from `eval_gen_class3.py`.

The DreaMS-only generator has not generalized on `artifacts/class3_proxy.parquet`:
`v7`-`v11` all produced `MRR = 0` and `Recall@25 = 0`. Health checks showed the model
could ignore conditioning entirely: swapping DreaMS embeddings changed validation loss
by `0.000126`, and all 31 proxy queries predicted `<bos> -> C`. Post-decoder FiLM and a
correct-versus-shuffled conditioning margin both failed to change MRR. Do not spend more
GPU on this encoder-decoder path without a new representation or a fundamentally different
training objective.

The repository's analog-generation Class-3 channel is the stronger baseline measured on
the same proxy: `artifacts/c3proxy_out/c3proxy_result.json` reports `Recall@25 = 0.161`,
`MRR = 0.0579` after correcting the old 0.0664 bug (missing candidates were
credited `1/99`), and `top1 = 0.032`. Prefer improving that channel (`scripts/class3_rig.py`,
`scripts/build_c3_channel_variant.py`, and fingerprint candidate scoring) over another
generic spectrum-to-SMILES run.

### Class-3 Heliosli assets and panel verifier

The public `heliosli/casmi26-0-488` notebook does not contain the decoder or
verifier assets. `_pushgen_a` looks for `denovo_v3.pt`, `denovo_zstats.npz`,
and `denovo_model.py`, none of which are in its public dataset sources, so the
cell prints `[pushgen] skipped: missing ...` and Part B inserts nothing. The
0.488 score is therefore base + RR3/FRIGID, not the Class-3 generator.

Use `dmitriigluzdov/casmi26-natural-product-panel-benchmark` as the available
Class-3 proxy. On its `structure_removed_from_pool` scenario (250 molecules,
99 with truth in the candidate list), a LightGBM `lambdarank` over ranker
score/rank/source/formula/pool/prior/fold-safe FPNet features raises OOF
MRR@25 from `0.3605` to `0.3910` (+0.0305, 95% CI `[+0.0149, +0.0473]`) with
coverage unchanged at `99/250`. Dropping all FPNet features leaves `0.3910`;
dropping priors leaves `0.3870`; ranker + metadata alone leaves `0.3847`.

This is panel evidence, not a hidden-test gain. The 31-case export is now in
`artifacts/c3export_out/`. With final-order features, the rank-2/3 verifier is
a no-op: corrected MRR stays `0.0579`, delta `0.0`. Aligning the panel `rank`
feature to `prefusion_rank` gives `0.0687` (+0.0108), but its 95% CI is
`[0.0000, +0.0269]`, so it fails the pre-registered gate. Keep the panel
verifier out of the submission; improve the analog/fragment channel instead.
`scripts/c3_evidence_export.py` writes the candidate table during the proxy
notebook and `scripts/eval_c3proxy_verifier.py` enforces the frozen-rank-1/
tail-only rule. The no-FPNet model artifact is
`artifacts/panel_verifier_no_fpnet_model/lightgbm_verifier.txt`. Read
`docs/research/class3-panel-verifier.md` for the full result.

### Class-3 formula research: measured boundary

Use `scripts/eval_msbuddy_formula.py` to infer formula strictly from
`precursor_mz + adduct + MS/MS`; never read evaluator `neutral_mass`. Full
msbuddy annotation with `halogen=True`, a 5 ppm candidate window, and qTOF
instrument gives formula top-1 `72.9%/78.1%` and top-25 `100%/100%` on the two
192-query timsTOF splits. It reaches `22/31` candidate coverage on the
Class-3 proxy; all `21/21` single-component formulas are present but only `1/10`
multi-component/salt formulas are.

Public structure libraries do not solve Class 3. On the proxy, filtering
PubChem by top-25 msbuddy formulas yields exact truth for only `2/31`; the
current 435k COCONUT snapshot and the 710k internal pool yield `0/31` under the
same filter. Candidate coverage is not answer coverage.

Do not hard-filter existing candidates by formula. It improves proxy MRR but
loses one hit on MassBank split B. The safe measured rule is stable top-5
formula-match partition: keep every candidate, move formula matches ahead, and
preserve old ordering inside each group. It raises proxy MRR `0.0579 -> 0.0997`
(paired `+0.0418`, CI `[+0.0012, +0.0984]`) and is neutral on MassBank split
A/B and both timsTOF splits. This is an offline reranking result, not submission
evidence. The runtime overlay records control/final SHA-256,
candidate-multiset preservation, and top-1 changes. Kaggle version 3 completed
the 400-row smoke with `candidate_multiset_unchanged=true`, `top1_changed=192`,
and no exception.

The next Class-3 experiment should use a pretrained formula-conditioned
generator, not train another spectrum-to-SMILES decoder from scratch. FRIGID and
MS-GPT both require known formula and MIST peak-formula features. Run oracle
formula first, then replace it with msbuddy top-k.

MARLIN's formula-free code and checkpoint are public now, but the measured
transfer gate failed. Its pinned environment is
`transformers==4.38.2`/`tokenizers==0.15.2`; Transformers 5.x breaks both the
custom cross-attention path and the KV cache. With the released fine-tuned
DreaMS backbone, the 31-case proxy produced `3/10/19` accepted candidates at
`8/32/64` decodes, covered `1/3/5` processed spectra, and scored exact
InChIKey14 coverage `0/31`, MRR `0` at every budget. Peak allocated VRAM was
`2.20/2.75/3.49 GiB` respectively. On the first 31 timsTOF seed-0 queries at
32 decodes, eight adducts were unsupported, 23 spectra processed, one candidate
was accepted, and none matched. A targeted 16-query timsTOF subset where the
existing baseline already had truth also produced only one wrong candidate.
The released fingerprint head was also the wrong domain conditioning: binary
Tanimoto was only `0.218` on timsTOF seed 0. A new MARLIN-compatible 4096-bit
head trained with `scripts/train_marlin_fp_head.py` on 29,629 timsTOF-native
rows, after excluding every seed-0/seed-1/proxy/MassBank key, raised the value
to `0.304` on seed 0 and `0.302` on seed 1. However it still produced `0/31`
exact proxy hits at 32 decodes, including with threshold `0.3`. Fingerprint
conditioning is now partly fixed, but the decoder remains the blocker.
Do not integrate MARLIN without a new decoder adaptation or checkpoint; weights
are also CC BY-NC 4.0. Artifacts are under `artifacts/marlin_c3proxy_n32`,
`artifacts/marlin_c3proxy_n64`, and
`artifacts/marlin_timstof_seed0_first31_n32`, plus
`artifacts/marlin_timstof_baseline_hits16_n32` and
`artifacts/marlin_timstof_fp_head_v1`. Read
`docs/research/class3-solution-research.md` before changing the formula channel.

Fingerprint rerank has real oracle headroom but the deployable predictor does
not transfer yet. On the 31-case proxy, reranking the frozen candidate lists
with oracle Morgan Tanimoto keeps coverage at `5/31` and raises top-1 from
`1/31` to `4/31` (MRR `0.0579 -> 0.1326`). Replacing the oracle with
`spectrum_fp_tanimoto250k_v1` lowers MRR to `0.0507` at threshold `0.4`; a
peak-only MassBank predictor trained after excluding all 31 proxy keys reaches
validation Tanimoto `0.1963` but still reranks proxy at only `top-1 = 1/31`.
Adding DreaMS raises its validation Tanimoto to `0.2840`, yet proxy top-1 drops
to `0/31` and best MRR is `0.0397`, below the `0.0579` baseline.
A key-disjoint retrain excluding every query key from the two MassBank splits
(`artifacts/spectrum_fp_massbank_splitAB_v1`) reaches validation Tanimoto
`0.2899`. On the clean 41-query B subset it raises generated MRR
`0.1138 -> 0.1224` and mixed MRR `0.0955 -> 0.1224`, though both bootstrap CIs
contain zero. The same checkpoint raises the 31-case proxy from
`1/31 -> 2/31` top-1 (`MRR 0.0579 -> 0.0700`) but lowers the 192-query timsTOF
generated MRR `0.0807 -> 0.0587` and mixed MRR `0.0685 -> 0.0254`; every tested
threshold and leader protection also lose MRR there. Treat fingerprint rerank
as domain-specific MassBank evidence, use `scripts/eval_massbank_fp_rerank.py`
for downstream checks, and do not wire it into the timsTOF submission. Read the
artifact section in `docs/research/class3-solution-research.md`; never train on proxy or
evaluation keys.

### Class-3 sodium-salt tail rescue: coverage positive, not submitted

Use `src/casmi/salt_injection.py` and `kaggle/overlays/c3_salt_tail.py` for the
multi-component sodium blind spot. The rule recomputes query neutral mass from
`precursor_mz + adduct`, keeps ranks 1-19 unchanged, accepts structures with
exactly one sodium atom within `2 ppm`, and inserts at most two candidates into
slots 20-25. Candidate identity is deduplicated with tautomer-standardized
InChIKey14.

`scripts/build_c3_salt_pool.py` builds a compact 1,145-structure pool from the
COCONUT November 2026 CSV. On the 31-case end-to-end proxy export, the rule
moves Recall@25 from `5/31` to `8/31` and MRR from `0.057943` to `0.062705`
(paired `+0.004762`, 95% CI `[0, +0.010983]`), with zero lost hits and no
top-19 change. It is an exact no-op on MassBank splits A/B and timsTOF seeds
0/1; seed 2 has one eligible sodium candidate but no rank change. This is a
candidate-coverage fix, not a leaderboard gain. The compact dataset has not
been published and the built notebook
`kaggle/fork-c3salt-487/` has not been pushed or scored. Read
`docs/research/c3-sodium-salt-tail.md` before changing the mass window, prefix guard,
pool snapshot, or submission integration.

### TimsTOF analog editing: measured boundary

`scripts/eval_timstof_analog_editing.py` measures controlled SMARTS edits from DreaMS
top-k parents on a key-disjoint timsTOF split. With 8 parents and mass-only filtering,
seed 0 found `5/192` exact structures (`Recall@25 = 0.0260`, generated `MRR@25 = 0.0128`);
seed 1 found `2/192` (`Recall@25 = 0.0104`, `MRR@25 = 0.0078`). Oracle formula kept the
same hits and only reduced candidate counts. The 8-to-16 parent gain did not reproduce
on seed 1, so 8 remains the default. This is real but too sparse to integrate into the
submission. Read `docs/research/timstof-analog-editing.md` before changing parent count, edit
rules, candidate ranking, or claiming Class-3 generation quality.

### TimsTOF fragment vocabulary: measured boundary

`scripts/mine_fragment_vocabulary.py` learns substituent replacements from
gallery-only MMPA fragments; `scripts/eval_timstof_analog_editing.py
--fragment-vocabulary` applies them. On timsTOF key holdout, Recall@25 improved from
`5/192` to `17/192` on seed 0 and from `2/192` to `9/192` on seed 1. Query keys are
excluded before mining, candidate dedup uses tautomer-standardized InChIKey14, and a
full-gallery audit found zero query/gallery metric collisions. The same frozen method
scored `0/31` on the MassBank Class-3 proxy: 22/31 queries produced no candidate and
median parent Tanimoto was `0.185`. Treat this as a strong in-domain timsTOF generator
and a failed out-of-domain stress test, not a general Class-3 solution. Read
`docs/research/timstof-fragment-vocabulary.md` before changing support thresholds, attachment
context, candidate scoring or proxy claims.

Expanding the gallery vocabulary to support `3` and top-200 per context,
while keeping the same parent retrieval and mass gate, adds substantial
in-domain coverage. With union-excluded vocabularies, Recall@25 moved
`31/192 -> 41/192` on seed 0, `13/192 -> 19/192` on seed 1, and
`21/192 -> 32/192` on seed 2. The occurrence-level paired MRR delta is
`+0.01785`, 95% CI `[+0.00574, +0.03112]`. Seed 2's independent CI is above
zero. The evaluator also has a raw-InChIKey fallback for older RDKit builds
whose `TautomerEnumerator` binding fails; that fallback is not a
tautomer-standardized key. Read `docs/research/timstof-expanded-vocabulary.md` before
changing this branch.

The final Code Competition path must generate candidates from the live
`test.parquet`: the visible test file is replaced during scoring rerun, so any
channel keyed by visible `molecule_id` is a no-op on hidden data. The runtime
package `nguynhucng/casmi26-c3-runtime-expanded-v1` computes adapted DreaMS
query embeddings, retrieves from the 270k-key gallery, applies the expanded
vocabulary, and fuses only weak-library tails after revalidating metric
identity and 10 ppm mass. The package was validated on the full gallery with
the exact runtime arguments. Read `docs/research/c3-runtime-expanded.md` and
`kaggle/overlays/c3_runtime_expanded.py` before changing its parent count,
vocabulary, gate, or submission contract.

### Class-3 edit selector: falsification passes, no signal exists (CLOSED)

The edit channel was reframed as a **selection** problem in `docs/research/c3-edit-selector.md`. Both
checks are now measured, and the first passes while the second fails.

The falsification check required counting, among the hits, how many queries have more than one
candidate. The per-query lists were already stored: `generated_top25` in the
`timstof_fragment_editing_adapter_*_top200_seed*.json` artifacts holds every candidate with
SMILES, score, support and steps. Only 1 of 41 hits (seed 0) and 1 of 32 (seed 2) had a single
candidate; the median hit sits inside 17-28 candidates and the perfect-selector ceiling is
`0.2135` against `0.0968` on seed 0. There is a real set to choose from.

No available feature ranks it. Delta MRR@25 against the current order, three splits:

| feature | seed 0 | seed 1 | seed 2 |
|---|---:|---:|---:|
| `support` descending | +0.0118 | -0.0109 | -0.0162 |
| absolute mass error ascending | -0.0158 | -0.0035 | -0.0130 |
| Tanimoto to parent descending | -0.0176 | -0.0042 | -0.0215 |
| `steps` ascending | 0.0000 | 0.0000 | 0.0000 |
| spectral score (MetFrag-lite), protonated | +0.0214 | +0.0024 | **-0.0375** |

The pre-registered gate needed the same sign on seeds 1 and 2; nothing clears it. `steps` is a
no-op, not a measurement, because candidates in one list almost always share a step count. The
spectral row is broken out by adduct because `casmi.frag_rescore._carriers` has no branch for
`[2M+Na]+`, `[2M+H]+` or `[2M-H]-`, and those are 93/177 of seed-0 spectra; even restricted to
protonated spectra the sign flips at seed 2. The headroom is large and the spectral score makes
it *worse* there, so the gap is not a missing scorer.

Two instrument faults found while measuring, both worth remembering.

`fragment_levels` calls a `njit(cache=True)` kernel. Run as `python scripts/x.py` with the
**repository root** absent from `sys.path`, numba cannot reload the cached module,
`fragment_levels` returns `None` for every candidate, every score becomes `None`, the sort
becomes a no-op, and the selector reports `delta = 0.0000` — which reads exactly like "no
effect". The first run produced that number. `scripts/eval_c3_edit_selector.py` now inserts both
the root and `src/`, and warns loudly when every query has zero spread.

`scripts/build_timstof_holdout_keys.py` takes `pd.unique(subset["key"])` from a key-sorted
parquet and cuts `[:192]`, so all 192 queries are the alphabetically-first keys (`AAA…`) while
the gallery is uniform A-Z. Sorting candidates by InChIKey string therefore promotes the truth
to rank 1 in 38/41 hits and lifts MRR `0.0968 -> 0.2057` against a `0.2135` ceiling — a large
apparent discovery that is pure split artefact. Any selector keyed on lexicographic InChIKey
order will win falsely here. Because the key is a hash the query set is still a random chemical
sample, so the fault damages *selection* experiments, not *rate* estimates.

Do not build an LTR selector on these features. The prerequisite for returning is a spectral
scorer that is correct on dimer adducts and discriminating across formulae; `casmi.frag_rescore`
is built to separate isomers *within* one formula and is neither. Read
`docs/research/c3-edit-selector-result.md`.

### The timsTOF domain is a synthetic library with no public overlap

Measured 2026-11-16 against the two structure libraries on disk. Sampled InChIKey14 from
`data/raw/train.parquet` and matched against
`data/external/casmi26_panel/pubchemlite_annotations.parquet` (385,760 keys) and
`artifacts/datasets/coconut/coconut_casmi26_keys.parquet` (466,617 keys):

| structure source | in PubChemLite | in COCONUT |
|---|---:|---:|
| competition train, all instruments | 9.3% | 10.2% |
| competition train, timsTOF only | **0.3%** | — |
| edit-channel candidates (generated from the timsTOF gallery) | **0.01%** | 0.0% |

The key spaces agree — RDKit reproduces COCONUT's own keys exactly (thioanisole gives
`HNKJADCVZUBCPG`), and 9-10% of train matches — so this is chemistry, not a key mismatch. The
timsTOF subset is a synthetic screening library with almost no public-library overlap, which
explains three things at once: why COCONUT/PubChem candidate injection scores near zero on
timsTOF, why the MassBank Class-3 proxy behaves nothing like it, and why "is this candidate in a
public library" is useless as a ranking feature here (it ranks nothing: 0 of 3029 seed-0
candidates are in COCONUT). The structures the pipeline does cover for timsTOF come from the
contest's own large internal pool, not from anything public.

Consequence for Class 3 on the hidden test: no external library will supply the structure, so
generation or analogue editing is the only route, and both are closed on ranking.

**The test set contains no dimer adducts.** `data/raw/test.parquet` has 1213 rows and seven
adduct values, all monomeric (79% `[M+H]+`, 16% `[M-H]-`), while the train timsTOF subset is
28.7% `[2M+...]` — the host filtered multimers out. So the protonated subset is the one that
resembles the test, and every internal timsTOF measurement that mixes in dimers is measuring a
domain the test does not have. Fixing dimer handling is still worth doing for internal
correctness: `adduct_delta` returned `None` for the whole family until 2026-11-16, which broke
`neutral_mass` for 14.1% of train and 28.7% of its timsTOF subset, and silently disabled
`c3_salt_tail`, `c3_dreams_channel` and the fragment scorer on those rows. The dimer entries
live in `MULTIMER_ADDUCTS`, deliberately **not** in `ADDUCTS`: every caller of `adduct_delta`
computes `mz - delta` itself and would get twice the right mass, so only `neutral_mass`
divides. But do not expect it to move the leaderboard.

### MassBank Class-3 key-disjoint holdout: measured signal

The MassBank-specific vocabulary is separate from the timsTOF vocabulary above.
`scripts/build_massbank_class3_split.py` creates deterministic 64-query splits
after excluding the Class-3 proxy, competition train, COCONUT, PubChem candidates
and external evaluation keys. Vocabulary mining then sees only the remaining
MassBank gallery.

On split A, 16 parents plus vocabulary raised exact Recall@25 from `6/64` to
`15/64` and generated MRR@25 from `0.0453` to `0.1112` (paired delta `+0.0659`,
95% CI `[+0.0029, +0.1371]`, `P(better) = 0.9807`). Split B repeated `4/64` to
`13/64`; on the 42 queries absent from split A it repeated `2/42` to `8/42`
(MRR `0.0238` to `0.1111`). Parent count 32 did not improve split A over 16.

Treat this as domain-matched MassBank evidence, not a hidden timsTOF gain. Read
`docs/research/massbank-class3-holdout.md` before integrating the MassBank vocabulary,
changing split exclusions, or claiming submission impact.

The cross-domain check rejected that vocabulary on timsTOF: it dropped Recall@25
from `17/192` to `14/192` on seed 0 and from `9/192` to `6/192` on seed 1.
The merged timsTOF+MassBank vocabulary kept `17/192` on seed 0 but reduced MRR
from `0.04885` to `0.04563`; seed 1 moved `9/192` to `10/192` while MRR fell
slightly. Keep the MassBank vocabulary out of the timsTOF channel.

### Class-2 candidate union: measured offline gain

`scripts/eval_c2_candidate_union.py` measures a deployable tail-safe union on
the fixed 248-query MassBank Class-2 domain. The original base list scores
`0.4509 MRR@25`; union + GLACIER at weight `0.5` with rank 1 protected scores
`0.4775`, paired `+0.0266`, 95% CI `[+0.0160, +0.0380]`. The full union scores
`0.4886` but changes rank 1 and is not the selected rule.

The current best public notebook is `0.487` and is pulled into
`kaggle/pulled-487`. Use `kaggle/fork-c2union-487smoke` to validate the real
pipeline on 12 visible molecules before submitting; its fast-commit sibling does
not create `e004_candidate_inputs.json`. The older `0.479` fork is kept only for
reproducibility. Do not call the union a submission improvement until the
`0.487` smoke run and Kaggle score finish. Read
`docs/research/class2-candidate-union.md` before changing source weights, GLACIER weight,
library gate, or rank-1 protection.

### Class-2 learned ranker: strong in-domain, negative transfer

`scripts/train_c2_ltr_ranker.py` trains a LightGBM `lambdarank` on the fixed
248-query MassBank Class-2 domain (15,695 candidate rows, 64 features, 5 repeat
× 5 fold GroupKFold). In-domain OOF: base `0.4509`, tail-safe GLACIER `0.4775`,
tail-safe LTR `0.5114` (paired `+0.0604`, 95% CI `[+0.0472, +0.0745]`), full LTR
`0.6034`.

That model does not transfer to the timsTOF holdout. With GLACIER features
removed and the same feature builder, tail-safe LTR drops from `0.8052` to
`0.7866` (paired `-0.0186`, 95% CI `[-0.0279, -0.0096]`); full LTR drops to
`0.7588`. A small MLP trained on the RTX 3060 reproduces the same pattern.

The holdout's `prefusion` list has the truth at rank 1 for 191/200 FULL
molecules because the static candidate pool and FPNet still contain the
evaluation structures. Any ranker using `prefusion`/`base_tail`/
`fusion_overflow` can show fake `0.98` holdout MRR. Audit provenance before
using those columns.

Do not wire this ranker into a submission. The next valid step is a separate
timsTOF development set with evaluation keys removed from the pool and a
fold-safe FPNet. Read `docs/research/class2-ltr-ranker.md` and keep
`artifacts/c2_ltr_transfer_smoke/report.json` as the negative control.

### Class-2 honest source-count mass prior: gated positive, transfer-neutral

The selected rule is not the old six-source/GLACIER surface. It uses only
`base` and `engine2` support, examines ranks 2-3, and moves a candidate to rank
1 only when the leader is more than `5 ppm` from the `-1.5 ppm` center and the
replacement is within `3 ppm` in both honest sources. Candidate identity,
list length and coverage are unchanged.

On the 248-query MassBank Class-2 domain, this raises base MRR@25 from
`0.4509199593` to `0.4610006045`, top-1 from `0.3427419355` to
`0.3588709677`, with coverage `180/248`. Paired delta is `+0.0100806452`,
95% CI `[+0.0020161290, +0.0208333333]`; 4 better, 0 worse, 244 tied, 18
leader moves and 0 truth-rank loss. The real `library_max <0.9` gate was
replayed: 3/248 queries are gated, and all four beneficial moves remain below
the gate. On the 400-molecule timsTOF holdout the rule is exactly neutral in
MRR, coverage and top-1 (2 leader moves, 0 truth-rank loss).

Reproduce with `scripts/eval_mass_rank_prior.py` (or the dedicated gated report
in `artifacts/c2_honest_mass_prior_gate/report.json`). The runtime overlay is
`kaggle/overlays/class2_honest_mass_prior.py`: it derives neutral mass from
precursor/adduct, recomputes source support from `base` and `engine2`, applies
the library gate, and leaves the submission unchanged on missing inputs.
`scripts/build_class2_honest_variant.py` builds
`kaggle/fork-c2honest-487`, disabling the old union mass prior before appending
the honest overlay once. Kaggle smoke v1 completed with the overlay executed,
`candidate_set_unchanged=true`, and no exception; its visible audit has 12
`library_gate` rows and 388 `too_short` placeholders, so the move branch was not
exercised there. The gated proxy and unit tests cover that branch. It has not
been scored on LB. Submission ref `58265197` was sent at `2026-11-12 07:26 UTC`
and is `PENDING`.

Phase 4 reranks a DreaMS parent pool with the best raw-spectrum cosine, blends
`0.75 * DreaMS + 0.25 * peak cosine`, then keeps 8 parents. With the Phase-5 pool of
`256`, timsTOF Recall@25 is `26/192` on seed 0 and `12/192` on seed 1; generated
MRR@25 is `0.0774` and `0.0406`. The frozen method still scores `0/31` on the MassBank
proxy. The flag is opt-in:

```text
--parent-rerank-spectra --parent-pool 256 --spectral-weight 0.25 --spectral-max-spectra 8
```

A DreaMS-to-Morgan MLP was also trained on timsTOF after excluding the union of both
evaluation holdouts (`126,671` train / `6,666` validation structures). It peaked at
validation soft Tanimoto `0.149` and did not improve parent rerank over raw-spectrum
cosine; fingerprint-only median parent Tanimoto was `0.347`/`0.322` versus
`0.462`/`0.399` for the spectral blend. The checkpoint is deliberately not wired into
the pipeline. Training artifacts live in `artifacts/fp_predictor_run/`.

A newer multimodal spectrum model is trained by
`scripts/train_spectrum_fp_predictor.py`: peak tokens go through a small CNN, DreaMS
embeddings go through a projection, and the shared head predicts Morgan radius-2 bits.
The objective combines BCE with differentiable soft Tanimoto. A 250k-row timsTOF run
used a key-disjoint 5% evaluation holdout and reached validation soft Tanimoto
`0.21436`, versus `0.14902` for the older DreaMS-only MLP. Its 31-query MassBank proxy
binary Tanimoto median was `0.17969`; that is not enough to claim transfer or a
submission gain. The 100k and 250k checkpoints and metrics live in
`artifacts/spectrum_fp_tanimoto100k_v1/` and
`artifacts/spectrum_fp_tanimoto250k_v1/`. Evaluate with
`scripts/eval_spectrum_fp_predictor.py`; do not train on `class3_proxy.parquet`.

The next-step rerank test used `scripts/eval_timstof_fp_rerank.py` on the fixed
192-query timsTOF seed-0 split. Fingerprint parent reranking at weight `0.2`
raised parent structural Tanimoto median from `0.4635` to `0.4758` and Recall@25
from `26/192` to `27/192`, but lowered generated MRR@25 from `0.07737` to
`0.07426` (paired delta `-0.00311`, 95% CI `[-0.01242, +0.00568]`). Direct
candidate scoring at the same weight lowered Recall@25 to `25/192` and MRR@25
to `0.06970`. Both rules are rejected and must not be wired into a submission.
Artifacts are under `artifacts/spectrum_fp_tanimoto250k_v1/`.

A pairwise/listwise parent reranker over DreaMS, peak, fingerprint and mass features
won on an auxiliary validation split but failed the real generation criterion: seed-0
Recall@25 stayed `26/192` and generated MRR@25 fell from `0.0762` to `0.0730`. It is
rejected and recorded in `artifacts/parent_reranker_spike/`. Do not replace the
deterministic spectral blend with it.

A structure-supervised DreaMS retrieval adapter was trained on the RTX 3060 with a
`7 GiB` cap and `0.048 GiB` peak VRAM. It directly aligns cosine geometry with Morgan
Tanimoto instead of predicting fingerprint bits. With 508 evaluation query keys
excluded, validation Top-20 structural Tanimoto rose `0.22740 -> 0.23746`. Frozen
Phase-5 fragment editing then moved timsTOF Recall@25 from `26/192` to `31/192` on seed
0 and from `12/192` to `13/192` on seed 1. Across the 371 unique query keys, paired
Recall@25 delta is `+0.01348`, 95% CI `[0.00000, +0.02695]`, `P(better)=0.96602`;
this is directional evidence, not a strict CI-above-zero gate. MRR did not improve
clearly, and the MassBank Class-3 proxy stayed `0/31`. Keep the adapter as an
in-domain timsTOF retrieval candidate. A fresh seed-2 split with all 192 query
keys excluded from training moved coverage `18/192 -> 21/192` and MRR
`0.05378 -> 0.06557`; paired delta `+0.01179`, 95% CI `[+0.00214, +0.02568]`.
Do not replace the base embedding with the adapter. A symmetric RRF of the base
and adapted top-25 lists (`base_weight=0.5`, `rank_constant=2`) improves seed
0/1/2 MRR to `0.08950/0.04151/0.06129`; across 543 unique keys the paired delta
is `+0.00694`, 95% CI `[+0.00326, +0.01137]`, 18 keys better and 1 worse.
Fragment-support bonus is rejected because it loses on seed 2. Read
`docs/research/dreams-retrieval-adapter.md` and use `scripts/train_dreams_adapter.py` before
changing the loss, split exclusions, checkpoint criterion, or downstream claim.
Use `scripts/build_timstof_holdout_keys.py` for new splits and
`scripts/eval_c3_dreams_ensemble.py` for the paired ensemble report.

`scripts/eval_timstof_analog_editing.py --gallery-instrument all` expands parent
retrieval from the 140k timsTOF structures to all `270,028` unique train keys,
while still excluding the current query keys. With the adapter and 8 parents,
seed 0 keeps `31/192` coverage but moves top-1 `8/192 -> 10/192` and MRR
`0.08067 -> 0.08588`; seed 1 moves coverage `13/192 -> 15/192`, top-1
`5/192 -> 6/192` and MRR `0.03929 -> 0.04606`. Merging the two gallery top-25
lists gives `32/192` on seed 0 and `15/192` on seed 1; across 371 unique keys,
paired MRR delta is `+0.00350`, 95% CI `[-0.00018, +0.00988]`, `P(better)=0.863`.
On the fresh seed-2 all-gallery split, base `18/192` and adapter `21/192`
become `21/192` after the DreaMS/adapter RRF ensemble, with MRR
`0.05378 -> 0.06129`. This remains candidate-channel evidence, not a submission
result. The MassBank proxy still has `0/31` recall despite parent Tanimoto
median rising to `0.242`.
Parent 16 is rejected: seed 0 raises coverage to `33/192` but lowers top-1, and
seed 1 keeps `15/192` while lowering MRR from `0.04606` to `0.04369`; its RRF
with parent 8 adds no seed-1 coverage.
Read `docs/research/class3-solution-research.md` §11-13 and use
`scripts/merge_c3_gallery_channels.py`;
`scripts/eval_c3_dreams_ensemble.py` is the reproducible three-split report.

The external-structure channel in
`scripts/eval_c3_external_fragment_channel.py` now matches COCONUT,
PubChemLite, LOTUS and ChEBI/LMSD against neutral **or precursor-ion** mass,
then scores candidates with MetFrag-lite and only inserts after rank 1. On the
31-case proxy, `top9_m0.02_all` raises coverage `5/31 -> 7/31` and MRR
`0.05794 -> 0.07730` without changing top-1; the two new hits are `c3p027` and
`c3p029`. On the timsTOF seed-0 analog holdout there are zero external exact
hits and MRR stays `0.0044056`. Keep this channel offline and do not describe
proxy coverage as hidden timsTOF generalization. See
`artifacts/c3_external_fragment_channel/report.json`.

Useful commands:

```bash
.venv/bin/python scripts/prepare_gen_train.py --help
.venv/bin/python scripts/train_gen_bf16.py \
    --train artifacts/gen_train_class3_250k_v2.parquet \
    --out artifacts/gen_run_class3 --epochs 6 --batch-size 256 \
    --amp bf16 --maxlen 320 --min-peak-keep 0.25
.venv/bin/python scripts/eval_gen_class3.py \
    --checkpoint artifacts/gen_run_class3/epoch6.pt \
    --proxy artifacts/class3_proxy.parquet --beam-width 25 --maxlen 320
```

External data status, licenses, hashes, and download state live in
`data/external/MANIFEST.md`; source decisions and leakage audits live in
`docs/research/external-ms-data-search.md`. Keep those files authoritative. The March
2026 FragHub POS/NEG snapshots and `scripts/prepare_fraghub_train.py` provide
additional paired experimental spectra in the generator parquet schema.
Enveda-180 public is the highest-value domain-adaptation source: 3,717
InChIKey14 / 14,341 spectra are absent from competition train and none overlap
the current candidate pool, COCONUT, Class-3 proxy, or timsTOF evaluator
union. It is not an exact-hit solution. SpectraVerse and MSnLib are almost
fully covered by train; GNPS remains a secondary source that needs
deduplication and provenance filtering. DreaMS TorchScript produces 1024-d
spectrum embeddings but no SMILES supervision. GeMS/MassIVE can support
encoder pretraining or weak extra pairs only after leakage checks. Every
external training build must exclude
`artifacts/external_training_exclude_keys.parquet`; novel-only builds must also
exclude all competition-train keys.

A controlled Enveda marginal run converted 14,001 novel spectra to the
generator schema, held out 741 keys, and trained matched baseline/external
models (30,000 vs 41,230 rows). Both scored Recall@25 `0` on 400 held-out
Enveda queries, but external training reduced median min mass error from
`383.30` to `3.00 Da` and raised candidates within 0.1 Da from `0/400` to
`61/400`. It did not transfer to the Class-3 MassBank proxy. Read
`docs/research/enveda-external-experiment.md` before treating Enveda as a structure
generation fix; the measured use so far is mass/candidate conditioning.

The 2026-11-11 Kaggle audit is in
`docs/research/kaggle-external-data-research.md`. Open MS/MS has 421,671 spectra but
only 3,353 balanced novel rows / 1,663 keys and zero timsTOF rows; its matched
control/external reranker run is rejected because timsTOF generated and mixed
MRR fell on both seeds. MassBank harmonized retrieval is proxy-only/leakage:
it finds the proxy's own MassBank records but has no timsTOF seed-0 match at
cosine >= 0.5. COCONUT, PubChemLite, LOTUS, ChEBI/LMSD and `np_knowledge` are
candidate/validation resources, not paired generator supervision; their union
has 5/31 proxy identities in a 10 ppm window, but 3 are already in the frozen
candidate list and the 2 new ones are outside the msbuddy top-5 formulas.
Adding them raises the candidate median from 63 to 81; the existing fingerprint
checkpoint then drops coverage from 5/31 to 3-4/31. Do not train another
Class-3 model from these sources unless a new identity-disjoint, paired
timsTOF/QTOF source with public generation code passes both timsTOF holdouts.
Do not select `kaggle/fork-libmatch` without a source/version/checksum pin and
a non-negative MRR check on both timsTOF holdout seeds; its Open MS/MS overlay
is currently an unconfirmed direct-inference experiment.

Precompute DreaMS embeddings once, then pass the same row-ordered `.npy` file to training and proxy evaluation:

```bash
.venv/bin/python scripts/dreams_embed.py \
    --model data/external/dreams_hf/DreaMS_embedding_model_torchscript.pt \
    --parquet artifacts/gen_train_combined.parquet \
    --out artifacts/gen_train_combined_dreams.npy \
    --dtype float16 --id-column key
.venv/bin/python scripts/train_gen_bf16.py \
    --train artifacts/gen_train_combined.parquet \
    --embeddings artifacts/gen_train_combined_dreams.npy \
    --decoder-conditioning --out artifacts/gen_run_dreams --amp bf16
.venv/bin/python scripts/eval_gen_class3.py \
    --checkpoint artifacts/gen_run_dreams/epoch6.pt \
    --proxy artifacts/class3_proxy.parquet \
    --embeddings artifacts/class3_proxy_dreams.npy --beam-width 25
# On Vast, from /workspace:
PYTHONPATH=/workspace:/workspace/src \
  /root/ntl/repo/finetune/.pixi/envs/default/bin/python3.11 \
    eval_timstof_analog_editing.py \
    --train /workspace/gen_train_combined_50k_v5.parquet \
    --embeddings /workspace/gen_train_combined_50k_v5_dreams.npy \
    --out /workspace/timstof_analog_editing_mass.json \
    --max-queries 192 --parents 8 --max-steps 2 \
    --max-per-parent 60 --ppm 10
# Class-3 proxy stress test:
PYTHONPATH=/workspace:/workspace/src \
  /root/ntl/repo/finetune/.pixi/envs/default/bin/python3.11 \
    eval_timstof_analog_editing.py \
    --train /workspace/gen_train_combined_50k_v5.parquet \
    --embeddings /workspace/gen_train_combined_50k_v5_dreams.npy \
    --query /workspace/class3_proxy.parquet \
    --query-embeddings /workspace/class3_proxy_dreams.npy \
    --fragment-vocabulary /workspace/timstof_fragment_vocabulary.json \
    --max-queries 31 --parents 8 --max-steps 2 \
    --max-per-parent 60 --ppm 10
```

The exported DreaMS TorchScript graph stores `_device="cpu"` inside nested modules. `dreams_embed.py` moves every nested `_device` attribute before CUDA inference; without that, TorchScript fails on mixing CPU and CUDA tensors.

On Vast, read `/etc/vast-agents-guide.md` before controlling the instance. The current training image exposes the working Python at the explicit pixi path rather than a bare `python3.11`; discover it from the running command or environment.

## Hard-won constraints

These came from measured failures; violating them costs submissions.

- **Anything the pipeline runs in a subprocess cannot be monkey-patched from the parent.** `Engine.generate` and the file-append tricks both silently do nothing; only `cfg` values cross the boundary. To intervene in generation, construct a fresh `Engine` in the overlay cell. Also `casmi` is not importable in the parent process at all — use RDKit directly (`Chem.MolFromSmiles`, `CalcMolFormula`) instead of `chem.score_key`.
- **Keep rank 1 out of reach of learned models unless measured.** The consensus layer exists because the neural scorer is worse than the pipeline at rank 1; measured, forcing it there drops 0.472 → 0.359.
- **`try/except` around an overlay swallows real breakage.** Every overlay logs an explicit success line and an audit JSON; verify the counts (`changed`, `regroups`, `inserted`), not the absence of a traceback.
- **Submission budget is 5/day, non-cumulative, reset 17:00 UTC**, and is the binding constraint, not GPU. `artifacts/submitted.txt` is the dedup ledger — two submission scripts once double-spent a slot; check it before submitting. Never run parallel submission loops (a rate-limit ban of 29 h was caused that way); `scripts/submit_loop.py` reads `Retry-After` and is the supported path.
- **`/tmp` is tmpfs on this machine** and has been wiped twice. Durable outputs go in `artifacts/`.
- **`artifacts/class3_proxy.parquet` is evaluation-only.** Exclude its `key14` values from every external training set, including FragHub/GNPS rows, and audit the exclusion before training.
- **Generator vocabulary contains only tokens observed in the training SMILES plus the three special tokens.** Adding the full periodic-table token set gives unobserved output classes that can dominate decoding.
- **Feed the generator a normalized precursor.** `bin_spectrum()` returns `(spectrum, precursor_condition)`; evaluator and trainer must both use the second value. Passing raw m/z scales the encoder by roughly 1000×.
- **Evaluate at most 25 unique valid InChIKey14 candidates.** Counting hundreds of generated strings as "Recall@25" produces false metrics and hides rank failures.

## Phase history that explains the layout

The repo accreted one directory per experiment. Roughly in order: local harness and channel experiments (`scripts/eval_*`, `score_channels.py`), holdout end-to-end scoring (`build_holdout*`, `compare_holdout.py`), constant sweeps and tiebreak work (`sweep_tiebreak.py`, `tiebreak_table.py`, `sim_rerank*.py`), the move to the public frontier (`scripts/build_p2s_variant.py`, `kaggle/fork-lb472/`), a formula-level reranker (`scripts/rr_*.py`, `kaggle/rrpack/`, `kaggle/fork-rr/`), and the current Class-3 generator/data work. Old directories are kept because their audits are cited by later decisions; they are not dead code to be cleaned up casually.
