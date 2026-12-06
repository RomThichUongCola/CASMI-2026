# TimsTOF Fragment Vocabulary Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Học vocabulary substituent từ gallery-only và sinh thêm candidate bằng fragment replacement có attachment context.

**Architecture:** Mỗi structure được cắt một bond ngoài vòng bằng RDKit MMPA thành core và substituent. Các substituent phổ biến được gom theo context của nguyên tử gắn vào core, rồi thay ngược vào split của parent DreaMS để tạo candidate; product vẫn phải qua mass/formula, sanitize và InChIKey14 dedup như Phase 2.

**Tech Stack:** Python 3.12, RDKit MMPA/molzip, NumPy, pandas, PyArrow, multiprocessing, unittest.

**Spec:** `docs/superpowers/specs/2026-11-10-class3-timstof-generator-design.md`

## Global Constraints

- Mục tiêu chính là hidden timsTOF; Class-3 proxy chỉ là stress test ngoài domain.
- Không dùng validation loss làm tiêu chí chọn model hoặc thuật toán.
- Không dùng proxy MassBank để train hoặc dựng vocabulary.
- Vocabulary chỉ được mine từ gallery keys; query keys bị loại trước khi fragmentation.
- Không để query key hoặc target structure xuất hiện trong gallery.
- Kết quả dùng ground-truth formula phải được gọi rõ là oracle, không phải end-to-end.
- Mọi tiến trình do mình chạy phải dùng `<8 GiB` VRAM; experiment này chạy CPU.
- Một thay đổi chỉ được giữ nếu Recall@25 tăng trên timsTOF held-out, mass error và valid-SMILES không xấu đi, và kết quả tái lập trên seed thứ hai.

## Review Focus

- Context làm mất phân biệt N-aromatic/N-aliphatic hoặc bond order, dẫn tới thay thế sai hóa trị.
- Substituent quá lớn biến vocabulary thành bản sao scaffold thay vì phép thay thế tổng quát.
- `molzip` ghép sai dummy label hoặc tạo product không sanitize được.
- Query structure bị dùng để mine vocabulary.
- Vocabulary lớn làm số candidate bùng nổ hoặc mass error vượt ppm.

---

### Task 1: Fragment splitting and gallery-only vocabulary

**Files:**
- Create: `src/casmi/fragment_edit.py`
- Create: `scripts/mine_fragment_vocabulary.py`
- Test: `tests/test_fragment_edit.py`

**Interfaces:**
- Consumes: `src/casmi/chem.py::ELEMENT_MASS`
- Produces:
  - `FragmentSplit(core: str, substituent: str, context: str, core_heavy_atoms: int, substituent_heavy_atoms: int)`
  - `FragmentSubstituent(smiles: str, support: int)`
  - `FragmentVocabulary(contexts: dict[str, tuple[FragmentSubstituent, ...]], metadata: dict)`
  - `attachment_context(core_smiles: str) -> str | None`
  - `single_cut_splits(smiles: str, *, min_core_heavy_atoms: int = 5, max_substituent_heavy_atoms: int = 8) -> list[FragmentSplit]`
  - `count_fragment_substituents(smiles: str | Iterable[str], *, min_core_heavy_atoms: int = 5, max_substituent_heavy_atoms: int = 8) -> dict[str, Counter[str]]`
  - `merge_fragment_counts(parts: list[dict[str, Counter[str]]]) -> dict[str, Counter[str]]`
  - `build_fragment_vocabulary(counts: dict[str, Counter[str]], *, min_support: int, top_k_per_context: int, metadata: dict) -> FragmentVocabulary`
  - `FragmentVocabulary.to_dict() -> dict`, `FragmentVocabulary.from_dict(data: dict) -> FragmentVocabulary`
  - `scripts.mine_fragment_vocabulary.select_gallery_smiles(frame: pd.DataFrame, coverage: dict, gallery_limit: int = 0, key_column: str = "key14") -> list[str]`

- [x] **Step 1: Write failing split and context tests**

Assert that anisole produces the O-attachment split:

```python
splits = single_cut_splits("COc1ccccc1")
self.assertIn(
    FragmentSplit("c1ccc(O[*:1])cc1", "C[*:1]", "O|0|1.0|2|0", 7, 1),
    splits,
)
```

Add tests that aromatic N differs from aliphatic N and that attachment degree 2
differs from degree 3 on the same element. Include formal charge in the context
so charged and neutral attachment atoms cannot collide. Invalid SMILES returns
`[]`.

- [x] **Step 2: Run split tests to verify RED**

Run: `.venv/bin/python -m unittest tests.test_fragment_edit`

Expected: import failure because `casmi.fragment_edit` does not exist.

- [x] **Step 3: Implement splits and attachment context**

Use RDKit `rdMMPA.FragmentMol` with one cut, `resultsAsMols=True`. Split the
returned disconnected side-chain molecule, consider both fragment orientations,
require exactly one dummy in the core, reject core `<5` heavy atoms or
substituent `>8` heavy atoms, canonicalize every fragment, and deduplicate the
exact `FragmentSplit`.

- [x] **Step 4: Run split tests to verify GREEN**

Run: `.venv/bin/python -m unittest tests.test_fragment_edit`

Expected: split and context tests pass.

- [x] **Step 5: Write failing vocabulary tests**

Use four ether examples sharing O-attachment contexts. Assert methyl and ethyl
counts are both `2` with `min_support=2`, ordering is support descending then
SMILES, contexts below support are removed, and JSON round-trip preserves
values. Add a selection test proving a query key is excluded even when the
frame contains it.

- [x] **Step 6: Run vocabulary tests to verify RED**

Run: `.venv/bin/python -m unittest tests.test_fragment_edit`

Expected: missing vocabulary functions.

- [x] **Step 7: Implement counting, merging and vocabulary filtering**

Count a `(context, substituent)` at most once per input molecule. Merge counters
from worker chunks additively. Filter by `min_support`, keep at most
`top_k_per_context`, and store deterministic sorted metadata.

- [x] **Step 8: Implement gallery-only miner CLI**

CLI flags:

```text
--train --coverage --out --workers --chunk-size --min-support
--top-k-per-context --min-core-heavy-atoms --max-substituent-heavy-atoms
--gallery-limit --key-column
```

Read `gallery_keys` and `query_keys` from coverage JSON, assert disjoint,
select only gallery rows through `select_gallery_smiles()`, optionally cap that
gallery for smoke tests, deduplicate by molecule key, then mine in chunks with
`ProcessPoolExecutor`. `--key-column` allows the remote combined parquet's
`key` column without creating another parquet copy.
The output must record gallery count, excluded query count and all thresholds.

- [x] **Step 9: Run Task 1 tests and full suite**

Run:

```bash
.venv/bin/python -m unittest tests.test_fragment_edit
.venv/bin/python -m unittest discover -s tests
```

Expected: new tests pass and the previous 71 tests remain green.

---

### Task 2: Fragment replacement candidate generator

**Files:**
- Modify: `src/casmi/fragment_edit.py`
- Test: `tests/test_fragment_edit.py`

**Interfaces:**
- Consumes: `FragmentVocabulary`, `FragmentSplit`, `single_cut_splits()`.
- Produces:
  - `FragmentCandidate(smiles: str, formula: str, mass: float, steps: int, transforms: tuple[str, ...], support: int, core: str, from_substituent: str, to_substituent: str)`
  - `derive_fragment_candidates(parent_smiles: str, target_mass: float, vocabulary: FragmentVocabulary, *, tol_da: float, max_candidates: int = 100, target_formula: str | None = None) -> list[FragmentCandidate]`

- [x] **Step 1: Write failing replacement test**

Build a vocabulary containing an O-context ethyl substituent and derive from
anisole toward ethoxybenzene:

```python
candidates = derive_fragment_candidates(
    "COc1ccccc1",
    monoisotopic_mass("C8H10O"),
    vocabulary,
    tol_da=0.004,
    target_formula="C8H10O",
)
self.assertIn("CCOc1ccccc1", {candidate.smiles for candidate in candidates})
```

Also cover unchanged substituent rejection, formula mismatch rejection, invalid
parent, deduplication, support ordering and candidate cap.

- [x] **Step 2: Run candidate tests to verify RED**

Run: `.venv/bin/python -m unittest tests.test_fragment_edit`

Expected: missing `derive_fragment_candidates`.

- [x] **Step 3: Implement fragment replacement**

For each parent split, look up vocabulary entries by attachment context, skip
the original substituent, zip the parent core with the replacement fragment via
`Chem.molzip`, sanitize, canonicalize, filter exact mass/formula, deduplicate by
SMILES and return candidates sorted by support descending, then mass error, then
SMILES.

- [x] **Step 4: Run Task 2 tests and full suite**

Run:

```bash
.venv/bin/python -m unittest tests.test_fragment_edit
.venv/bin/python -m unittest discover -s tests
```

Expected: all fragment tests and previous tests pass.

---

### Task 3: Integrate fragment candidates into timsTOF evaluator

**Files:**
- Modify: `scripts/eval_timstof_analog_editing.py`
- Modify: `tests/test_eval_timstof_analog_editing.py`

**Interfaces:**
- Consumes: `FragmentVocabulary`, `derive_fragment_candidates()`.
- Produces:
  - `evaluate_query_analog_editing(..., fragment_vocabulary: FragmentVocabulary | None = None, fragment_max_per_parent: int = 100) -> dict`
  - `evaluate_analog_editing(..., fragment_vocabulary: FragmentVocabulary | None = None, fragment_max_per_parent: int = 100) -> dict`
  - CLI flags: `--fragment-vocabulary`, `--fragment-max-per-parent`
  - Per-query diagnostics: `n_manual_generated`, `n_fragment_generated`, method and support in top-25 rows.

- [x] **Step 1: Write failing evaluator integration test**

Use anisole as the top parent and ethoxybenzene as the held-out target. Supply
an O-context fragment vocabulary containing ethyl. Assert the target is
generated even though the manual Phase-2 editor cannot create it:

```python
self.assertTrue(result["target_generated"])
self.assertGreaterEqual(result["n_fragment_generated"], 1)
self.assertEqual(result["generated_top25"][0]["method"], "fragment")
```

Add a manual-only regression assertion that the two existing generated counts
are zero when `fragment_vocabulary=None`.

- [x] **Step 2: Run evaluator tests to verify RED**

Run: `.venv/bin/python -m unittest tests.test_eval_timstof_analog_editing`

Expected: missing vocabulary parameter/functionality.

- [x] **Step 3: Implement candidate merging and scoring**

Generate manual candidates as before, then fragment candidates. Score fragment
support with a bounded bonus:

```python
value = _candidate_score(parent_score, tanimoto, steps)
value *= 1.0 + min(0.25, 0.03 * math.log1p(support))
```

Deduplicate products by InChIKey14 while retaining the highest score. Record
`method="manual"` or `method="fragment"`, support, split core and source/target
substituents in generated diagnostics.

- [x] **Step 4: Load vocabulary in the CLI and report the mode**

Load the JSON with `FragmentVocabulary.from_dict()`. Record whether vocabulary
was enabled, its path and its metadata in the output JSON.

- [x] **Step 5: Run evaluator tests and full suite**

Run:

```bash
.venv/bin/python -m unittest tests.test_eval_timstof_analog_editing
.venv/bin/python -m unittest discover -s tests
```

Expected: all tests pass.

---

### Task 4: Mine full gallery vocabulary and run held-out experiments

**Files:**
- Remote input: `/workspace/train_unique_structures.parquet`
- Remote input: `/workspace/timstof_candidate_coverage.json`
- Remote output: `/workspace/timstof_fragment_vocabulary.json`
- Local outputs:
  `artifacts/timstof_fragment_vocabulary.json`,
  `artifacts/timstof_fragment_editing_mass.json`,
  `artifacts/timstof_fragment_editing_seed1.json`
- Local report: `docs/timstof-fragment-vocabulary.md`

**Interfaces:**
- Consumes the miner and evaluator CLIs from Tasks 1-3.
- Produces a gallery-only vocabulary and reproducible seed-0/seed-1 measurements.

- [x] **Step 1: Upload miner dependencies and run a 5k smoke mine**

Upload `train_unique_structures.parquet`, the coverage JSON, source modules and
both scripts. Run with `--gallery-limit 5000 --workers 1` and inspect the first
5,000 selected gallery rows.

Expected: vocabulary JSON is valid, contains the O-attachment context, and has
nonzero substituents at `min_support=5`.

- [x] **Step 2: Mine the complete gallery**

Run with `--workers 8 --chunk-size 500 --min-support 5
--top-k-per-context 40`. Assert gallery-query key intersection is zero and
record fragment counts per context and extraction runtime.

- [x] **Step 3: Run seed-0 fragment experiment**

Run 192 queries, 8 parents, mass-only, with the learned vocabulary. Compare
Recall@25, generated MRR@25, mixed MRR@25, median generated candidate count,
median fragment candidate count and mass error against Phase 2.

- [x] **Step 4: Run seed-1 reproduction**

Repeat with `--seed 1`. Keep the vocabulary unchanged. A change is accepted only
if Recall@25 does not regress on either seed and improves on at least one.

- [x] **Step 5: Audit output invariants**

Assert query/gallery disjointness, no parent key leak, fragment candidate
mass errors within `10 ppm`, valid formulas, rank bounds and source counts.

- [x] **Step 6: Write the report and update pointers**

Write `docs/timstof-fragment-vocabulary.md`, update
`docs/timstof-analog-editing.md`, `docs/generator-data-analysis.md` and
`CLAUDE.md` only with measured conclusions. If the experiment loses, record the
failure and keep the Phase-2 default.

---

### Task 5: Class-3 proxy stress test

**Files:**
- Modify: `scripts/eval_timstof_analog_editing.py`
- Modify: `tests/test_eval_timstof_analog_editing.py`
- Output: `artifacts/class3_proxy_fragment_editing.json`

**Interfaces:**
- Consumes: full gallery table, proxy embeddings and the unchanged Phase-3
  vocabulary.
- Produces:
  - `build_external_query_table(frame: pd.DataFrame, embeddings: np.ndarray, *, key_column: str) -> pd.DataFrame`
  - `evaluate_external_queries(frame, embeddings, query_frame, query_embeddings, *, key_column, instrument, parents, max_steps, max_per_parent, ppm, chunk_size, oracle_formula, fragment_vocabulary, fragment_max_per_parent) -> dict`
  - CLI flags: `--query`, `--query-embeddings`, `--query-key-column`

- [x] **Step 1: Write failing external-query tests**

Add a table-normalization test that maps `key14` to `key`, preserves mass/formula
and embedding order. Add an overlap test proving the external evaluator rejects a
query key if that key also exists in the train gallery. Use the anisole →
ethoxybenzene fixture to prove fragment generation works through the external
query path.

- [x] **Step 2: Run evaluator tests to verify RED**

Run: `.venv/bin/python -m unittest tests.test_eval_timstof_analog_editing`

Expected: missing external-query functions and CLI behavior.

- [x] **Step 3: Implement external query evaluation**

Build the train gallery from timsTOF train rows, build a normalized query table
from the proxy, assert complete key disjointness, run one DreaMS top-k matrix,
and reuse `_evaluate_query_with_parents()` unchanged. The output must identify
`evaluation_mode="external_query"` and record both key sets.

- [x] **Step 4: Run the Class-3 proxy experiment**

Run all 31 proxy cases with the same 8-parent, mass-only, Phase-3 vocabulary.
Report Recall@25, generated/mixed MRR@25, exact generation, fragment candidate
counts, mass error and per-case method.

- [x] **Step 5: Audit and report**

Assert no proxy key exists in gallery, no parent key leak, no invalid candidate
mass, and local/remote hashes match. Update the Phase-3 report with the proxy
result explicitly labeled out-of-domain stress test, not a selection metric.

- [x] **Step 6: Run the final full suite**

Run: `.venv/bin/python -m unittest discover -s tests`

Expected: every test passes.
