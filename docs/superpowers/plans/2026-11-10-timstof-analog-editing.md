# TimsTOF Analog Editing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Sinh ứng viên Class-3 bằng graph edit có kiểm soát từ analog phổ và đo Recall@25, MRR trên timsTOF key holdout.

**Architecture:** Tái dùng split theo `inchikey14` và DreaMS top-k của phase 1. Mỗi parent được áp các SMARTS edit có delta công thức xác định, lọc theo mass hoặc công thức oracle, khử trùng theo InChIKey14, rồi xếp hạng bằng tín hiệu analog phổ kết hợp Tanimoto với parent. Kết quả được báo riêng cho generated-only và danh sách trộn với gallery trong cùng cửa sổ mass.

**Tech Stack:** Python 3.12, RDKit, NumPy, pandas, PyArrow, unittest, DreaMS `.npy`.

**Spec:** `docs/superpowers/specs/2026-11-10-class3-timstof-generator-design.md`

## Global Constraints

- Mục tiêu chính là hidden timsTOF; Class-3 proxy chỉ là stress test ngoài domain.
- Không dùng validation loss làm tiêu chí chọn checkpoint hoặc thuật toán.
- Không dùng proxy MassBank để train hay dựng gallery.
- Không để key của query xuất hiện trong gallery.
- Kết quả dùng ground-truth formula phải được gọi rõ là oracle, không phải end-to-end.
- Mọi tiến trình do mình chạy phải dùng `<8 GiB` VRAM; experiment phase này chạy CPU và không giữ tensor trên GPU.

## Review Focus

- Hai bước edit làm số ứng viên bùng nổ và vượt thời gian chạy.
- SMARTS tạo sản phẩm không sanitize được hoặc tạo lại đúng SMILES parent.
- Cùng InChIKey14 lọt nhiều lần do khác biểu diễn SMILES.
- Query key hoặc target structure lọt vào gallery khi split.
- Formula oracle bị báo nhầm thành chất lượng suy luận từ phổ.

---

### Task 1: Controlled analog editor

**Files:**
- Create: `src/casmi/analog_edit.py`
- Test: `tests/test_analog_edit.py`

**Interfaces:**
- Consumes: `src/casmi/chem.py::monoisotopic_mass`.
- Produces:
  - `DerivedCandidate(smiles: str, formula: str, mass: float, steps: int, transforms: tuple[str, ...])`
  - `matching_edit_combinations(delta_da: float, tol_da: float, max_steps: int = 2) -> list[tuple[tuple[str, ...], float]]`
  - `derive_analogs(parent_smiles: str, target_mass: float, *, tol_da: float, max_steps: int = 2, max_candidates: int = 60, target_formula: str | None = None) -> list[DerivedCandidate]`

- [ ] **Step 1: Write failing editor tests**

Tests must assert:

```python
hydroxyl = derive_analogs(
    "c1ccccc1",
    monoisotopic_mass("C6H6O"),
    tol_da=0.004,
    max_steps=1,
    target_formula="C6H6O",
)
self.assertIn("Oc1ccccc1", {candidate.smiles for candidate in hydroxyl})

anisole = derive_analogs(
    "c1ccccc1",
    monoisotopic_mass("C7H8O"),
    tol_da=0.004,
    max_steps=2,
    target_formula="C7H8O",
)
self.assertIn("COc1ccccc1", {candidate.smiles for candidate in anisole})

rejected = derive_analogs(
    "c1ccccc1",
    monoisotopic_mass("C6H6O"),
    tol_da=0.004,
    max_steps=1,
    target_formula="C7H8O",
)
self.assertEqual(rejected, [])
```

Also cover an invalid parent returning `[]`, duplicate products being removed, and the candidate cap being enforced.

- [ ] **Step 2: Run test to verify RED**

Run: `.venv/bin/python -m unittest tests.test_analog_edit`

Expected: import failure because `casmi.analog_edit` does not exist.

- [ ] **Step 3: Implement the editor**

Use the chemistry edit table recovered from the archived CASMI derivative channel:
hydroxyl, methyl, methoxy, acetyl, malonyl, sugar, sulfate, prenyl, ethyl,
hydrogenation/dehydrogenation, carboxyl, amine, chloro, acyl decorations, and
their inverse removals. Store each rule as `(SMARTS, formula_delta)`.

`matching_edit_combinations` enumerates one- and two-rule combinations and keeps
only those whose monoisotopic formula delta is within `tol_da`. `derive_analogs`
applies matching combinations in order, sanitizes every product, canonicalizes
SMILES, removes the unchanged parent and duplicates, optionally filters exact
formula, and returns at most `max_candidates`.

- [ ] **Step 4: Run editor tests to verify GREEN**

Run: `.venv/bin/python -m unittest tests.test_analog_edit`

Expected: all editor tests pass.

- [ ] **Step 5: Run the full suite**

Run: `.venv/bin/python -m unittest discover -s tests`

Expected: previous 60 tests plus new editor tests pass.

---

### Task 2: Query evaluator and leakage guards

**Files:**
- Create: `scripts/eval_timstof_analog_editing.py`
- Modify: `scripts/eval_gen_candidate_coverage.py`
- Create: `tests/test_eval_timstof_analog_editing.py`
- Modify: `tests/test_eval_gen_candidate_coverage.py`

**Interfaces:**
- Consumes:
  - `build_molecule_table()` from `eval_gen_candidate_coverage.py`
  - `split_keys()` from `train_gen_bf16.py`
  - `derive_analogs()` from Task 1
  - `top_k_cosine()` from `diagnose_dreams_retrieval.py`
- Produces:
  - `split_molecules_by_key(molecules: pd.DataFrame, *, seed: int, val_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]`
  - `evaluate_query_analog_editing(query: pd.Series, gallery: pd.DataFrame, *, parents: int, max_steps: int, max_per_parent: int, ppm: float, target_formula: str | None) -> dict`
  - `summarize_analog_editing(rows: list[dict]) -> dict`
  - CLI flags: `--train`, `--embeddings`, `--out`, `--instrument`, `--val-fraction`, `--seed`, `--max-queries`, `--parents`, `--max-steps`, `--max-per-parent`, `--ppm`, `--chunk-size`, `--oracle-formula`

- [ ] **Step 1: Write failing split test**

Add a test showing that `split_molecules_by_key` returns disjoint key sets and
preserves every input row exactly once.

- [ ] **Step 2: Run the split test to verify RED**

Run: `.venv/bin/python -m unittest tests.test_eval_gen_candidate_coverage`

Expected: import failure because `split_molecules_by_key` is not defined.

- [ ] **Step 3: Implement and refactor the split helper**

Move the current split logic out of `evaluate_candidate_coverage()` into
`split_molecules_by_key()`, then make the existing coverage evaluator consume
it. Do not change the coverage calculation or output schema.

- [ ] **Step 4: Run coverage tests to verify GREEN**

Run: `.venv/bin/python -m unittest tests.test_eval_gen_candidate_coverage`

Expected: all coverage tests pass.

- [ ] **Step 5: Write failing evaluator tests**

Use a synthetic gallery with benzene as the top DreaMS neighbor and phenol as
the query target. The editor must generate phenol from benzene in one
hydroxylation. Assert:

```python
self.assertEqual(result["generated_exact_hits"], 1)
self.assertEqual(result["mixed_exact_hits"], 1)
self.assertEqual(result["target_generated"], True)
self.assertNotIn("QUERY", result["parent_keys"])
```

Add metric tests for Recall@25 and reciprocal rank, including a hit outside
top 25 producing zero recall.

- [ ] **Step 6: Run evaluator tests to verify RED**

Run: `.venv/bin/python -m unittest tests.test_eval_timstof_analog_editing`

Expected: import or missing-function failure.

- [ ] **Step 7: Implement query evaluation**

For each query:

1. retrieve top parents by DreaMS cosine from key-disjoint gallery;
2. generate products from each parent with the Task 1 editor;
3. reject products outside the ppm window and, in oracle mode, outside the
   exact ground-truth formula;
4. score every generated candidate using parent spectral similarity, candidate
   parent Tanimoto and edit-step penalty;
5. rank generated-only candidates and a mixed list containing key-disjoint
   gallery molecules in the same mass/formula window;
6. deduplicate by InChIKey14 and compare against the query target key.

The mixed list must keep both candidate sources visible in diagnostics. Record
valid unique count, min/median mass error, generated rank and mixed rank.

- [ ] **Step 8: Implement summary and CLI**

`summarize_analog_editing` reports:

- `generated_exact_rate`
- `generated_recall25`
- `generated_mrr`
- `mixed_recall25`
- `mixed_mrr`
- median generated/mixed candidate counts
- median minimum generated mass error in ppm
- median maximum parent Tanimoto
- whether the run used oracle formula

The CLI must fail if query and gallery keys overlap.

- [ ] **Step 9: Run evaluator tests to verify GREEN**

Run: `.venv/bin/python -m unittest tests.test_eval_timstof_analog_editing`

Expected: all evaluator tests pass.

- [ ] **Step 10: Run the full suite**

Run: `.venv/bin/python -m unittest discover -s tests`

Expected: every test passes with no warnings from project code.

---

### Task 3: Remote timsTOF experiment

**Files:**
- Remote input: `/workspace/gen_train_combined_50k_v5.parquet`
- Remote embeddings: `/workspace/gen_train_combined_50k_v5_dreams.npy`
- Remote scripts: `/workspace/eval_gen_candidate_coverage.py`,
  `/workspace/eval_timstof_analog_editing.py`
- Remote package files: `/workspace/src/casmi/__init__.py`,
  `/workspace/src/casmi/chem.py`, `/workspace/src/casmi/analog_edit.py`
- Local outputs:
  `artifacts/timstof_analog_editing_mass.json`,
  `artifacts/timstof_analog_editing_formula_oracle.json`
- Local report: `docs/timstof-analog-editing.md`

**Interfaces:**
- Consumes the CLI from Task 2 and the existing remote timsTOF split.
- Produces reproducible JSON reports and a measurement summary.

- [ ] **Step 1: Upload the two scripts**

Copy both scripts and the three package files to `/workspace`, then run a
syntax check with the SSH remote environment and
`PYTHONPATH=/workspace/src:/workspace`:

```bash
ssh -p 32098 root@1.193.137.196 \
  '/root/ntl/repo/finetune/.pixi/envs/default/bin/python3.11 -m py_compile \
  /workspace/eval_gen_candidate_coverage.py \
  /workspace/eval_timstof_analog_editing.py'
```

Expected: exit code 0.

- [ ] **Step 2: Run a small smoke test**

Run 8 queries with `--parents 4`, mass-only. Expected: JSON is created, there
are nonzero generated candidates, and no key overlap assertion fails.

- [ ] **Step 3: Run the mass-only experiment**

Run 192 queries with `--parents 8`, `--max-steps 2`, `--max-per-parent 60`,
`--ppm 10`. Do not use the GPU. Expected runtime remains bounded and output JSON
contains 192 query rows.

- [ ] **Step 4: Run the oracle-formula diagnostic**

Repeat with `--oracle-formula`. Expected: candidate counts fall, exact
generation and ranking metrics are reported separately, and the output names
the run as oracle.

- [ ] **Step 5: Validate leakage and metric invariants**

Check every row and assert:

- `target_generated` agrees with `generated_rank is not None`;
- a generated rank is between 1 and the generated list length;
- a mixed rank is between 1 and the mixed list length;
- no parent key equals the query target key;
- all generated mass errors are within the requested ppm window.

- [ ] **Step 6: Copy outputs and write the report**

Copy both JSON files into `artifacts/`. Write
`docs/timstof-analog-editing.md` with the exact commands, split size, parent
count, candidate counts, Recall@25, MRR, exact-generation rate, mass errors and
an explicit distinction between mass-only and formula-oracle results.

- [ ] **Step 7: Update progress ledger**

Record commands, output paths, pass/fail status and any deviations. If the
experiment is weak, record the measured failure instead of tuning on the
evaluation split.
