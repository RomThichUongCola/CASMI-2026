# TimsTOF Candidate Coverage Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Đo candidate coverage trên timsTOF key holdout trước khi xây generator.

**Architecture:** Một script phân tích độc lập gom nhiều phổ theo molecule, tạo key split,
tính embedding trung bình, rồi đo exact/formula/mass/analog coverage so với gallery train.

**Tech Stack:** Python 3.12, NumPy, pandas, PyArrow, RDKit, unittest, DreaMS `.npy`.

**Spec:** `docs/superpowers/specs/2026-11-10-class3-timstof-generator-design.md`

## Global Constraints

- Mục tiêu chính là hidden timsTOF; Class-3 proxy chỉ là stress test ngoài domain.
- Không dùng validation loss làm metric quyết định.
- Không dùng key trong holdout làm candidate.
- Không dùng proxy MassBank để train hoặc dựng gallery.
- VRAM của tiến trình do mình chạy phải `<8 GiB`; phase này chỉ dùng CPU nhưng
  mọi lệnh GPU sau này phải giữ giới hạn `--vram-limit-gib 7.5`.

## Review Focus

- Molecule có nhiều phổ nhưng bị biến thành nhiều query trùng key.
- Candidate cùng key với query lọt vào gallery.
- Mass window dùng neutral mass thô thay vì ppm tương đối.
- Formula thiếu/không parse được làm hỏng toàn bộ batch.
- Analog retrieval đúng spectrum nhưng không đủ gần structure.

---

### Task 1: Molecule-level coverage helpers

**Files:**
- Create: `scripts/eval_gen_candidate_coverage.py`
- Test: `tests/test_eval_gen_candidate_coverage.py`

**Interfaces:**
- Produces:
  - `mean_normalized_embeddings(rows: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray]`
  - `ppm_within(target_mass: float, candidate_masses: np.ndarray, ppm: float) -> np.ndarray`
  - `coverage_summary(rows: list[dict]) -> dict`

- [ ] **Step 1: Write failing tests**

Tests cover multi-spectrum averaging, scale invariance, ppm boundaries and
empty candidate behavior.

- [ ] **Step 2: Run tests to verify RED**

Run:
`.venv/bin/python -m unittest tests.test_eval_gen_candidate_coverage`

Expected: import failure because the module does not exist.

- [ ] **Step 3: Implement the three helpers**

Average L2-normalized spectrum embeddings, compute relative ppm masks, and
summarize median/count metrics without hidden global state.

- [ ] **Step 4: Run tests to verify GREEN**

Run:
`.venv/bin/python -m unittest tests.test_eval_gen_candidate_coverage`

Expected: all helper tests pass.

---

### Task 2: TimsTOF split and coverage CLI

**Files:**
- Modify: `scripts/eval_gen_candidate_coverage.py`
- Test: `tests/test_eval_gen_candidate_coverage.py`

**Interfaces:**
- Consumes: helpers from Task 1 and `split_keys()` from `train_gen_bf16.py`.
- Produces:
  - `build_molecule_table(frame: pd.DataFrame, embeddings: np.ndarray, instrument: str) -> pd.DataFrame`
  - `evaluate_candidate_coverage(...) -> dict`
  - CLI flags: `--train`, `--embeddings`, `--out`, `--max-queries`,
    `--val-fraction`, `--k`, `--ppm`, `--chunk-size`, `--instrument`.

- [ ] **Step 1: Write failing test for molecule grouping**

Two spectra of one key must become one row, mass is the median, SMILES is the
first non-null value, and the embedding is the normalized mean.

- [ ] **Step 2: Run test to verify RED**

Expected: `build_molecule_table` is not defined.

- [ ] **Step 3: Implement molecule grouping**

Filter the requested instrument, group by `key`, and preserve deterministic
row order.

- [ ] **Step 4: Run test to verify GREEN**

Expected: the grouping test passes.

- [ ] **Step 5: Implement coverage evaluation**

Create disjoint train/query key sets with `split_keys()`, compute formula and
mass-window candidate counts, run DreaMS cosine retrieval, and compute
structure Tanimoto to retrieved candidates.

- [ ] **Step 6: Run full local suite**

Run:
`.venv/bin/python -m unittest discover -s tests`

Expected: every test passes.

---

### Task 3: Run phase-1 experiment on Vast

**Files:**
- Remote script: `/workspace/eval_gen_candidate_coverage.py`
- Output: `/workspace/timstof_candidate_coverage.json`
- Local report: `docs/generator-data-analysis.md`

**Interfaces:**
- Consumes the CLI from Task 2 and remote assets:
  `/workspace/gen_train_combined_50k_v5.parquet`,
  `/workspace/gen_train_combined_50k_v5_dreams.npy`.
- Produces a JSON coverage report and a short interpretation.

- [ ] **Step 1: Upload changed script**

Use `scp` to copy the script to `/workspace`.

- [ ] **Step 2: Run timsTOF coverage**

Run with at most 192 queries and report exact/formula/mass/analog coverage.

- [ ] **Step 3: Validate output**

Assert query keys and gallery keys are disjoint; report exact-hit count and
candidate counts by formula/mass.

- [ ] **Step 4: Update the analysis report with measured timsTOF coverage**

Record the JSON path, query count, candidate counts and structural similarity
thresholds. Do not claim generator quality before the analog generator has
been run.

