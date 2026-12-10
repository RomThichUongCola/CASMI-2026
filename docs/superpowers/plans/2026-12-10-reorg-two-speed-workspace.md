# Reorg hai tốc độ CASMI-2026 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Tái cấu trúc repo thành workspace hai tốc độ (docs tổng hợp, experiments theo model với toolchain mới, pipeline_sim stage-cache, rsync vastai) mà không phá nhịp nộp 5 lượt/ngày.

**Architecture:** Git mv theo nhánh an toàn trên `main` (commit snapshot trước, không đụng `kaggle/` + `artifacts/`); pipeline_sim materialise engine từ base64 blob của notebook (verify SHA-256 pin) rồi bọc từng stage thành module có I/O parquet/npy rõ ràng và cache key = SHA-256(stage, config, input hashes); mọi dữ liệu bền đi qua `artifacts/`.

**Tech Stack:** Python 3.12 + uv; PyTorch Lightning, hydra-core, loguru (deps mới); ruff + ty (dev tools); rsync/SSH cho vast1; unittest cho tests.

**Spec:** `docs/superpowers/specs/2026-12-10-reorg-two-speed-workspace-design.md` (đã duyệt).

## Global Constraints

- Deadline cuộc thi 2026-12-14; mốc reorg **xong 12/12**; `analysis/` + `kaggle_prep/` được phép bỏ nếu kẹt (user chốt).
- KHÔNG đụng `kaggle/` (trừ không) và `artifacts/` — nhịp nộp phụ thuộc chúng.
- Mọi dời file = `git mv`, không copy-xoá; commit snapshot trước khi dời.
- Smoke gate pipeline_sim = **byte-identical `submission.csv` trên 12 visible molecules**.
- Decision-file rule **warn-only**, áp mọi commit code (user chốt).
- Dữ liệu bền chỉ vào `artifacts/` (`/tmp` là tmpfs).
- Notebook nền: base `sanpier/casmi26-lb-0-531-neural-rank-1-swap` + H20d stacker (f524); nguồn sự thật = cell notebook + SHA-256 pin, KHÔNG dịch từ `p2s_code/`/`v43_v4code/`/`ours_bundle/`.
- Docs mới viết tiếng Việt; jargon kỹ thuật giữ nguyên.
- vast1: host `vast1` trong ~/.ssh/config, hostname `24e84c47a5dc`, ổ 60 GB ĐẦY (còn ~502 MB) — phải dọn trước khi pull cache về.

## Review Focus

1. **Patch miss câm trong builder notebook** — tái cấu trúc không được làm gãy builder nào; kỳ vọng: `unittest discover` vẫn PASS và mọi builder sống chạy dry-mode không lỗi import. *Test: Task 5 (checker tham chiếu) + unittest discover mỗi task dời.*
2. **Cache key cũ bị tái sử dụng sau khi đổi config** — kỳ vọng: đổi 1 byte trong config hoặc input tạo cache key mới; *Test: Task 8.*
3. **rsync up ghi đè nửa chừng / sai host** — kỳ vọng: preflight in hostname + df, dừng nếu hostname ≠ `24e84c47a5dc`; *Test: Task 13 (status mode chỉ đọc).*
4. **Smoke gate giả-pass (khác thứ tự dòng/trailing newline)** — kỳ vọng: so sánh byte-exact, khác 1 byte là FAIL; *Test: Task 12.*
5. **Tham chiếu chết sau khi dời (CLAUDE.md, tests/, trail learnings)** — kỳ vọng: mọi script được CLAUDE.md/tests trỏ tới còn ở đường dẫn khả dụng; *Test: Task 5 checker + Task 16.*

---

## Milestone A — ngày 10–11/12 (phải xong trước nhịp nộp chiều 11/12)

### Task 1: Snapshot commit + dọn junk khỏi git

**Files:**
- Modify: `.gitignore`
- Commit: toàn bộ working tree H19–H22 (kaggle/phase-h19..h22, scripts mới, learnings)

**Interfaces:** Produces: `main` sạch, mọi file cần dời đã track trong git.

- [ ] **Step 1:** Thêm vào `.gitignore`: `enveda-CASMI26-molecule-id-mass-spectra.zip`, `*.log` (root-level: `lpmid*.log`, `bootstrap.log`, `submission_pipeline.log`, `casmi26-val-*.log`), `catboost_info/`, `__pycache__/`, `pc_lpmid.npy` (xác nhận là binary lớn qua `du -h` trước).
- [ ] **Step 2:** `git status --porcelain | wc -l` trước/sau — xác nhận các mục junk không còn untracked; phase dirs H19–H22 + `scripts/finetune_*`, `scripts/eval_*`, `scripts/train_dreams_gine*`, `scripts/build_h2*_notebook.py`, `.trail/learnings/2026-12-07-pillar-2*` CÒN trong danh sách.
- [ ] **Step 3:** `git add -A && git commit -m "snapshot: H19-H22 phases, pillar-2 learnings, pre-reorg state"`.
- [ ] **Step 4:** Verify: `git log --oneline -1` là snapshot; `git status --porcelain` rỗng hoặc chỉ còn file bị ignore.

### Task 2: Toolchain mới — deps + config + log helper

**Files:**
- Modify: `pyproject.toml`
- Create: `src/casmi/log.py`, `tests/test_log_helper.py`

**Interfaces:**
- Consumes: none
- Produces: `casmi.log.get_logger(name) -> loguru.Logger` (đã gắn sink file `artifacts/logs/<date>_<name>.log`, rotation 50 MB); deps `lightning`, `hydra-core`, `loguru`; dev deps `ruff`, `ty`.

- [ ] **Step 1: Failing test** — `tests/test_log_helper.py`:
```python
import casmi.log as L
def test_get_logger_returns_loguru_and_writes(tmp_path):
    lg = L.get_logger("t1", log_dir=tmp_path)
    lg.info("hello")
    assert any(p.name.endswith(".log") for p in tmp_path.iterdir())
    assert L.get_logger("t1", log_dir=tmp_path) is lg  # không nhân đôi sink
```
- [ ] **Step 2:** Chạy `python -m unittest tests.test_log_helper -v` — FAIL (no module casmi.log).
- [ ] **Step 3:** `uv add lightning hydra-core loguru && uv add --dev ruff ty`.
- [ ] **Step 4:** Implement `get_logger(name, log_dir=None)` trong `src/casmi/log.py`: loguru, idempotent sink per name (dùng `lg.remove()` nếu id trùng), format `[{time}] {level} {name}: {message}`.
- [ ] **Step 5:** Test PASS; `ruff check src/casmi/log.py` sạch; `ty check src/casmi/log.py` không error.
- [ ] **Step 6:** Commit: `feat: toolchain lightning/hydra/loguru + ruff/ty + casmi.log helper`.

### Task 3: Skeleton cây mới + docs/research + PROBLEM.md

**Files:**
- Create dirs: `docs/research/ docs/decisions/ experiments/ pipeline_sim/ analysis/ kaggle_prep/ tools/ archive/`
- git mv: `docs/*.md` (44 file, trừ `nhat-ky.md`, `PROBLEM.md` sẽ tạo) → `docs/research/`
- Create: `docs/PROBLEM.md`

**Interfaces:** Produces: `docs/research/` chứa mọi doc nghiên cứu cũ; `docs/decisions/_TEMPLATE.md`.

- [ ] **Step 1:** `mkdir` các thư mục trên; `git mv docs/<f>.md docs/research/<f>.md` cho từng file, trừ `docs/superpowers/` (giữ nguyên) và `docs/nhat-ky.md` (giữ ở `docs/nhat-ky.md` vì CLAUDE.md trỏ tới nó).
- [ ] **Step 2:** Verify: `ls docs/*.md` chỉ còn `nhat-ky.md`; `ls docs/research | wc -l` ≈ 43.
- [ ] **Step 3:** Viết `docs/PROBLEM.md` (~60 dòng tiếng Việt): phát biểu bài toán MS/MS → 25 SMILES, metric MRR@25, ba Class, luật code-competition (test bị thay khi chấm, 5 nộp/ngày reset 17:00 UTC), cấu trúc dữ liệu train/test/parquet.
- [ ] **Step 4:** Viết `docs/decisions/_TEMPLATE.md`: 10 dòng (Điều gì / Đo bằng gì / Kết quả / Quyết định / Phương án bị loại).
- [ ] **Step 5:** Commit: `reorg: docs/research + PROBLEM.md + skeleton cây mới`.

### Task 4: docs/CONTEXT.md — context copy-cho-chatbot

**Files:**
- Create: `docs/CONTEXT.md`

**Interfaces:** Consumes: CLAUDE.md, `docs/nhat-ky.md`, `.trail/learnings/2026-12-*`.

- [ ] **Step 1:** Tổng hợp 8–12k từ tiếng Việt, cấu trúc: (1) bài toán + metric + luật; (2) pipeline hiện tại 0.531 + H20d (mỗi stage 2–3 câu); (3) ba Class + số liệu thật đã đo (từ CLAUDE.md phần Class-3 boundary, class2-real-numbers); (4) các kết luận ĐÓNG (liệt kê từ learnings, mỗi cái 1–2 câu: kết quả + lý do); (5) ranh giới dữ liệu ngoài (timsTOF không public-overlap, dimer không có trong test); (6) kỷ luật đo đạc (1 molecule ≈ 0.008, gate CI, byte-identical smoke); (7) hướng mở còn lại (FIORA frontier, deadline disclosure 7/12).
- [ ] **Step 2:** Kiểm tra: mở file bằng `wc -w` ≥ 6000 từ; không chứa đường dẫn cục bộ máy (`/var/home/...`); copy được thẳng vào chatbot web.
- [ ] **Step 3:** Commit: `docs: CONTEXT.md tổng hợp cho chatbot`.

### Task 5: Archive scripts — phân loại + checker + git mv theo đợt

**Files:**
- Create: `tools/classify_scripts.py` (script sinh plan dời), `scripts/archive_plan.txt` (tạm, xoá sau)
- git mv: ~430 file `scripts/*.py` → `archive/{bench,audit,gates,train_old,eval_old}/`

**Interfaces:**
- Consumes: none
- Produces: `scripts/` chỉ còn script sống + builder được CLAUDE.md/tests trỏ tới.

**Quy tắc phân loại (nghiêm ngặt):**
- Giữ `scripts/`: (a) 19 script sống KHÔNG dời vào experiments (builder/gate: `_c2_funnel_audit.py`, `_fclc_*`, `_h17_*`, `_smoke_h17_*`, `build_*notebook*`, `phase_*_overlay.py`, `build_local_val_4k.py`, `build_smoke_h21b.py`); (b) mọi script được CLAUDE.md nêu tên (`build_submission_notebook.py`, `build_variant_notebook.py`, `build_p2s_variant.py`, `build_holdout.py`, `compare_holdout.py`, `prepare_gen_train.py`, `train_gen_bf16.py`, `eval_gen_class3.py`, …); (c) mọi script được file nào trong `tests/` hoặc `kaggle/` hoặc script sống khác import/theo tên.
- `bench_*` → `archive/bench/`; `audit_*`, `adversarial_*` → `archive/audit/`; `_h17_*`, `_fclc_*`, `_smoke_*`, `sweep_*`, `sim_rerank*`, `tiebreak*` (nếu không sống) → `archive/gates/`; `train_*`, `finetune_*`, `score_*`, `eval_*` không sống → `archive/train_old/`, `archive/eval_old/`; còn lại → `archive/misc/`.

- [ ] **Step 1: Failing test** — `tests/test_no_broken_script_refs.py`:
```python
import re, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
def test_claude_md_referenced_scripts_exist():
    text = (ROOT / "CLAUDE.md").read_text()
    missing = [m for m in re.findall(r"scripts/[\w/]+\.py", text)
               if not (ROOT / m).exists() and not (ROOT / "archive" / m.split("/")[-1]).exists()]
    assert missing == [], f"CLAUDE.md trỏ tới script đã mất: {missing}"
```
- [ ] **Step 2:** Chạy — PASS trước khi dời (baseline).
- [ ] **Step 3:** Viết `tools/classify_scripts.py` in plan dời ra `scripts/archive_plan.txt`; chạy nó; **grep kiểm tra**: với từng file trong plan, `grep -rl <tên_file> tests/ kaggle/ scripts/ CLAUDE.md` — nếu có hit → bỏ khỏi plan (giữ lại). Đọc plan trước khi thi hành.
- [ ] **Step 4:** `git mv` theo đợt 20–30 file (bash loop đọc plan); sau mỗi đợt chạy `python -m unittest discover -s tests -p 'test_*.py'` — phải PASS.
- [ ] **Step 5:** Verify cuối: unittest discover PASS; test ở Step 1 PASS; `ls scripts/*.py | wc -l` ≈ 30–40; xoá `scripts/archive_plan.txt`.
- [ ] **Step 6:** Commit: `reorg: archive ~430 one-shot scripts theo loại (git mv)`.

### Task 6: Dời 19 script sống vào experiments/

**Files (git mv):**
- `experiments/glacier/`: `finetune_glacier_infonce.py`, `eval_glacier_ft_400.py`
- `experiments/iceberg/`: `finetune_iceberg_infonce.py`, `eval_iceberg_ft_400.py`
- `experiments/h20_stacker/`: `finetune_h20_5fold_head.py`, `finetune_h20_bincos.py`, `finetune_h20_contrastive_f14.py`, `finetune_h20_contrastive_head.py`, `finetune_h20_fast.py`, `eval_h20_400.py`, `eval_h20_5fold_contr_vast.py`
- `experiments/dreams_gine/`: `train_dreams_gine.py`, `train_dreams_gine_v2.py`, `train_dreams_gine_v3.py`
- `experiments/c3_crossmass/`: `train_c3_crossmass_blind.py`
- `experiments/h21_score/`: `score_h21_101_200.py`, `score_h21_neggl_and_100.py`, `score_h21_vast.py`
- `experiments/submit_ops/`: `submit_loop_5x.py`

**Interfaces:** Produces: mỗi thư mục experiment có 1 `README.md` 5 dòng (mục đích + lệnh chạy + artifact output).

- [ ] **Step 1:** `git mv` từng file theo bảng trên.
- [ ] **Step 2:** Với từng script, `grep -n "scripts/" experiments/` — sửa tham chiếu tương đối nếu có (dự kiến ít/rỗng vì đã kiểm Task 5).
- [ ] **Step 3:** Viết `README.md` cho 8 thư mục (mục đích, lệnh chạy từ root, output path trong `artifacts/`).
- [ ] **Step 4:** Verify: `python -c "import ast,pathlib; [ast.parse(p.read_text()) for p in pathlib.Path('experiments').rglob('*.py')]"` — không exception; unittest discover PASS.
- [ ] **Step 5:** Commit: `reorg: living scripts -> experiments/<model>`.

### Task 7: experiments/shared — data module + PL template

**Files:**
- Create: `experiments/shared/__init__.py`, `experiments/shared/data.py` (load parquet + split key-disjoint, dùng loguru), `experiments/shared/lightning.py` (LightningModule base + Trainer factory có early-stop theo MRR@25 placeholder)
- Create: `experiments/conf/base.yaml` (Hydra default: paths data/artifacts, seed, device)

**Interfaces:**
- Produces: `shared.data.load_pairs(parquet, val_frac=0.05, seed=0) -> (train_ds, val_ds)`; `shared.lightning.make_trainer(max_epochs, out_dir) -> lightning.Trainer`.

- [ ] **Step 1: Failing test** — `tests/test_shared_scaffold.py`: import 2 module, gọi `load_pairs` với parquet fixture nhỏ (tạo inline bằng pandas), assert val có đúng tỉ lệ và key-disjoint.
- [ ] **Step 2:** FAIL → implement → PASS.
- [ ] **Step 3:** `ruff check experiments/shared/` sạch.
- [ ] **Step 4:** Commit: `feat: experiments/shared data + lightning scaffold`.

## Milestone B — ngày 11–12/12

### Task 8: pipeline_sim scaffold — cache key + registry + run.py

**Files:**
- Create: `pipeline_sim/__init__.py`, `pipeline_sim/cache.py`, `pipeline_sim/registry.py`, `pipeline_sim/run.py`, `pipeline_sim/conf/config.yaml`, `tests/test_psim_cache.py`

**Interfaces:**
- Produces:
  - `cache.stage_key(stage: str, cfg: dict, inputs: list[str]) -> str` — SHA-256 của (stage, canonical JSON của cfg, sorted (path, size, mtime) của inputs); file cache tại `pipeline_sim/cache/<stage>/<key>/`.
  - `registry.register(name)` decorator + `registry.get(name) -> callable(ctx)`; `ctx` là dict chứa `cfg`, `inputs`, `outputs`.
  - `run.py`: `python -m pipeline_sim.run stage=<tên> upto=<tên|all>` (Hydra), chạy tới stage đó hoặc all, dùng cache nếu key trúng.

- [ ] **Step 1: Failing test** — `tests/test_psim_cache.py`: hai config khác 1 giá trị → key khác; cùng config + cùng inputs (tmp files) → key như nhau và lần 2 trả hit; đổi mtime input → key khác.
- [ ] **Step 2:** FAIL → implement `cache.py` → PASS.
- [ ] **Step 3:** Implement `registry.py` + `run.py` (Hydra `@hydra.main(config_path="conf", version_base=None)`); stage chưa đăng ký → raise `KeyError` với tên rõ.
- [ ] **Step 4:** Verify: `python -m pipeline_sim.run stage=nonexistent` exit lỗi có thông báo; test PASS; `ruff check pipeline_sim/`.
- [ ] **Step 5:** Commit: `feat: pipeline_sim scaffold với stage cache`.

### Task 9: Map notebook → STAGES.md

**Files:**
- Read: notebook nền (kaggle/phase-h20d-0531-pillar2/notebook.ipynb hoặc submit tương ứng)
- Create: `pipeline_sim/STAGES.md`

**Interfaces:** Produces: STAGES.md liệt kê từng stage: tên (s00, s01, …), cell index nguồn, input files, output files, điểm nhét cache.

- [ ] **Step 1:** Đọc notebook, đánh dấu ranh giới stage theo I/O tự nhiên (materialise engine → build candidates → channels → fusion → consensus/swap → stacker rerank → write submission). Ghi STAGES.md với bảng: stage | cell nguồn | input | output.
- [ ] **Step 2:** Đối chiếu SHA-256 pin trong cell materialise: trích logic decode blob + pins vào STAGES.md (stage s00 sẽ verify).
- [ ] **Step 3:** Commit: `docs(psim): STAGES.md map cell notebook -> stage`.

### Task 10: Stage s00 — materialise engine (verify pin)

**Files:**
- Create: `pipeline_sim/stages/s00_materialise_engine.py`
- Test: `tests/test_psim_s00.py`

**Interfaces:**
- Consumes: STAGES.md (cell nguồn), `registry.register`
- Produces: `pipeline_sim/_engine_pinned/` (package engine decode từ blob, có file `PINVERIFIED` chứa sha256 đã đối chiếu); ctx key `engine_path`.

**Mẫu stage-task (áp cho mọi stage sau s00):** mỗi stage 1 file trong `pipeline_sim/stages/`, 1 test nhỏ (input fixture → output tồn tại + invariant chính), đăng ký qua `registry.register`, output ghi vào `pipeline_sim/cache/<stage>/<key>/`, ctx trả đường dẫn output. Thân hàm = code cell notebook đưa sang, KHÔNG rewrite logic.

- [ ] **Step 1: Failing test** — với blob fixture nhỏ tự tạo (encode giả + pin giả), stage giải nén đúng và ghi `PINVERIFIED`; pin sai → raise.
- [ ] **Step 2:** FAIL → implement (chuyển logic decode từ cell, thay hardcode pin bằng list từ STAGES.md) → PASS với fixture.
- [ ] **Step 3:** Chạy thật trên notebook blob: `python -m pipeline_sim.run stage=s00` — `PINVERIFIED` khớp pin notebook.
- [ ] **Step 4:** Commit: `feat(psim): s00 materialise engine + pin verify`.

### Task 11: Các stage còn lại theo STAGES.md

**Files:** `pipeline_sim/stages/s01_*.py` … theo STAGES.md từ Task 9.

**Interfaces:** Consumes: ctx output stage trước; Produces: `ctx["submission_csv"]` ở stage cuối.

- [ ] **Step 1 (cho mỗi stage, lặp):** failing test nhỏ → chuyển code cell → PASS → commit riêng `feat(psim): sNN <tên>`.
- [ ] **Step 2:** Nếu một stage quá lớn (>400 dòng cell), tách module con trong `pipeline_sim/stages/` nhưng giữ 1 entry `registry.register`.
- [ ] **Step 3:** Khi đủ chuỗi: `python -m pipeline_sim.run upto=<stage cuối>` chạy thông không lỗi import/biến (trên 12 visible molecules).

### Task 12: Smoke gate — byte-identical trên 12 visible

**Files:**
- Create: `pipeline_sim/tests/fixtures/reference_smoke12.csv` (từ output visible gần nhất của notebook nền nếu có trong artifacts; nếu không, chạy notebook 12 visible 1 lần để chụp)
- Create: `tests/test_psim_smoke.py`

**Interfaces:** Consumes: `run upto=all`; Produces: gate PASS/FAIL quyết định tin được pipeline_sim.

- [ ] **Step 1:** Xác định file tham chiếu: tìm output visible gần nhất (`kaggle/smoke-*`/`fork-*-smoke` output hoặc artifacts); copy vào fixtures; nếu không có → ghi chú trong README và dùng `kaggle kernels output` lấy.
- [ ] **Step 2:** `tests/test_psim_smoke.py`: chạy `run.py upto=all` với config `n_visible=12`, đọc `submission.csv` sim sinh ra, so sánh **byte-exact** (`filecmp.cmp(shallow=False)`) với reference.
- [ ] **Step 3:** FAIL ban đầu là kỳ vọng → chỉnh stage cho tới byte-exact; mỗi chỉnh sửa phải giữ unittest cũ PASS.
- [ ] **Step 4:** PASS → ghi `docs/decisions/2026-12-12-pipeline-sim-byte-identical.md` (dùng _TEMPLATE).
- [ ] **Step 5:** Commit: `test(psim): smoke gate byte-identical 12 visible PASS`.

### Task 13: tools/sync_vast1.sh

**Files:**
- Create: `tools/sync_vast1.sh`

**Interfaces:** Produces: `tools/sync_vast1.sh up|down|status`.

- [ ] **Step 1:** Viết script bash: biến `REMOTE_HOST=vast1`, `REMOTE_EXPECTED_HOSTNAME=24e84c47a5dc`, `REMOTE_DIR=/workspace/repo`; **preflight** `ssh $REMOTE_HOST 'hostname; df -h /workspace | tail -1'` — hostname khác expected → exit 1 với thông báo (chống rsync nhầm instance); `up`: rsync `experiments/ pipeline_sim/ src/ analysis/ tools/ experiments/conf/` → `$REMOTE_DIR/` (exclude `__pycache__`, `*.pyc`, `cache/`, `data/`, `artifacts/`); `down`: rsync `$REMOTE_DIR/pipeline_sim/cache/` → `artifacts/pipeline_cache/` và `$REMOTE_DIR/experiments/**/outputs/` → `artifacts/experiment_outputs/`; `status`: chỉ preflight + `rsync --dry-run` đếm file chênh.
- [ ] **Step 2:** Chạy `tools/sync_vast1.sh status` — in hostname + df + số file chênh, KHÔNG ghi gì.
- [ ] **Step 3:** `bash -n tools/sync_vast1.sh` (syntax) + commit: `feat: tools/sync_vast1.sh rsync up/down/status`.

### Task 14: vast1 — dọn ổ đầy + pull cache về

**Files:** none (remote operations); output vào `artifacts/pipeline_cache/`, `artifacts/experiment_outputs/`.

**Interfaces:** Consumes: Task 13 script. **Destructive — cần user duyệt danh sách xoá.**

- [ ] **Step 1:** SSH inventory: `du -h -d2 /workspace | sort -rh | head -30` + `find /workspace -name "*.pt" -o -name "*.npz" -size +100M | head`; trình user danh sách đề nghị xoá.
- [ ] **Step 2:** SAU KHI user duyệt: xoá đúng các mục duyệt; verify `df -h /workspace` còn ≥ 10 GB trống.
- [ ] **Step 3:** `tools/sync_vast1.sh down` — pull cache stage + outputs về local; verify `ls artifacts/pipeline_cache/ | wc -l`.
- [ ] **Step 4:** `tools/sync_vast1.sh up` — đẩy cây mới lên `/workspace/repo/`; trên server `python -c "import sys; sys.path.insert(0,'/workspace/repo/src'); import casmi"` PASS.
- [ ] **Step 5:** Commit decision file: `docs/decisions/2026-12-11-vast1-disk-cleanup-and-first-sync.md`.

## Milestone C — ngày 12/12 (quick)

### Task 15: Hookify warn-only decision-file rule

**Files:** `.claude/settings.json` (qua hookify skill)

- [ ] **Step 1:** Invoke skill `hookify:configure` — tạo rule: trigger = tool `Bash` chứa `git commit`; hành vi = **warn** (không block) nếu message commit và staged files không chứa `docs/decisions/` và có file `.py` staged; text warn = "Commit code mà không có docs/decisions/*.md — cân nhắc viết decision file".
- [ ] **Step 2:** Test thủ công: commit code không kèm decision → thấy warn, commit vẫn diễn ra; commit kèm decision → không warn.
- [ ] **Step 3:** Commit cấu hình: `chore: hookify warn-only decision-file rule`.

### Task 16: CLAUDE.md — cây mới + map đường dẫn cũ→mới

**Files:**
- Modify: `CLAUDE.md` (chỉ phần Commands + thêm bảng map; KHÔNG đụng phần kết luận đo đạc)

- [ ] **Step 1:** Thay mục Commands: thêm `experiments/`, `pipeline_sim/`, `tools/sync_vast1.sh`; giữ nguyên phần `.venv/bin/python`, unittest, kaggle CLI.
- [ ] **Step 2:** Thêm bảng map ngắn: `scripts/bench_* → archive/bench/`, script sống → `experiments/<dir>/`, docs nghiên cứu → `docs/research/`; ghi rõ "learning trỏ đường dẫn cũ: dùng git log --follow".
- [ ] **Step 3:** Verify: test Task 5 (`test_no_broken_script_refs.py`) PASS; commit: `docs: CLAUDE.md cây mới + map đường dẫn`.

## Droppable — chỉ làm nếu còn thời gian trước 14/12

### Task 17 (droppable): analysis/

**Files:** Create `analysis/README.md` + dời/chép các audit dataset dùng lại được (viết mới từ scratch, không dời từ archive — archive là read-only).

- [ ] **Step 1:** Viết `analysis/audit_pool_coverage.py` (phủ candidate pool per-class) + `analysis/adduct_stats.py` — mỗi cái dùng `casmi.log`, chạy trên data local, in bảng + ghi JSON vào `artifacts/analysis/`.
- [ ] **Step 2:** Test nhỏ cho từng cái; commit.

### Task 18 (droppable): kaggle_prep/

**Files:** Create `kaggle_prep/README.md`, `kaggle_prep/push_dataset.sh`.

- [ ] **Step 1:** Template `dataset-metadata.json` ghim version + script push qua `kaggle datasets create|version` với assert version không rỗng.
- [ ] **Step 2:** Dry-run mode (in lệnh, không push); commit.

---

## Tự kiểm (self-review) — đã chạy

1. **Spec coverage:** 7 goals spec → Task 4 (docs), 2 (toolchain), 3+5+6 (cây), 8–12 (pipeline_sim), 13–14 (rsync+cache), 15 (decision process), 17–18 (analysis/kaggle_prep). Đủ.
2. **Step scan:** mỗi step là một hành động có kết quả kiểm được; thân hàm chỉ xuất hiện ở algorithm không suy ra từ signature (decode blob có fixture).
3. **Type consistency:** `stage_key(str, dict, list[str]) -> str` dùng thống nhất ở Task 8/10/11; `ctx` dict các stage nhất quán qua STAGES.md.
4. **Review Focus:** 5 dòng → test tương ứng ở Task 5, 8, 13, 12, 5/16.
5. **Proportion:** plan ~ spec × 1.5, thân code chỉ ở test và shell script — chấp nhận.
