# Design: Tái cấu trúc repo CASMI-2026 thành workspace hai tốc độ

**Ngày:** 2026-12-10 · **Trạng thái:** chờ duyệt · **Deadline cuộc thi:** 2026-12-14

## Intent và lý do

Repo đang là một cây phẳng 452 script + 28 GB artifacts + 141 trail learnings, do nhiều
phase (H5→H22) cộng thêm từng đợt trong bốn tuần. Người dùng muốn một workspace vừa làm
thủ công vừa rsync lên vastai instance, với năm phần đã nêu rõ: docs tổng hợp, dataset
push Kaggle, experiments chia theo model, phân tích dataset, và mô phỏng pipeline notebook
theo stage với cache. Toolchain mới: PyTorch Lightning, Hydra, loguru, ruff, ty.

**Why now:** bốn ngày trước deadline — đây là cấu trúc để giai đoạn cuối chạy gọn, không
phải dự án dọn dẹp mỹ học. Mọi việc không phục vụ nhịp nộp hoặc thí nghiệm cuối là non-goal.

## Goals / Non-goals / Anti-goals

**Goals:**
1. Cây thư mục phân loại rõ: docs tổng hợp, experiments theo model, pipeline_sim có
   stage-cache, analysis, kaggle_prep, tools (rsync).
2. Toolchain mới áp cho toàn bộ code mới **và** 38 script "sống" được nâng cấp chọn lọc.
3. 452 script cũ được archive theo loại — `git mv`, không mất audit trail.
4. `docs/CONTEXT.md` — một file copy-cho-chatbot chứa đủ context cuộc thi.
5. Quy trình mô tả thay đổi: mỗi commit đi kèm `docs/decisions/YYYY-MM-DD-<tên>.md`
   (tự động do coding agent viết, kèm hookify rule nhắc nhở).
6. `tools/sync_vast1.sh`: rsync code lên + cache stage về `artifacts/` local.
7. `pipeline_sim/`: replay notebook submit theo stage, module hoá, cache per-stage —
   dùng để bắt lỗi import/biến-khởi-tạo trước khi push dataset lên Kaggle.

**Non-goals:** viết lại `src/casmi/` thuần tuý PL; dọn dẹp 689 thư mục artifacts; đụng
nhịp nộp hiện hành (submit_loop, ledger `artifacts/submitted.txt`).

**Anti-goals (thất bại dù kỹ thuật chạy được):** commit phá builder notebook "assert
anchor exactly once"; mất audit path mà learning nào đó còn trỏ tới; dataset push Kaggle
thiếu pin phiên bản.

## Constraints

- Deadline 2026-12-14; 5 lượt nộp/ngày reset 17:00 UTC; hàng đợi chấm 3–6 h.
- Kaggle chặn dataset không ghim phiên bản.
- `/tmp` là tmpfs — durable outputs vào `artifacts/`.
- Learning "h14-h15-lock-bug": luôn kiểm tra cột evidence parquet trước khi tin một gate.
- Git: `main` đang có các phase H19–H22 chưa commit — phải commit trước khi dời file.

## Approaches đã cân nhắc

| Approach | Trade-off | Kết luận |
|---|---|---|
| **A. Tầng cộng thêm** (cây mới cạnh cây cũ) | Rủi ro 0 nhưng hai nguồn sự thật trong 4 ngày cuối | Bị loại |
| **B. Tái cấu trúc triệt để ngay** | 452 lần `git mv`; rủi ro đụng nhịp nộp; phải commit trước khi dời | **Chọn** — người dùng chốt |
| C. Workspace sạch tách rời | Sạch nhất cho vastai nhưng tách data/cache khỏi repo | Bị loại |

Người dùng chốt B cùng các lựa chọn: archive theo loại + nâng cấp 38 script sống;
pipeline_sim chuyển stage thành module; quy trình chuẩn (design doc trước).

## Cây mục tiêu

```
CASMI-2026/
├── docs/
│   ├── PROBLEM.md          # bài toán, metric MRR@25, luật nộp, cấu trúc dữ liệu
│   ├── CONTEXT.md          # 8–12k từ: copy-cho-chatbot, tổng hợp CLAUDE.md + docs/ + learnings
│   ├── decisions/          # 1 file MD ngắn mỗi thay đổi, đặt tên YYYY-MM-DD-<tên>.md
│   ├── research/           # 44 docs cũ dời vào đây (git mv, giữ nội dung)
│   └── superpowers/specs/  # specs đã có giữ nguyên
├── src/casmi/              # giữ nguyên — thư viện dùng chung
├── experiments/            # một package con mỗi model/dòng thí nghiệm
│   ├── glacier/            # pos/neg glacier, finetune_infonce, eval_400
│   ├── iceberg/            # finetune_infonce, eval_400
│   ├── dreams/             # gine v1-v3, adapter, fp predictor
│   ├── fiora/
│   ├── h20_stacker/        # finetune_h20_* (5 head), eval_h20_400
│   ├── submit_ops/         # submit_loop_5x.py, timer, quota helpers
│   └── shared/             # loss, data module, Lightning module dùng chung
│       # Mỗi experiment: conf/config.yaml (Hydra), train.py (PL), eval.py, README.md
├── pipeline_sim/           # replay notebook submit theo stage
│   ├── stages/             # 1 module python mỗi stage (candidate_build, fusion,
│   │                       #  rerank, consensus, overlay...) — dịch từ notebook, không monkey-patch
│   ├── cache/              # per-stage: tên = hash(config + input stage); symlink vào artifacts/
│   ├── conf/               # Hydra config per-run: chọn stage, tham số
│   └── run.py              # hydra entry: khớp output notebook đã đo trên Kaggle
├── analysis/               # dataset phân tích: phủ, thống kê adduct, audit key-disjoint
├── kaggle_prep/            # build dataset push: 1 thư mục + push script mỗi dataset
├── tools/                  # sync_vast1.sh (rsync), vast helpers
├── kaggle/                 # giữ nguyên: notebook builders, submit loops (nhịp sống)
├── archive/                # scripts cũ 1 lần: bench/, gates/, finetune_old/, build_notebook/
│                           # (git mv — learning nào trỏ tới vẫn tìm được qua git history)
├── scripts/                # THÔNG BÁO ĐỔI TÊN: phần không archive → scripts_core/ hay giữ scripts/?
└── pyproject.toml          # + lightning, hydra-core, loguru; dev: ruff, ty
```

## Quyết định chi tiết (builder cần biết)

1. **Thứ tự thực hiện an toàn**: commit toàn bộ working tree (H19–H22) vào `main` trước
   ngày đầu tiên tái cấu trúc; nếu nhịp nộp buộc commit xa hơn, tái cấu trúc theo nhánh
   `reorg/` rồi merge về `main` khi nhịp nộp cho phép.
2. **38 script sống** dời vào `experiments/` với git mv; nâng cấp toolchain chỉ khi script
   được chạm lần nữa (ruff-tự-fix chạy qua, không rewrite logic).
3. **pipeline_sim stage hoá**: đọc notebook submit nền 0.511 (H13 v4 hoặc gần nhất scored),
   tách cell thành stage module; mỗi stage nhận I/O parquet/npy rõ ràng; stage cache key =
   SHA-256(config JSON + input file hash). Chạy dry-run 12 visible molecules làm smoke test
   trước khi push dataset.
4. **rsync contract**: `tools/sync_vast1.sh up|down|status`. `up`: rsync `experiments/,
   pipeline_sim/, src/, analysis/, tools/` → `/workspace/repo/`; exclude data/artifacts.
   `down`: rsync cache stage từ `/workspace/repo/pipeline_sim/cache/` về
   `artifacts/pipeline_cache/` local. Trước lần chạy đầu, script SSH echo tên server + disk
   free để xác nhận đúng instance.
5. **Docs décisions**: mỗi commit code chạy được phải có decision file; template 10 dòng.
   Hookify rule nhắc khi commit không kèm file — coding agent tự viết, không phải user.
6. **CONTEXT.md** tổng hợp từ CLAUDE.md (phần còn tĩnh), `docs/nhat-ky.md`, learning mới
   nhất 5 ngày gần đây; mục tiêu copy cho web chatbot không cần repo.
7. **Toolchain config**: `pyproject.toml` thêm deps trên; `ruff.toml` cho repo; `.ty.toml`
   (hoặc pyproject `[tool.ty]`) cho type check; loguru qua `src/casmi/log.py` helper để cả
   code cũ code mới cùng dùng.
8. **Kaggle_prep pattern**: mỗi dataset là một thư mục với `dataset-metadata.json` ghim
   version; push script dùng `kaggle datasets create|version`; làm "local Kaggle sim" —
   copy notebook stage modules như Kaggle mount, chạy smoke trước push.

## Còn lại cho builder

- Chọn tên thư mục cuối cùng cho scripts/ còn lại (đề xuất giữ `scripts/` cho các builder
  notebook còn sống + CLI entry).
- Lịch trình dời: 452 script được chia nhóm theo tên prefix rồi git mv theo đợt 20–30 cái,
  không dời cùng lúc với nhịp nộp cao điểm.
- Dữ liệu vastai hiện có trên server (cache stage cũ) rsync về trước, rồi mới dựng sync script.

## Câu trả lời sau builder-check (2026-12-10)

| # | Câu hỏi | Trả lời |
|---|---|---|
| 1 | Notebook nền cho pipeline_sim | Base `sanpier/casmi26-lb-0-531-neural-rank-1-swap` (0.531) + H20d stacker + f524. Gate smoke = **byte-identical `submission.csv`** trên 12 visible molecules. |
| 2 | Nguồn sự thật engine | Cell notebook có pin SHA-256; `p2s_code/`, `v43_v4code/`, `ours_bundle/` chỉ để đối chiếu, không dịch từ đó. |
| 3 | CLAUDE.md sau reorg | Thay phần "Commands"/cây thư mục bằng cây mới + ghi chú map đường dẫn cũ→mới; không rewrite toàn bộ. Learning nào trỏ sai sẽ được vá dần khi chạm. |
| 4 | Ngân sách | Theo mốc: 10–11/12 commit + archive + experiments sống + rsync; 12/12 pipeline_sim + CONTEXT.md; 13–14/12 chỉ phục vụ nộp. **Có thể bỏ `analysis/` và `kaggle_prep/` nếu kẹt** (user chốt). |
| 5 | Trạng thái vast1 | Đã SSH kiểm tra: host `24e84c47a5dc`, không có job python chạy, `/workspace` checkout phẳng cũ, **ổ 60 GB đầy (còn 502 MB)** — phải dọn trước khi pull cache về. |
| 6 | Commit trước khi dời | Commit phase dirs H19–H22 + scripts mới + trail learnings. Loại + gitignore: `enveda-*.zip`, `lpmid*.log`, `bootstrap.log`, `catboost_info/`, `__pycache__/`, `submission_pipeline.log`, `casmi26-val-*.log`. |
| 7 | Builder kaggle/ tham chiếu scripts/ | Đã grep: không builder nào import scripts/ (chỉ 2 overlay tự tham chiếu). Policy "dời + sửa tham chiếu nếu phát hiện". |
| 8 | Hookify decision-file | **Warn-only, áp mọi commit code** (user chốt). |
| 9 | Ngôn ngữ CONTEXT.md | Tiếng Việt, khớp docs hiện có; viết một lần, tái tạo được sau 14/12. |
| 10 | Toolchain trong kernel Kaggle | Không script sống nào chạy trong kernel chấm → `uv add` thẳng, không cần vendoring. |

## Rủi ro

- Nhịp nộp đang chạy có thể cần file bị dời — giảm thiểu bằng: commit trước, dời theo đợt,
  không dời gì trong `kaggle/` và `artifacts/`.
- Learning trỏ đường dẫn cũ — trail index cần rebuild sau reorg (`trail init` hoặc trail
  reindex nếu có).
- Dataset push Kaggle thiếu pin — builder `kaggle_prep` phải assert version trong metadata.
