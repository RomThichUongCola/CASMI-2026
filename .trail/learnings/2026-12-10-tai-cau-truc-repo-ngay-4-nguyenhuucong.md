---
title: "Tai cau truc repo ngay 4 ngay truoc deadline: archive theo loai, nang cap 38 script song, pipeline_sim stage-module"
author: Nguyenhuucong
date: 2026-12-10
branch: main
cost: { minutes: 431, tokens: 8190492 }
id: l-f50d8b9b
scope: repo
status: active
src: agent
touches:
  - docs/superpowers/specs/2026-12-10-reorg-two-speed-workspace-design.md
  - docs/superpowers/plans/2026-12-10-reorg-two-speed-workspace.md
  - CLAUDE.md
  - bootstrap.log
  - pc_lpmid.npy
  - artifacts/submit_targets.txt
  - kaggle_prep/README.md
  - kaggle_prep/push_dataset.sh
  - analysis/README.md
  - analysis/adduct_stats.py
---

## Decided
Người dùng chọn tái cấu trúc repo CASMI-2026 NGAY (còn 4 ngày tới deadline 2026-12-14, nhịp nộp đang chạy), theo approach "tái cấu trúc triệt để" thay vì chỉ tạo tầng cộng thêm. Các lựa chọn con đã chốt:
- 452 script cũ: archive theo LOẠI (bench/, gates/, finetune_old/, build_notebook/) bằng git mv; chỉ 38 script "sống" (mtime ≤ 7 ngày) dời vào experiments/<model>/ và nâng cấp toolchain.
- pipeline_sim: CHUYỂN từng stage notebook thành module python độc lập (không mô phỏng môi trường Kaggle, không chạy notebook code nguyên khối); stage-cache key = hash(config + input).
- Quy trình chuẩn: design doc trước, duyệt, rồi plan.
- Toolchain mới (PL, Hydra, loguru, ruff, ty) áp cho code mới + 38 script sống; code cũ chỉ ruff-fix khi được chạm.
- Đồng bộ vastai: rsync qua SSH, host `vast1` đã có trong ~/.ssh/config.
Design doc: docs/superpowers/specs/2026-12-10-reorg-two-speed-workspace-design.md
Ngày 10/12/2026, design doc tái cấu trúc repo (docs/superpowers/specs/2026-12-10-reorg-two-speed-workspace-design.md) được người dùng DUYỆT, chuyển sang lập plan (docs/superpowers/plans/2026-12-10-reorg-two-speed-workspace.md). 10 câu hỏi của builder-check được xử lý: 8 câu tự trả lời bằng dữ liệu đã xác minh, 2 câu user chốt (ngân sách, hookify). Các quyết định cụ thể:
- Notebook nền cho pipeline_sim là base sanpier 0.531 + H20d stacker + f524 (KHÔNG phải 0.511/H13 v4 như ghi nháp ban đầu); gate smoke = submission.csv BYTE-IDENTICAL trên 12 visible molecules (không phải "cùng MRR").
- Nguồn sự thật engine = cell notebook + pin SHA-256; p2s_code/, v43_v4code/, ours_bundle/ chỉ đối chiếu, không dịch từ đó.
- Ngân sách: theo mốc — xong reorg 12/12; nếu kẹt được phép bỏ analysis/ và kaggle_prep/ (trong khi pipeline_sim + rsync là bắt buộc).
- Hookify decision-file rule: WARN-ONLY, áp mọi commit code.
- CONTEXT.md viết tiếng Việt, một lần, tái tạo được sau deadline.
- CLAUDE.md chỉ thay phần Commands + bảng map đường dẫn cũ→mới, không rewrite phần kết luận đo đạc.
- Execute plan bằng cách Native (Claude tự làm mọi task trong session, reviewer độc lập cuối nhánh) — vì 18 task chủ yếu git mv/shell/dịch code có sẵn, unittest catch lỗi ngay.
Khi lint toàn repo bằng ruff, chỉ lint code tự viết; code materialised từ blob pin của
notebook (pipeline_sim/cache/*/p2s_code/*.py, frozen_0465.ipynb) phải loại bằng cấu hình
exclude riêng (pipeline_sim/.ruff.toml) — đây là code nguồn gần (pinned), sửa nó là mất pin.
Root cause "Engine 2 did not cover all active molecules" (cell 48 assert trên replay vast1):
molecule `valclean_c3_0325` có 4 spectra thuộc 2 cặp khối lượng khác nhau (mz 233/320 và
229/316). Engine tính `target = median(neutral mass của mọi spectrum trong nhóm)` → giá trị
273.60 nằm GIỮA 2 cặp, pool (710k structures từ train) không có ứng viên nào trong ±100 ppm
→ `pool_window(PPM_WIN=10)` và cả `PPM_FALLBACK=30` đều rỗng → `cand` rỗng →
`score_molecules` skip → ENG 399/400 → assert fail.
Driver mô phỏng notebook (pipeline_sim s02) tạo `types.ModuleType('__main__')`, đổ scope vào và gán `sys.modules['__main__']` TRƯỚC khi exec các cell. Cell H20c gọi `ProcessPoolExecutor.map(_feat_worker, …)`; pickle tra hàm theo `"__main__.<name>"`, nên exec vào dict thường ném `PicklingError: attribute lookup _feat_worker on __main__ failed` dù cell chạy được trên Kaggle.

## Tried and ruled out
- Tầng cộng thêm (cây mới cạnh cây cũ, không đụng file cũ): bị loại vì hai nguồn sự thật trong 4 ngày cuối.
- Workspace sạch tách rời (repo mới + symlink data/artifacts): bị loại vì tách data/cache khỏi repo.
- Phân loại hết cả 452 script chết về experiments/: bị loại — 452 lần git mv là một buổi làm việc dài, dễ sai.
- Chỉ dời 38 script sống, để phần còn lại ở scripts/: bị loại — người dùng muốn archive theo loại rõ ràng.
- Mô phỏng môi trường Kaggle + chạy notebook code nguyên khối: bị loại — khó cấu trúc lại, khó cache per-stage.
- Gate smoke "cùng MRR" thay vì byte-identical: bị loại — cho phép divergence âm thầm đi qua.
- Dịch stage từ bản extract p2s_code/v43_v4code/ours_bundle: bị loại — có thể là fork cũ, dịch ra submission không tồn tại.
- Rewrite toàn bộ CLAUDE.md giữa sprint: bị loại — file context chính của mọi agent, nguy hiểm khi đụng to.
- Ruff check toàn repo 1 lần: ~164 issues đến từ p2s_code + frozen notebook (C408, F401,
  BLE001, S102 exec...) — auto-fix sẽ phá byte-pin SHA-256 của engine.
- Không phải phổ rỗng hay NaN: c3_0325 có 20 peaks sạch.
- Không phải pool thiếu chung: mỗi cặp mz riêng lẻ có 1–122 candidates trong ±5 ppm.
- Chỉ NHÓM (median) rơi vào khoảng trống.
Không đổi notebook sang start-method/không Pool: notebook thật chạy được trên Kaggle, sim phải bắt chước môi trường đó chứ không sửa code sản phẩm.

In the code: `pipeline_sim/stages/s02_overlay_cells.py` (_DRIVER, khối `_types.ModuleType('__main__')`); log bằng chứng cell 43 `[H20d] DONE DO_CONSSWAP=True`, s03 proof rows=400.

## Watch out
- Phải commit toàn bộ working tree (H19–H22 chưa commit) TRƯỚC khi dời file.
- Không đụng kaggle/ và artifacts/ khi dời — nhịp nộp phụ thuộc chúng.
- Learning nào trỏ đường dẫn cũ cần kiểm tra lại sau reorg; trail index nên rebuild.
- vast1 (hostname 24e84c47a5dc) ổ 60 GB ĐẦY còn ~502 MB — phải trình user duyệt danh sách xoá trước khi pull cache về.
- Commit snapshot (H19–H22 + trail learnings) TRƯỚC khi dời file; loại gitignore: enveda-*.zip, lpmid*.log, bootstrap.log, catboost_info/, pc_lpmid.npy, casmi26-val-*.log.
- kaggle/ không import scripts/ (đã grep) — policy "dời + sửa tham chiếu", không cần second wave.
- Không bao giờ chạy `ruff check --fix` trên pipeline_sim/ rộng — luôn chỉ định file
  code tự viết (stages/*.py, cache.py, registry.py, run.py).
- Materialised files có checksum verify ở stage s00; thay đổi byte = pin assert fail,
  đó là cơ chế bảo vệ, không phải lỗi.
- Trên Kaggle commit run (SMOKE 12 molecules) assert pass vì valclean_c3_0325 không thuộc
  12 visible. Trên vast1 test file (offline-val) nó có mặt → fail.
- Nếu hidden test 400 có molecule multi-spectrum lệch khối lượng >30 ppm giữa các spectrum,
  engine sẽ skip và cell 48 assert CRASH SCORING RUN → submission mất cả lượt. Theo dõi khi
  host công bố hidden test; kiểm pool window của target-median trước khi nộp lần cuối.
- pipeline_sim bắt được lỗi này ở phút thứ 76 — không tốn lượt nộp nào.
Host py3.13 khác Kaggle: `pyteomics` (cài từ wheel rồi PyPI 4.7.5) gọi `VersionInfo(spectrum_utils.__version__)` và nhận `None` khi có bản `spectrum_utils` nửa cài trên sys.path (thiếu dist-info) → `TypeError: 'NoneType' object is not iterable` ở `version.py:35`. Kiểm tra `spectrum_utils`/dist-info và purge khỏi site trước khi kết luận cell hỏng.

## In the code
- 38 script sống: `find scripts -name "*.py" -mtime -7` (danh sách tại thời điểm 2026-12-10 gồm finetune_glacier_infonce, finetune_iceberg_infonce, eval_h20_400, eval_glacier_ft_400, eval_iceberg_ft_400, submit_loop_5x, train_dreams_gine{,_v2,_v3}, các build_h2x_notebook, phase_h17_overlay, phase_fclc_overlay…).
- SSH: ~/.ssh/config có Host vast1 → ssh2.vast.ai:23716.
- Design: docs/superpowers/specs/2026-12-10-reorg-two-speed-workspace-design.md
- Plan: docs/superpowers/plans/2026-12-10-reorg-two-speed-workspace.md (18 task, 3 milestone, 2 droppable)
- Notebook nền: kaggle/phase-h20d-0531-pillar2/; danh sách nộp gần nhất artifacts/submit_targets.txt (h20stacker, h19posv4, h18crosspol trên f524).
- SSH: ~/.ssh/config Host vast1 → ssh2.vast.ai:23716.
- pipeline_sim/.ruff.toml: exclude cache/**
- Verify: pipeline_sim/stages/s00_materialise.py assert 8/8 MODULE_SHA256 + FROZEN pin d1e757c2…
- Engine: `/kaggle/working/eng/casmi_engine.py` (được materialise từ frozen cell 32):
  `target = float(np.median(nms))` tại compute_channels; `score_molecules`: `if not len(r["cand"]): continue`.
- pool_window: `pv.py` PPM_WIN=10.0, PPM_FALLBACK=30.0.
- Replay fix: mount visible test (m_*) từ data/raw lên competition mount trên vast1;
  valclean file backup tại `/kaggle/input/zzz_backup_offline_pipeline_val longer_path_than_competition/_moved/test_valclean_backup.parquet`.
