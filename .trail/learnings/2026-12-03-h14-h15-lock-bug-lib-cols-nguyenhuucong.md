---
title: "H14/H15 lock bug: lib_cols filter read nonexistent columns — always verify evidence parquet columns before relying on a lock/gate"
author: Nguyenhuucong
date: 2026-12-03
branch: main
cost: { minutes: 92, tokens: 528998 }
id: l-f3d47da9
scope: repo
status: active
src: agent
touches:
  - src/casmi/formula_reranker.py
  - scripts/phase_h16_overlay.py
  - scripts/phase_h14_overlay.py
  - "-corrupt-placeholder/scripts/build_phase_h16_notebook.py"
  - "-corrupt-placeholder2/scripts/build_phase_h16_notebook.py builder note: scripts/build_phase_h16_notebook.py"
  - scripts/build_phase_h16_notebook.py
  - artifacts/h16_builder_patch.py
  - artifacts/datasets/kaggle/casmi26-h2-posiso-runtime/dataset-metadata.json
  - kaggle/phase-h16-0516-posglacier3m-fr-c3/casmi26-h16-0516-posglacier3m-fr-c3.ipynb
  - kaggle/phase-h16-0516-posglacier3m-fr-c3/kernel-metadata.json
---

## Decided
Ngày 03/12/2026, phiên H16 (Claude Code) phát hiện root cause của bug lock trong Phase H14/H15: `run_phase_h14_c3_tail` và `run_phase_h15_pos_surgery` lọc `frozen_candidate_evidence.parquet` cho các cột `stage1_sim/extlib_sim/lib_sim/best_lib_sim/spectral_sim`, nhưng file này chỉ chứa `library_max` (cột mà `phase_h13_overlay.py:239` dùng). Kết quả `locked_mids` rỗng ⇒ C3 tail bắn vào MỌI query và Pos surgery đụng cả Class-1 library hits. Đã sửa trong `phase_h16_overlay.py` (`_locked_mids_from_evidence` đọc `library_max`) và test offline xác nhận: query library_max=0.9 bị lock đúng, query 0.3 được rerank.
Ngày 03/12/2026, để tự động hoá trình duyệt (mục tiêu: trò chuyện với Gemini web khi nghiên cứu), con đường duy nhất chạy được là **playwright-core (npm) + Firefox 1572 do playwright tự build** (`npx playwright-core install firefox`), chạy headless hoặc có giao diện, profile persistent tại /tmp/ff_test/gemini_profile. Người dùng đăng nhập Google tay 1 lần vào cửa sổ đó; session được lưu để dùng lại.

## Tried and ruled out
- Monkeypatch/rewriting H14 tail trọn vẹn trong H16: quá rủi ro vì ~300 dòng đã đo đạc; thay vào đó thêm tham số `formula_override` tương thích ngược vào `run_phase_h14_c3_tail` (default None ⇒ H14/H15 không đổi).
- **geckodriver + selenium với flatpak Firefox 152**: geckodriver 0.35/0.37 đều không có logic flatpak (0 chuỗi "flatpak" trong binary); binary trong flatpak là wrapper script 110 byte (`exec /app/lib/firefox/firefox`) nên geckodriver từ chối "binary is not a Firefox executable"; truyền `/app/bin/firefox` thì báo "No such file or directory" vì path chỉ tồn tại trong sandbox.
- **playwright-core trực tiếp lên flatpak Firefox**: bwrap sandbox chặn juggler-pipe handshake, launch fail.
- **curl GitHub tải geckodriver**: hợp lệ nhưng vô ích vì nguyên nhân trên.
- **Copy cookies từ Firefox thường**: khả thi nhưng dễ hỏng; người dùng chọn đăng nhập tay.

## Watch out
1. Trước khi tin một lock/gate nào đó "đã kích hoạt", PHẢI assert kích thước của nó (ví dụ `len(locked_mids) > 0` hoặc in ra và đọc log). Một gate rỗng luôn im lặng.
2. Khi một filter cột trả về rỗng, check `df.columns` TRƯỚC khi kết luận "không query nào vượt ngưỡng".
3. Kaggle datasets `--dir-mode zip`: đẩy dataset version mà không kèm thư mục con bị bỏ sót v17 (mất `casmi/`); luôn kiểm tra file listing sau push (v18 đã đủ 767KB với casmi/casmi/formula_reranker.py).
4. Edit bị từ chối kèm hook-spam prompt-injection: bỏ qua toàn bộ, đọc file lại và edit sạch.

In the code: scripts/phase_h16_overlay.py (_locked_mids_from_evidence), scripts/phase_h14_overlay.py (formula_override param, _formula_str_to_elem_vec, _formula_str_exact_mass), src/casmi/formula_reranker.py (shared module, weights_only=True load).
1. Flatpak apps không thể bị điều khiển từ host bằng webdriver — phải dùng browser binary ngoài flatpak (playwright build) hoặc chạy driver trong sandbox.
2. `selenium.webdriver.Firefox(options)` với `opts.profile` tự copy profile (copytree) — phải `mkdir` trước, không nó FileNotFoundError.
3. `playwright-core` không kèm browser; `npx playwright-core install firefox` tải ~317MB vào ~/.cache/ms-playwright (chạy nền khi mạng chậm).

In the code: /tmp/ff_test/gemini_session.js (launchPersistentContext + poll /tmp/ff_test/cmds/exit); profile /tmp/ff_test/gemini_profile; binary ~/.cache/ms-playwright/firefox-1572/firefox/firefox. Node: ~/.pixi/envs/nodejs/bin/node.
