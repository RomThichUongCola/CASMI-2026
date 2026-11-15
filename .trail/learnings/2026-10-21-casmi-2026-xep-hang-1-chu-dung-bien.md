---
title: "CASMI 2026: bài toán là XẾP HẠNG (hạng 1↔2), mô hình phổ dự đoán chỉ xáo trong nhóm cùng công thức, và bể ứng viên gần như vô dụng"
author: Nguyenhuucong
date: 2026-10-21
branch: main
cost: { minutes: 150, tokens: 900000 }
touches:
  - scripts/eval_overlay_offline.py
  - scripts/eval_overlay_groups.py
  - scripts/eval_glacier_power.py
  - scripts/pool_coverage.py
  - scripts/pkl_keys.py
  - scripts/sim_rerank.py
  - scripts/sim_rerank2.py
  - scripts/sim_rerank3.py
  - scripts/test_overlay_local.py
  - scripts/submit_loop.py
  - kaggle/overlays/global_fwd_rerank.py
---

## Decided

- **Bài toán của cuộc thi là XẾP HẠNG, không phải độ phủ.** Đo trên output thật của lượt
  chạy holdout: đáp án nằm trong danh sách ứng viên gốc ở **199/200 (FULL) và 198/200
  (PART)**. Khi hạng 1 sai, đáp án ở hạng **2** (trung vị 2,0) và không bao giờ vắng khỏi
  top 25. Trần lý thuyết của rig là 1,0000; hiện tại 0,8020. ⇒ Mọi cơ chế mới phải nhắm
  vào việc **đổi hạng 1 với hạng 2**; cơ chế xáo phần đuôi là vô dụng.
- **Bể ứng viên theo cửa sổ khối lượng gần như vô dụng.** Đo trực tiếp (khối lượng trung
  tính theo đúng `pv.neutral_mass`, cửa sổ ±10 ppm): COCONUT 436.389 cấu trúc phủ
  0/400 đáp án; ChEBI/LMSD 98.433 → 1/400; PubChemLite 385.760 → 1/400; **PubChem tier-2
  7.231.264 → 0/400, thêm 0 phân tử mới**, chỉ làm ứng viên cạnh tranh tăng từ ~20 lên
  ~696 mỗi phân tử. ⇒ Hai bước "thêm bể" của public frontier rất có thể cũng chỉ là nhiễu.
  **Không đầu tư GPU vào mở rộng bể.**
- **Mô hình phổ dự đoán (GLACIER/ICEBERG) về nguyên tắc KHÔNG chạm được lỗi hạng 1.**
  `gl_fuse.rerank_multi` chỉ xáo lại ứng viên **trong nhóm cùng công thức**, đặt lại đúng
  vị trí cũ. Mà lỗi hạng 1 là một cấu trúc khác (Tanimoto trung vị 0,435–0,489 với
  đáp án) — gần như chắc chắn khác công thức. Nên muốn dùng nó thì phải áp **toàn cục**
  (xếp lại mọi ứng viên theo z(RRF) + λ·z(GL)).
- **Dựng thước đo offline cho tầng trộn cuối.** Ô trộn là hàm thuần của bốn đầu vào đều có
  trong output thật (`prefusion`, `eng_lists.json`, `ice_out.json`, `gl_out.json`), nên ta
  dựng lại được ngoài notebook: `scripts/sim_rerank3.py` + `kaggle/overlays/global_fwd_rerank.py`
  + `scripts/test_overlay_local.py`. Không tốn GPU, không tốn lượt nộp.

## Tried and ruled out

- **Tin các bước ≤0,003 của thang đo public.** LB có ~400 phân tử ⇒ SE của MRR ≈ 0,02;
  +0,002 là 0,1σ. Bằng chứng: overlay E2R2 (biết trước LB = +0,002) chạy lại offline trên
  rig cho **−0,0036** (FULL −0,0056, PART −0,0017) — **đảo chiều**, và cài lại mã đã đối
  chiếu từng dòng với nguồn nên không phải lỗi cài đặt. ⇒ Chỉ coi chênh ≥0,005 là thật.
- **Mở rộng bể ứng viên.** Đo ở trên: tier2 (7,2 triệu cấu trúc, có sẵn fingerprint 6930-bit
  từ `ngdminh31/casmi26-pubchem-tier2-fp-public`) thêm 0 đáp án và 19× số ứng viên nhiễu.
- **Overlay "formula diversification"** (đẩy nhóm đồng phân ở hạng 8–25 xuống): đo offline
  **+0,0000**, 181/400 danh sách đổi, 0 phân tử đổi điểm — đúng như dự đoán cấu trúc, vì
  MRR@25 chỉ tính hạng của ứng viên đúng đầu tiên.

## Watch out

- **Đừng tự khởi động vòng nộp khi đã có `submit_supervisor.sh`** — supervisor sẽ tự
  khởi động lại, thành hai tiến trình gọi API cùng lúc (đây là nguyên nhân gây 429 ngày
  20/10). Muốn sửa mã trong vòng nộp thì sửa tệp rồi để supervisor tự nạp lại.
- **Slug kernel phải đọc từ `kernel-metadata.json`, không ghép tay từ tên.** `apexfull_ds`
  có slug `casmi26-sub-apexfull-ds` (gạch nối) còn tên trong hàng nộp là `apexfull_ds`
  (gạch dưới) ⇒ gửi tới kernel không tồn tại, bài nộp hỏng âm thầm. `scripts/submit_loop.py`
  đã có `slug_for()` và chế độ `--check` (in slug mà không nộp).
- **Mô phỏng tầng trộn: truyền ĐÚNG re-scorer.** Ô trộn truyền `[{}, _gl]` — dict rỗng bị
  `rerank_multi` lọc bằng `if sc`, nên **chỉ GLACIER có tác dụng, ICEBERG rỗng**. Truyền
  cả ICE vào là sai. Và điểm RRF phải gộp theo `metric identity` (hạng đếm theo số định
  danh đã thấy), không phải vị trí thô trong danh sách. Mỗi bản mô phỏng phải **tự kiểm
  chứng**: hạng 1 phải khớp bài thật.
- **`pickle.load` trên tệp .pkl của bên thứ ba có thể thực thi mã tuỳ ý.** Dùng
  `pickletools.genops` (phân tích opcode thuần túy, không gọi hàm nào) để lấy danh sách
  `keys`/`smiles` — `scripts/pkl_keys.py`, có kiểm tra số phần tử phải khớp số dòng mảng
  mass.
