# PHÁN XÉT CUỐI: vì sao H9/H10 tăng offline nhưng LB rơi dưới nền 0.515

Bạn là trọng tài cuối. Mọi con số dưới đây đã được các agent độc lập tái lập trên file thật / Kaggle API. Nhiệm vụ: kết luận nguyên nhân, luật chuyển giao, dự đoán H11/H12, hành động kế. Nếu thấy mắt xích nào chưa kín, chỉ ra nó và cần gì để kín.

## Bối cảnh
Kaggle code competition, MRR@25, public LB ~124/400 phân tử (1 hit hạng-1 ≈ 0.00806, 1 swap rank1↔2 ≈ 0.004). Repro cùng notebook ±0.001; bước thật ≥ 0.004–0.005. Hạn nộp 2026-12-14; 5 lượt/ngày, reset 17:00 UTC. Nền = 0.515.

## Bảng LB đã xác thực (Kaggle API)
| Phase | ref | LB | Δ vs 0.515 | offline Δ (Clean 50/25/25) |
|---|---|---|---|---|
| H1/H4 (safe additive) | 59140031/59193718 | 0.511 | −0.004 | nhỏ |
| H2 | 59173117 | 0.433 | −0.082 | +0.0767 |
| H3 | 59175293 | 0.476 | −0.039 | +0.0888 |
| H5 | 59217152 | 0.454 | −0.061 | +0.0288 |
| H6 | 59219414 | 0.451 | −0.064 | +0.0334 |
| H8 | 59223309 | 0.453 | −0.062 | +0.03708 (OOF) |
| H9 | 59231566 | 0.508 | −0.007 | +0.01620 |
| H10 | 59234425 | 0.505 | −0.010 | +0.01795 |
| H11 | 59240149 | pending | ? | +0.01825 |
| H12 | 59248356 | pending | ? | +0.00265 (smoke) |

## Facts đã tái lập
1. Baseline offline 0.63955 = C1 0.92049 (197/200 hit) + C2 0.38562 (58/100) + C3 0.33159 (46 weighted).
2. H9 offline +0.01620: C1 +0.00250 (0.5 phân tử), C2 +0.03625 (58→66 hit), C3 +0.02356 (46→48). C2+C3 ≈ 92% mức tăng.
3. Trần vũ trụ ứng viên C2: đúng 66/100 phân tử C2 có truth trong vũ trụ ứng viên đã LƯU (58 baseline-visible + 8 outsider-only, sub_rk=30). Mức tăng C2 của H9 = +8 hit = ĐÚNG 8 outsider ⇒ 100% là "lôi lại ứng viên đã có", không phải truy hồi mới. Val C2 được chọn 100% in_pc_100m (thuộc PubChem 100M); mức phủ của test trong PC100M KHÔNG được đo (phép so "0.3% PubChemLite" trước đó đã dùng sai thư viện — in_pc∩PubChemLite chỉ 37/4435).
4. Cơ chế overlay (đọc code xác thực): Tier-3 của H9/H10/H11 KHÔNG khóa hạng 1 — promo chèn vào head_smis rồi xếp lại cả 25. Tier-3 = 185 phân tử (13 C1 / 80 C2 / 92 C3). H12 mới có pos_lock_k=3. Bench có tham số khóa nhưng cấu hình đã nộp H9_5 là k_pos=0/k_neg=0 (không khóa).
5. NEG(36) là TẬP CON của C2+C3 (20 C2 + 16 C3), không phải bucket 25% độc lập; gain NEG +0.0153 đóng góp overall (36/400)×0.0153 ≈ 0.0014.
6. Val lệch miền với test (đã đo trên file): val no-[M+H]+ 27.3% vs test 8.5%; toàn-âm 18.2% vs 6.8%; [M+NH4]+ 6.23% vs 0.33%; mọi dòng val gán instrument_type="timsTOF" cứng.
7. C3 của val: 38/100 in_pc_100m + 62 pure de novo (24 enveda: 0 ứng viên/0 hit; 38 massbank: 25 hit — cả 25 đều ở PubChemLite với engine2_rank 1–3; 13 massbank ngoài PubChemLite: 0 hit). Gain C3 H9/H10 chỉ +2 hit.
8. H8 (wide recall PC100M ±0.5ppm, Top-4 promo tại hạng 3, pc_tail 23–25) rơi −0.062 ≈ 7–8 phân tử: thất bại thật, không phải nhiễu.
9. −0.007/−0.010 của H9/H10 VƯỢT ngưỡng bước thật (≥0.004–0.005) và gấp 3.5–5× nhiễu ±0.002 ⇒ là thật, không phải nhiễu.
10. Lịch sử: các phase có offline gain lớn (H2 +0.0767→−0.082, H3 +0.0888→−0.039, H8 +0.037→−0.062) đều rơi LB; mức rơi KHÔNG đơn điệu theo mức gain offline.

## Hai giả thuyết sống sót qua phản biện
- VAL-H2 (conf 0.72, mọi mắt xích tái lập): gain C2 của H9 đúng bằng trần ứng viên đã lưu; val chọn C2 100% in_pc_100m nên tiền đề "lôi lại ứng viên có sẵn" không được đo trên tập ẩn.
- H-DOMAIN-SHIFT (conf 0.55, CHƯA được phản biện — verifier đã lạc đề): overfit val + lệch miền (fact 6), mô hình chọn tại chỗ, gain offline nghịch với hiệu năng ẩn; hệ quả: mọi gain offline nên mặc định ~0 trên LB trừ khi strictly-additive. (Lưu ý: H9/H10 ĐÃ là "strictly-additive" trên giấy nhưng fact 4 cho thấy Tier-3 không khóa hạng thực sự.)

## Câu hỏi
1. VERDICT: nguyên nhân đứng đầu của −0.007/−0.010 (H9/H10) và −0.062 (H8) là gì? Xếp hạng nguyên nhân theo bằng chứng. Mắt xích nào còn lỏng?
2. TRANSFER LAW: từ toàn bộ bảng, viết luật chuyển giao val→LB để LOẠI thí nghiệm trước khi nộp (một quy tắc kiểm tra được, không khẩu hiệu).
3. H11/H12: dựa trên cơ chế đã xác thực (H11 = H10 + Neg-GLACIER mode âm, không khóa hạng; H12 = khóa pos ranks 1..3, surgery chỉ mode âm), dự đoán điểm LB của từng cái với lý do + độ tin cậy. H11 gain offline +0.01825 trong đó phần mode âm; test có 16% [M-H]-.
4. NEXT ACTIONS: 3–5 hành động cho 6 giờ tới (nộp mở lại 17:00 UTC), mỗi việc: đo offline cái gì, tiêu chí đậu/rớt. Ưu tiên các việc trả lời được "vì sao LB rơi" chứ không phải thêm thí nghiệm gain-offline mới.
5. VAL FIX: bộ val Clean 50/25/25 phải vá gì để lần sau dự đoán được chiều LB (fact 6 là manh mối: adduct distribution)?
