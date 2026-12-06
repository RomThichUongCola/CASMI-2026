# Chẩn đoán LB 2026-11-18: vì sao 0,492 thua cụm 0,505–0,514

Câu hỏi: ta ở 0,492, một cụm ~12 đội ở 0,505–0,514, đỉnh 0,550. Chênh 0,013–0,022 = 2–3 phân
tử trên lát public (~124 phân tử). Cái gì tạo ra khoảng đó, và cái gì ta làm được?

Kết luận trước: **không phải bằng một phép sửa cục bộ nào.** Toàn bộ lịch sử nộp bài của dự án
nằm trong dải [−0,150; +0,004] và **không lần nào vượt ngưỡng phân giải 0,008**.

## Toàn bộ bằng chứng LB của dự án

Mỗi dòng là một lượt chấm thật, so với nền của chính nó.

| họ cơ chế | LB tốt nhất | Δ so nền | nền |
|---|---|---:|---|
| Chèn Class-3 ở hạng 1 | 0,327 | −0,150 | 0,477 |
| Chèn Class-3 hạng 2, cổng công thức | 0,469 | −0,008 | 0,477 |
| Chèn Class-3 hạng 5 | 0,477 | 0,000 | 0,477 |
| Kênh GLACIER | 0,479 | 0,000 | 0,479 |
| Kênh công thức chèn top-5 hạng 8 | 0,477 | −0,002 | 0,479 |
| Xếp lại bằng thứ hạng thô engine | 0,363 | −0,116 | 0,479 |
| Xếp lại top-8 toàn cục bằng GLACIER | 0,448 | −0,031 | 0,479 |
| Tiebreak có điều kiện, hạng 2–25 | 0,478 | −0,001 | 0,479 |
| Ranker học được ở hạng 1 | 0,459 | −0,020 | 0,479 |
| Độ phủ bể 18M (17/68 ca trượt ĐÃ có đáp án) | 0,487 | 0,000 | 0,487 |
| Prior khối lượng honest (Class-2) | 0,487 | 0,000 | 0,487 |
| **Chùm 4 kênh đuôi** (honest + union + runtime + muối) | 0,479 | −0,013 | 0,492 |
| **Chùm 3 kênh Class-2 + muối** | 0,492 | 0,000 | 0,492 |
| Quét N-1c λ 0,30 → 0,45 | 0,486–0,492 | ±0,006 | — |
| Nền đang giữ | **0,492** | — | — |

Thứ duy nhất từng dương: một prior tài liệu **+0,001** và một tiebreak **+0,004** — cả hai dưới
ngưỡng phân giải.

## Vì sao đuôi không thể là câu trả lời

Năm lượt đo khác nhau, năm họ cơ chế khác nhau (chèn sinh, xếp lại, phủ bể, prior, muối), kết
quả đều **0,000 hoặc âm**. Cơ chế chung của chúng: chúng chỉ chạm hạng ≥2. Mà trên holdout của
chính ta, đáp án đã ở hạng 1 với 66,75% phân tử; dịch một danh sách phía dưới hạng 1 chỉ đổi
MRR của phân tử đã sai, và MRR đó vốn đã ≤0,5.

Nên: **với cấu trúc điểm này, một phép sửa đuôi có trần lý thuyết khoảng +0,003, dưới ngưỡng
phân giải.** Đó chính là điều 15 lượt nộp đã xác nhận, không phải suy đoán.

## Vì sao hạng 1 cũng không phải câu trả lời

Ba lần chạm hạng 1: −0,150 (chèn sinh), −0,020 (ranker học), −0,031 (xếp lại toàn cục). Một
lần nữa ở lượt 58476895 hôm nay: lớp runtime đổi 382/400 dòng, `top1_changed = 0`, LB −0,013.

Và bảng 33 lượt chấm thật của `flexonafft` (notebook công khai) độc lập xác nhận cùng dạng:
bảy lần tự train lại FPNet với Tanimoto offline tốt hơn 26,5% → **cả bảy đều thua** trên bảng;
reranker đồng phân ở weight 2 → **−0,058**.

## Chẩn đoán

Pipeline 0,492 nằm ở một **cực tiểu cục bộ có lân cận phẳng-và-âm**. Mọi phép sửa cục bộ mà ta
dựng được — đổi trọng số, xếp lại, chèn thêm, đổi bể, đổi bộ chấm — đều rơi vào lân cận đó và
cho 0 hoặc âm. Cụm 0,505–0,514 không đạt được bằng các phép sửa đó; họ ở một cực tiểu khác.

Bằng chứng phụ: hệ sinh thái notebook công khai **dừng ở 0,488–0,495** (ta 0,492; `heliosli`
0,495; `flexonafft` 0,488), và không notebook nào trong cụm 0,505+ có mặt trên Code tab. Tức
+0,02 đó không nằm trong không gian công khai, đúng như kết quả audit ngày 17/11.

## Cái gì còn lại, và vì sao tôi không khuyên đuổi theo

Muốn vượt 0,492 phải đổi **thành phần tạo ra hạng 1**, không phải thứ tự quanh nó. Chỉ có hai
đường: bộ chấm neural tốt hơn hẳn, hoặc bể ứng viên khác hẳn. Cả hai đều có tiền sử âm đo được:

- Bộ chấm neural: 7 lần train lại của `flexonafft` thua sạch; các predictor fingerprint của ta
  cũng thua chuyển miền (`spectrum_fp_tanimoto250k_v1` làm MRR timsTOF 0,0807 → 0,0587).
- Bể khác: bể 18M phủ thêm 17/68 ca trượt nhưng đã đo NULL trên LB vì luật có guard.

Nên việc đúng lúc này **không phải** là tiêu thêm lượt nộp, mà là giữ 0,492 và chấp nhận rằng
khoảng +0,02 là ngoài tầm với của dòng dõi này trong thời gian còn lại.

## Nếu vẫn muốn thử thêm, thứ tự đáng thử

1. **Một nền khác hẳn** (không phải dòng sanpier/younggraham): chép nguyên một notebook công
   khai ở 0,495 rồi A/B trên LB. Kỳ vọng thấp (các module đã ghim giống nhau) nhưng là phép thử
   sạch duy nhất cho giả thuyết "cực tiểu khác".
2. **Ép chèn đuôi không guard** từ bể 18M ở đúng 10/68 ca có đáp án trong top-25 (bản đã nộp có
   guard nên không chèn). Trần ước +0,003 — dưới ngưỡng, nên chỉ đáng làm nếu lượt nộp rẻ.
3. Không làm gì thêm với dòng dõi hiện tại.

## Ghi chú vận hành

Hàng đợi chấm của Kaggle đang tắc: lượt 58476895 pending 5,5 giờ, lượt 58492136 pending ~3,9
giờ, không đội nào trên bảng có điểm mới trong ngày 18/11. Commit của chính ta chỉ 180 s khi bỏ
kênh runtime, nên độ trễ là của hàng đợi chứ không phải khối lượng tính toán. Kế hoạch "5
lượt/ngày để tách từng lớp" vì thế không thực thi được — nút thắt là thời gian chấm.
