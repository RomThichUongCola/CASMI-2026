## 1. VERDICT: Vì sao H9/H10 rơi −0.007/−0.010 và H8 rơi −0.062?

**Kết luận tổng quát:** Không có một nguyên nhân đơn lẻ nào giải thích được cả hai hiện tượng (*offline tăng* + *LB âm*). Thất bại này là **chuỗi nhân quả 3 tầng**, trong đó **phá vỡ khóa hạng đầu là điều kiện CẦN về mặt toán học để LB rơi âm**, còn **VAL-H2 + lệch miền** là lý do khiến offline bị ảo giác tăng và đẩy bộ chọn làm sai trên test.

> **Ràng buộc toán học của MRR@25:** Trên ~124 phân tử public LB, mất 1 hit hạng-1 = **−0.00806**, đẩy 1 hit từ hạng 1→2 = **−0.00403**. Ngược lại, thay đổi ở đuôi (hạng 15–25) chỉ đáng ≤ 0.0005/phân tử. Do đó, **không thể rơi −0.007/−0.010 (H9/H10) hay −0.062 (H8) nếu các hạng 1–3 được khóa thật.**

### Xếp hạng nguyên nhân theo bằng chứng

| Hạng | Nguyên nhân | Vai trò nhân quả | Bằng chứng trực tiếp |
|---|---|---|---|
| **#1 (Trực tiếp / Gây rơi LB)** | **Không khóa hạng đầu (Unlocked Head-Rank Displacement)** | Tạo **thiệt hại thật** trên LB. H9/H10 (`H9_5`) chạy `k_pos=0/k_neg=0` trong Tier-3 (185/400 mẫu val), chèn promo vào `head_smis` rồi xếp lại cả 25 hạng. H8 đánh diện rộng hơn (PC100M ±0.5ppm + Top-4 promo tại hạng 3). | Fact 4, 8, 9. Chỉ cần **2 lần đẩy sai hạng 1→2** trên 124 mẫu LB là đủ tạo −0.008 (H9 −0.007, H10 −0.010). H10 đẩy mạnh hơn H9 (+0.01795 vs +0.01620) ⇒ rơi sâu hơn (−0.010 vs −0.007). H8 đánh rộng vào Top-4 ⇒ mất ~7–8 hit hạng-1 (−0.062). |
| **#2 (Gây ảo giác gain offline)** | **VAL-H2 — Trần ứng viên & thiên lệch chọn mẫu C2 (`100% in_pc_100m`)** | Thổi phồng phần **lợi ích dự kiến** trên val. 92% gain H9 đến từ C2+C3; riêng C2 tăng đúng +8 hit = **100% của 8 outsider đã lưu sẵn** (`sub_rk=30`), không có truy hồi mới. | Fact 2, 3, 7. Trên val, mở khóa Tier-3 "trông có lời" vì kho C2 được chọn 100% `in_pc_100m`; trên test không hề biết tỷ lệ phủ PC100M, nên phần lợi ích ảo này bốc hơi còn thiệt hại từ #1 giữ nguyên. |
| **#3 (Khuếch đại cả #1 và #2)** | **H-DOMAIN-SHIFT — Lệch phân bố adduct & gán cứng `timsTOF`** | Làm co phần gain trên test (chế độ khó trên val bị thổi phồng 2.7×–19×) đồng thời làm sai lệch ngưỡng kích hoạt Tier-3 / điểm xếp hạng trên thiết bị thật của test. | Fact 5, 6, 10. Val có `no-[M+H]+` **27.3% vs 8.5%** (3.2×), `all-neg` **18.2% vs 6.8%** (2.7×), `[M+NH4]+` **6.23% vs 0.33%** (19×), `instrument_type="timsTOF"` cứng 100%. Giải thích vì sao độ rơi LB **không đơn điệu** theo offline gain (Fact 10): độ rơi tỷ lệ với **bán kính chạm Top-K × tỷ lệ promo sai**, không phải với offline gain. |

### Các mắt xích còn lỏng (cần bịt kín ngay)
1. **Chưa đo tỷ lệ kích hoạt Tier-3 và tỷ lệ đảo hạng 1–3 trên TẬP TEST (không cần nhãn):** Biết code không khóa (`k_pos=0`), nhưng chưa đếm xem trên tập test thực tế H9/H10/H8 chạm vào bao nhiêu % phân tử ở hạng 1–3.
2. **Chưa biết mức phủ `in_pc_100m` của test (Fact 3):** VAL-H2 chứng minh gain C2 trên val là trần ứng viên đã lưu, nhưng chưa đo được trần thật trên test là gần 0% hay 30–50%.
3. **Chưa giải thích được vì sao H1/H4 ("safe additive") cũng −0.004 (0.511 vs 0.515):** Có 2 khả năng: (a) 0.515 có chút nhiễu dương (~0.513–0.514), hoặc (b) H1/H4 thực tế cũng có rò rỉ thứ hạng / khác tie-break ở top đầu.
4. **Chưa định lượng riêng tác động của `H-DOMAIN-SHIFT`:** Chưa chạy lại điểm H9/H10 khi reweight val theo phân bố adduct của test và khi che/đổi `instrument_type`.

---

## 2. TRANSFER LAW: Luật loại thí nghiệm trước khi nộp

Từ toàn bộ bảng H1–H10, áp dụng **Luật 2 Cổng (kiểm tra được bằng số, trượt 1 cổng = CẤM NỘP)**:

- **Cổng 1 — Bất biến khóa đầu (Chặn rơi LB):**
  Đo trên **cả val và test (dry-run đầu ra)** hai chỉ số so với baseline 0.515:
  - $D_{1..3}$ = `% phân tử có bất kỳ ứng viên hạng 1..3 của baseline bị đẩy xuống hạng thấp hơn`.
  - **Quy tắc mặc định:** Bắt buộc $D_{1..3} = 0\%$ trên mọi tier và mọi mode (`lock_k >= 3`).
  - **Ngoại lệ duy nhất** (khi chủ đích muốn thay đổi hạng 1–3): chỉ cho qua nếu **đồng thời** thỏa:
    1. $\Delta\text{MRR@25}$ trên **C1 + `[M+H]+` (đã reweight)** dương ($\ge +0.003$), **và**
    2. Tỷ lệ **thắng:thua khi đảo hạng-1 trên val (đã trừ 8 C2 outsider) $\ge 4:1$**.

- **Cổng 2 — Sàn gain đã khử thiên lệch (Chặn nộp nhiễu):**
  Tính $\Delta_{\text{proxy}}$ trên val đã **reweight theo phân bố adduct của test** (`[M+H]+` 91.5%, `all-neg` 6.8%, `[M+NH4]+` 0.33%), đồng thời **chiết khấu 75% phần gain chỉ đến từ lôi lại C2 outsider** (cho tới khi đo được phủ PC100M của test).
  - **Quy tắc:** Chỉ nộp khi $\Delta_{\text{proxy}} \ge +0.006$ (để sau suy hao miền vẫn vượt ngưỡng bước thật $\ge 0.004\text{--}0.005$ trên LB).

*Kiểm chứng ngược trên bảng lịch sử:*
- **H2, H3, H5, H6, H8:** Trượt Cổng 1 (phá hạng đầu diện rộng) ⇒ **chặn sạch cả 5 cú rơi −0.039 đến −0.082**.
- **H9, H10, H11:** Trượt Cổng 1 (`k_pos=0/k_neg=0` ở Tier-3) **và** trượt Cổng 2 (92% gain là C2+C3 outsider trên val lệch miền) ⇒ **chặn sạch −0.007/−0.010**.
- **H12:** Đậu Cổng 1 phần dương (`pos_lock_k=3`), nhưng trượt Cổng 2 (+0.00265 smoke < +0.006) ⇒ chỉ có giá trị như **thí nghiệm chẩn đoán khóa hạng**, không kỳ vọng bứt phá LB.

---

## 3. Dự đoán LB cho H11 và H12

### H11 (`59240149` — H10 + Neg-GLACIER mode âm, không khóa hạng; offline +0.01825)
- **Dự đoán LB:** **0.502 – 0.506** (điểm tâm **~0.504**, tức **−0.011 vs 0.515**).
- **Độ tin cậy:** **Cao (75–80%)** sẽ dưới 0.510 và nằm sát hoặc thấp hơn nhẹ so với H10 (0.505).
- **Lý do:**
  - H11 kế thừa **100% thiệt hại không khóa hạng của H10** (−0.010).
  - Phần thêm Neg-GLACIER chỉ tăng thêm `+0.00030` offline so với H10 (+0.01825 vs +0.01795), dù val đang thổi phồng `all-neg` gấp 2.7×. Khi chiếu sang test (16% `[M-H]-`, chỉ 6.8% `all-neg`), gain thực gần bằng 0 (+0.000 đến +0.001), trong khi việc không khóa hạng ở mode âm còn thêm rủi ro đẩy mất 0–1 hit hạng-1 mode âm (0 đến −0.004).

### H12 (`59248356` — khóa `pos_lock_k=3`, chỉ can thiệp mode âm; offline +0.00265 smoke)
- **Dự đoán LB:** **0.512 – 0.517** (điểm tâm **~0.515**, hòa nền ±0.002).
- **Độ tin cậy:** **Trung bình–Cao (65–70%)** nằm trong `[0.512, 0.517]`, và **>80%** sẽ **cao hơn hẳn H10/H11**.
- **Lý do:**
  - Khóa `pos_lock_k=3` **cắt đứt ~85–95% thiệt hại đẩy hạng đầu** (vì 91.5% test có `[M+H]+`), kéo LB từ vùng 0.505–0.508 quay trở lại sát nền 0.515.
  - Tuy nhiên, phần gain offline smoke chỉ `+0.00265` (trên val lệch âm 2.7×), nên biên độ tăng thực trên LB chỉ cỡ `+0.001` (dưới ngưỡng bước thật 0.004). Nếu mode âm vẫn để `k_neg=0`, rủi ro mất 0–1 hit mode âm có thể kéo nhẹ xuống 0.512–0.514.
- **Giá trị chẩn đoán then chốt:** Nếu H12 về ~0.515 trong khi H11 về ~0.504, **nguyên nhân #1 (`k_pos=0` phá hạng đầu) được xác nhận bằng A/B thật trên LB**. Ngược lại, nếu H12 cũng rơi ≤ 0.508, lỗi nằm ở đường ống nộp/mode âm chứ không chỉ ở `pos_lock_k`.

---

## 4. NEXT ACTIONS (6 giờ tới, trước reset 17:00 UTC)

Không thiết kế thêm mẹo kéo offline gain trong 6 giờ tới. Làm 4 việc chẩn đoán offline để khóa kín toàn bộ mắt xích trước khi dùng lượt nộp sau 17:00 UTC:

1. **Kiểm toán đảo hạng Top-K (`D_1`, `D_{1..3}`) của H1/H4, H8, H9, H10, H12 so với Baseline 0.515 (trên val + đầu ra test không nhãn):**
   - *Đo:* `% mẫu đổi hạng-1`, `% mẫu có hạng 1..3 của baseline bị đẩy xuống`, tách theo Tier (1/2/3) và Pos/Neg. Kiểm tra luôn `diff` của H1/H4 để khép mắt xích −0.004.
   - *Tiêu chí đậu/rớt:* Xác nhận nhân quả nếu $D_{1..3}^{\text{test}}(\text{H8}) \gg D_{1..3}^{\text{test}}(\text{H9/H10}) > 0$ và $D_{1..3}^{\text{test}}(\text{H12}) \approx 0$. Nếu H9/H10 có $D_{1..3}^{\text{test}} = 0$ ⇒ dừng giả thuyết overlay, chuyển sang soi bug pipeline/format.

2. **Chạy phản chứng Domain Shift & Khóa hạng trên Val (bịt mắt xích H-DOMAIN-SHIFT):**
   - *Đo:* Tính lại $\Delta\text{MRR@25}$ của H9, H10, H11, H12 dưới 3 điều kiện: (a) reweight val theo phân bố adduct test, (b) ép `k_pos=3, k_neg=3`, (c) che/đổi `instrument_type` khỏi `"timsTOF"`.
   - *Tiêu chí đậu/rớt:* Nếu gain H9/H10 sụt `>60%` dưới (a)+(b) ⇒ xác nhận gain offline là ảo giác chọn mẫu + mở khóa. Nếu (c) làm đổi `>5%` top-1 ⇒ `instrument_type` đang gây rò rỉ miền và phải loại khỏi feature/gate.

3. **Tách tỷ lệ Thắng:Thua khi đảo hạng-1 của H9/H10 (loại trừ 8 C2 outsider):**
   - *Đo:* Liệt kê toàn bộ phân tử bị đổi hạng-1 trên val, đếm `Win:Loss` riêng cho `C1`, `C2_baseline_visible`, `C2_8_outsiders`, `C3`.
   - *Tiêu chí đậu/rớt:* Nếu bỏ 8 C2 outsider mà `Win:Loss < 2:1` (hoặc âm) ⇒ chứng minh chắc chắn mở khóa Tier-3 là kỳ vọng âm trên mọi tập có độ phủ PC100M thấp hơn 100%.

4. **Ước lượng gián tiếp độ phủ & hành vi Tier-3 trên tập test (bịt mắt xích VAL-H2):**
   - *Đo (không cần nhãn):* So sánh phân bố điểm tự tin (top-1 score, top1−top2 margin), tỷ lệ kích hoạt Tier-3, và tỷ lệ ứng viên baseline nằm trong PubChemLite/PC100M giữa **test** với **val C1 / C2 / C3**.
   - *Tiêu chí đậu/rớt:* Cho ra cận trên thực tế của tỷ lệ mẫu test giống C2 (nơi overlay có thể có ích) vs giống C1 (nơi mở khóa chỉ gây chết oan).

5. **Cổng quyết định sau khi H11 & H12 có điểm (trước 17:00 UTC):**
   - Nếu **H12 ≈ 0.514–0.517** và **H11 ≈ 0.502–0.506**: chốt xong chẩn đoán; lượt nộp đầu tiên sau 17:00 UTC chỉ được là phương án **khóa cứng `k_pos >= 3, k_neg >= 3`** và vượt Cổng 2 trên Val v2.
   - Nếu **H12 ≤ 0.508**: dừng mọi thí nghiệm mô hình; `diff` trực tiếp file submission CSV của H12 với baseline 0.515 để tìm lỗi canonical SMILES / thứ tự / dữ liệu mode âm.

---

## 5. VAL FIX: Vá bộ Clean 50/25/25 để dự đoán đúng chiều LB

Bộ val hiện tại lỗi ở 4 điểm cấu trúc (lệch adduct, cứng `timsTOF`, C2 100% `in_pc_100m`, và chỉ nhìn 1 con số MRR tổng). Cần vá thành **Val v2** theo 4 bước sau:

1. **Chấm điểm chính bằng Importance-Weighted `LB-Proxy MRR@25` (làm ngay, không cần thu dữ liệu mới):**
   - Gán trọng số lại các tầng adduct trên val để khớp phân bố test:
     - `[M+H]+`: **91.5%** (kéo `no-[M+H]+` từ 27.3% → 8.5%)
     - `all-neg`: **6.8%** (kéo từ 18.2%)
     - `[M+NH4]+`: **0.33%** (giảm trọng số ~19× từ 6.23%)
   - Giữ `NEG(36)` làm lát cắt chẩn đoán phụ, không cộng trùng vào trọng số tổng.

2. **Vá trường `instrument_type`:**
   - Khôi phục nhãn thiết bị thật cho các mẫu val (khớp hỗn hợp thiết bị của test nếu có nguồn), **và** bổ sung bài kiểm tra bắt buộc với `instrument_type = "UNKNOWN"` để đảm bảo không mô hình/ngưỡng nào bám vào `"timsTOF"`.

3. **Phá thiên lệch `100% in_pc_100m` của C2 & làm sạch C3:**
   - Tách riêng báo cáo C2 thành **`C2_outsider_8`** (8 mẫu outsider) và **`C2_core`**; không cho phép gain từ `C2_outsider_8` được tính nguyên giá 1.0× vào điểm chọn nộp (chiết khấu 0.25× hoặc bổ sung mẫu C2 ngoài PC100M).
   - Trong C3, tách riêng 24 mẫu Enveda (0 ứng viên/0 hit — nhiễu chết) và 25 mẫu MassBank đã hạng 1–3 sẵn trong PubChemLite khỏi phần thực sự đánh giá truy hồi mới.

4. **Thay 1 con số tổng bằng Bảng điểm 4 chỉ số + Backtest ngược trên H1–H10:**
   - Mọi thí nghiệm bắt buộc in 4 số: **(1) `LB-Proxy MRR@25`**, **(2) `Locked-K=3 ΔMRR@25`**, **(3) `D_{1..3}` + `Rank-1 Win:Loss` (trừ 8 outsider)**, **(4) `C1-only ΔMRR@25`**.
   - **Tiêu chuẩn nghiệm thu Val v2:** Chạy lại toàn bộ lịch sử **H1–H10** qua Val v2 + Luật 2 Cổng. Val v2 chỉ được coi là đạt khi xếp đúng chiều thực tế **`{0.515, H1/H4} > {H9, H10} > {H2, H3, H5, H6, H8}`** (tương quan thứ hạng dương với LB thay vì ngược chiều như hiện tại).

[exited with code 0]
