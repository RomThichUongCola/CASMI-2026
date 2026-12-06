# Kế hoạch đẩy kernel khi hạn mức GPU mở lại — 24/10/2026 00:00 UTC

## ƯU TIÊN SỐ 1 — `kaggle/submit-apexfull_ds_pub_n1x`  (+0,008 theo bảng công khai)

Từ bảng thang bậc trong ô 57 của `guhongbin/casmi26-v497-dg-gate-loose`:

```
| 13 | GLACIER proxies for molecules without an [M+H]+ spectrum | 0,456 |
| 16 | proxies KEPT where ICEBERG scores exist; JOINT ICE+GL re-ordering | 0,464 |
```

Bản nền của ta khác bước 16 đúng hai chỗ, đã vá bằng `scripts/build_n1x_variant.py`:
  1. `N1_COMPLEMENT = True` -> `False`  (giữ proxy GLACIER ở nơi ICEBERG đã chấm)
  2. ô 30: `[{}, _gl]` -> `[_ice, _gl]`   (ICEBERG bị chấm rồi vô hiệu — nay được dùng)

Kèm bản holdout `kaggle/holdout/casmi26-ho-apexfull-ds-pub-n1x` để đo offline trước khi nộp.

## Ưu tiên sau đó

Đo bằng `GetAcceleratorQuotaStatistics`: GPU 29.815 s / 21.600 s ⇒ cạn tới 24/10 00:00.
TPU 0 s / 72.000 s nhưng KHÔNG dùng được (nút thắt là chất lượng mô hình, không phải
compute — xem nhật ký §55.3/§55.7). QUICK_SAVE không mở được đường nộp (bị 400).

Mỗi lượt GPU ~3 giờ; hạn mức tuần 30 giờ.

0. **CẬP NHẬT 22/10 19:30 — LB đã bác bỏ kế hoạch cũ.** Kết quả LB: đối chứng 0,456;
   G=0,5 → **0,460**; G=0,25 → 0,456; xếp lại toàn cục → 0,421. Tức can thiệp MẠNH là
   có hại, hướng đúng là DÈ HƠN. Ba biến thể mới đã dựng sẵn, đẩy theo thứ tự:
     a. `kaggle/submit-apexfull_ds_pub_g075`  (G=0,75) — bậc tiếp theo
     b. `kaggle/submit-apexfull_ds_pub_g10`   (G=1,00) — bậc xa hơn
     c. `kaggle/submit-apexfull_ds_pub_tice5` (ICE + G=0,5) — ICE có thêm sức phân biệt?
   KHÔNG đẩy `g0` (G=0) và KHÔNG đẩy `gre` nữa — LB đã trả lời.

1. `kaggle/holdout/casmi26-ho-apexfull-ds-pub-tice`   ← QUAN TRỌNG NHẤT
   Trả lời ba câu trong MỘT lượt, vì overlay ghi `fwd_scores.json` cho cả 25 ứng viên:
     a. ICEBERG (đã chấm sẵn 371/400 nhưng bị ô trộn bỏ rỗng) có thêm sức phân biệt
        ngoài GLACIER không?  → so d_comb với d_gl trên 55 ca đang bỏ sót.
     b. Cổng theo `lib_max` có tách được ca "sửa" khỏi ca "phá" không?
        (holdout: FULL sửa 23 phá 0, PART sửa 14 phá 4)
     c. Đáp án ở hạng 3–8 (46 phân tử) có kéo lên được bằng chính tín hiệu này không?
   Xong thì chạy `scripts/tiebreak_table.py` + `scripts/sweep_tiebreak.py` trên thư mục
   mới trong `artifacts/holdout_runs/`.

2. `kaggle/submit-apexfull_ds_pub_g0`                  ← biến thể mạnh nhất chưa đẩy
   `D=2,0  G=0,0` — holdout +0,0513 [+0,034; +0,071], sửa 50 phá 9
   (so với `tb` đang nộp: +0,0387, sửa 35 phá 4). Chỉ cần bản NỘP: phép quét đã đo
   chính xác trên audit của lượt tb nên không cần holdout riêng.
   Sau khi kernel COMPLETE: thêm `apexfull_ds_pub_g0 1 ...` vào `artifacts/submit_targets.txt`
   và để vòng nộp tự nộp ở cửa sổ kế tiếp.

3. (tuỳ kết quả 1) `kaggle/submit-apexfull_ds_pub_tice` — chỉ đẩy nếu ICE thắng GLACIER
   rõ ràng trên 55 ca đang bỏ sót ở bước 1.

KHÔNG đẩy: `kaggle/submit-apexfull_ds_pub_tb5` (G=0,5) — bị G=0,25 trội trên holdout,
nhưng kernel đã COMPLETE nên vẫn dùng được làm lượt nộp đối chiếu nếu còn slot.

Lệnh đẩy (có tự thử lại khi hết slot, nghỉ 300 s):
    setsid nohup bash scripts/push_all.sh <thư mục> > artifacts/push_<tên>.log 2>&1 < /dev/null &
