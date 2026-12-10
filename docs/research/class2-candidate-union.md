# Class-2 candidate union and tail-safe GLACIER rerank

## Mục tiêu

Chỉ cải thiện Class 2: giữ nguyên ứng viên hạng 1 của pipeline hiện tại, mở rộng
ứng viên cho hạng 2-25 và dùng GLACIER để xếp lại phần đuôi.

Metric chọn là `MRR@25`, coverage, top-1 và paired molecule bootstrap. Không
chọn checkpoint hay rule theo validation loss.

## Domain đo

- 248 cấu trúc MassBank thuộc domain Class 2, tức PubChem tìm thấy cấu trúc ở
  dung sai 10 ppm.
- Danh sách nguồn được đóng băng từ pipeline hiện tại; không dùng phổ tham chiếu
  của chính các cấu trúc này.
- Bootstrap theo phân tử, 4.000 lần.

## Kết quả offline

| Rule | MRR@25 | Coverage | Top-1 |
|---|---:|---:|---:|
| Base list | 0,4509 | 180/248 | 0,3427 |
| Union + RRF | 0,4342 | 182/248 | 0,3105 |
| Union + RRF + GLACIER weight 0,5 | 0,4886 | 183/248 | 0,3629 |
| Tail-safe union + GLACIER | 0,4775 | 183/248 | 0,3427 |
| Formula oracle, chỉ là upper bound | 0,5560 | 188/248 | 0,4516 |

Paired improvement so với base:

- Full union + GLACIER: `+0,03767`, 95% CI `[+0,01401, +0,06193]`,
  `P(better) = 0,99875`.
- Tail-safe union + GLACIER: `+0,02658`, 95% CI `[+0,01601, +0,03797]`,
  `P(better) = 1,0`.

Rule được chọn để thử submission là **tail-safe union + GLACIER**: hạng 1 của
base được giữ nguyên. Lý do là các thay đổi hạng 1 trước đây thường mất điểm
trên public LB, trong khi gain offline của full union chỉ hơn tail-safe khoảng
`0,011 MRR`.

Overlay mặc định chỉ áp dụng union khi molecule có ít nhất một GLACIER score
hợp lệ. Nếu không, danh sách gốc được giữ nguyên; điều này tránh dùng RRF-only
union, vốn tệ hơn base trong offline. Với gate này, MRR là `0,47695`, paired
delta `+0,02603`, 95% CI `[+0,01600, +0,03683]`.

## Formula oracle

Oracle dùng công thức MassBank tại thời điểm đánh giá, nên không triển khai được.
Ba heuristic công thức từ top-3/top-5 candidate không tạo gain đáng tin cậy:
cách tốt nhất chỉ tăng khoảng `0,0013 MRR`, dưới ngưỡng nhiễu. Không đưa
formula heuristic vào submission.

## Notebook

Builder:

```bash
.venv/bin/python scripts/build_class2_union_variant.py
```

Output mặc định cũ: `kaggle/fork-c2union`, dựng từ source `0.479`.

Notebook chấm toàn bộ candidate union bằng GLACIER, cập nhật `GL_SCORES`, rồi
chạy overlay tail-safe.

Đây là nhánh union historical. Mass prior sáu source đã bị loại khỏi
recommendation vì `pref`/`tail`/`overflow` làm hỏng transfer timsTOF. Variant
hiện tại dùng `scripts/build_class2_honest_variant.py`, đặt
`UNION_MASS_MIN_SOURCES = 99` trong cell union cũ, rồi append
`kaggle/overlays/class2_honest_mass_prior.py`; xem
`docs/class2-ltr-ranker.md` mục 11.

Source public tốt nhất hiện tại là `0.487`, được kéo về `kaggle/pulled-487`.
Builder hỗ trợ source có tên notebook riêng và có thể patch `COMMIT_MODE`:

```bash
C2U_SRC=kaggle/pulled-487 \
C2U_OUT=kaggle/fork-c2union-487smoke \
C2U_ID=nguynhucng/casmi26-c2union-487smoke \
C2U_COMMIT_MODE=smoke \
.venv/bin/python scripts/build_class2_union_variant.py
```

`kaggle/fork-c2union-487` đã chạy xong fast commit nhưng fast commit dùng sample
submission và không tạo `e004_candidate_inputs.json`, nên không kiểm chứng được
overlay. `kaggle/fork-c2union-487smoke` đang chạy pipeline thật trên 12 phân tử
visible để xác nhận union, GLACIER và overlay trước khi nộp.

URL các kernel:

```text
https://www.kaggle.com/code/nguynhucng/casmi26-fork-c2union
https://www.kaggle.com/code/nguynhucng/casmi26-c2union-487
https://www.kaggle.com/code/nguynhucng/casmi26-c2union-487smoke
```

Chỉ gọi đây là cải thiện submission sau khi kernel chạy xong và score công khai
cao hơn baseline hiện tại.

## Artifact

- `artifacts/c2_candidate_union/report.json`
- `artifacts/c2_candidate_union/per_query.csv`
- `artifacts/c2_candidate_union/selected_candidates.csv`

Code:

- `src/casmi/candidate_ranking.py`
- `scripts/eval_c2_candidate_union.py`
- `kaggle/overlays/class2_union_tail.py`
- `scripts/build_class2_union_variant.py`
- `kaggle/pulled-487/`
- `kaggle/fork-c2union-487/`
- `kaggle/fork-c2union-487smoke/`
