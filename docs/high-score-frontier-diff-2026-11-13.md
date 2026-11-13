# So cấu trúc notebook 0,500+ với bản 0,487 (2026-11-13)

## Vì sao làm việc này

Chẩn đoán holdout (`docs/holdout-diagnosis-400.md`) kết luận mọi luật chỉ chạm hạng 2–25
có trần tác động dưới ngưỡng nhiễu LB (0,008). Cùng ngày, bảng xếp hạng công khai:

| | điểm |
|---|---|
| top LB | 0,541 / 0,539 / 0,536 / 0,527 |
| một cụm dày | 0,500–0,507 (7–8 đội) |
| ta | 0,487 |

Nên câu hỏi là: cụm 0,500 có thành phần gì mà ta không có? Trả lời bằng đọc code, không
tốn lượt nộp và không tốn GPU.

## Cách đo

```bash
kaggle kernels pull ozertuu/0-500-casmi26-dual-neural-physical-isomer -p kaggle/research-ozertuu-0500 -m
kaggle kernels pull lucifer19/ionwraith-v11-evidence-guided-molecule-id -p kaggle/research-ionwraith-v11 -m
kaggle kernels pull guhongbin/casmi26-v589-alex0484-extlib -p kaggle/research-v589 -m
```

Ba notebook 766–770 nghìn ký tự, đều là fork cùng một dòng. So theo hash từng ô để tìm ô
bị sửa, rồi diff từng ô. Diff lưu ở `artifacts/frontier_diff/`.

## Kết quả

### 1. Khác biệt chung duy nhất: một kernel source

| notebook | model |
|---|---|
| `pulled-487` (ta) | dataset `bgunshui/casmi26-scorer-v2-model` |
| cả ba notebook đã kéo | `kernel_sources: popwenman/casmi26-scorer-train-v80` |

`casmi26-scorer-train-v80` không phải model bí mật: nó là kit công khai
`sanpier/casmi-spectrum-model-v1` (Apache-2.0) chạy **đúng** cấu hình gốc, chỉ đổi
`epochs 16 → 80` và sửa alias `prepare.py` (`normalized_smiles`). Nó đã COMPLETE, đầu ra
public (`final_model.pt` + `config_used.json`), nên gắn được mà không cần chạy lại.

### 2. Nhưng v80 một mình KHÔNG phải nguồn +0,013

`ionwraith` tự ghi **0,487** và `v589` ghi **0,484**, cả hai **đã** gắn v80. Vậy v80 không
chuyển được điểm. Điều này khớp với bảng trong markdown gốc của dòng này: trộn
`0.5*z(public) + 0.5*z(ours)` cho 0,480 trên nền 0,479 — tức +0,001.

### 3. `V8='BOTH'` là có hại

Bảng alex chilton mà `ionwraith` trích lại: cùng mã, `V8='BOTH'` (bật bộ xếp lại đồng phân)
= **0,461**, `V8='MASS'` = **0,481**. Bật lại RR8 mất 0,02. Khớp với kết luận đã có trong sổ
(bộ chấm đồng phân: đã đóng).

### 4. Thứ chỉ bản 0,500+ có: overlay thư viện ngoài hai tầng, biết adduct

Ô 23 của `ozertuu` (14257 ký tự, so với 11314 của ta) thay overlay một tầng bằng:

- bảng `ADDUCT_DELTA` đủ 10 adduct, tính khối lượng trung tính đúng thay vì `prec ± 1.007`;
- `is_adduct_compatible()` — `[M+Na]+` chỉ khớp `[M+Na]+`, `[M+H]+`/`[M+NH4]+` khớp nhau,
  formate khớp formate;
- cổng `abs(ExactMolWt(ứng viên) − khối lượng trung tính truy vấn) / nm <= 15 ppm`;
- ba tầng: `cos>=0.80` đẩy lên **hạng 1** (cựu leader giữ hạng 2); `0.72–0.80` chèn an toàn
  **hạng 2**; `0.65–0.72` nâng ứng viên **có sẵn trong bể** lên hạng 2;
- audit `apex_extlib_audit.json` ghi `tier1/tier2/tier3`.

Đây là thay đổi **chạm hạng 1** — đúng chỗ có điểm, và là thứ duy nhất phân biệt bản
0,500+ với hai bản 0,484/0,487.

## Giới hạn của bằng chứng

**"0,500+" của `ozertuu` là claim trong tiêu đề markdown, chưa xác minh.** API `kernels
list` không trả cột điểm cho notebook của competition, và bảng LB chỉ liệt kê đội. Nên
đây là giả thuyết có cơ chế rõ, không phải kết quả đã đo.

## Hai biến thể đã nộp

| kernel | thay đổi | ref |
|---|---|---|
| `nguynhucng/casmi26-v80ens-487` | gắn v80 + vá chọn bundle xác định (2 vá trong ô 14) | 58308437 |
| `nguynhucng/casmi26-v80apex-487` | thay ô 23 bằng overlay hai tầng | 58308442 |

Cả hai giữ nguyên 30 ô, 12 dataset, `V8='MASS'`, `LIB_HIT_GATE=0.75`,
`NP_PROMO_MARGIN=0.048` — mỗi biến thể đổi đúng một thứ, để đọc được cặp so sánh.

Lưu ý bắt buộc khi gắn v80: `_swap_to_ours` chọn `_hits[0]` theo thứ tự `rglob`, mà
`bgunshui/casmi26-scorer-v2-model` vẫn được gắn, nên không có vá chọn bundle thì "ours"
là ai sẽ tuỳ hệ thống tệp. `scripts/build_v80_ensemble_variant.py` vá đúng chỗ đó và
`assert` mỗi anchor khớp đúng một lần.
