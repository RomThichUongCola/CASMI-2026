# Hiệu chuẩn luật trainret (2026-11-17): cổng trượt, và lớp công khai là mã chết

Ngày 2026-11-17. Thuần CPU, không tốn lượt GPU, không nộp bài. Mục đích: trước khi xây
overlay *train-spectrum retrieval* mà `docs/frontier-diff-2026-11-17.md` coi là tầng còn
thiếu, phải trả lời hai câu: **luật đó có đúng không**, và **nó có đáng xây không**.

Cổng đăng ký trước (từ chính tài liệu đó): precision ≥ 0,95 tại cosine ≥ 0,97 thì mới được
thăng hạng 1; dưới thì hạ xuống chèn hạng 2.

Kết luận trước: **cổng trượt ở mọi ngưỡng, replay trên holdout không cứu được ca nào, và ô
trainret trong notebook 0,510 là mã chết.** Nên không xây.

## 0. Bộ dữ liệu dùng để đo

`scripts/build_trainret_store.py` quét `data/raw/train.parquet` một lượt và ghi kho truy cập
ngẫu nhiên `artifacts/c3_trainret_store/`: 2.539.608 dòng, 2.440.569 dòng có phổ, 275.810
khoá14, 68,4 triệu đỉnh, trần 40 đỉnh/dòng, bin 0,01 Da, cường độ sqrt đã chuẩn hoá L2 —
đúng phép biến đổi mà luật dùng. Kèm `key_smiles.json` (khoá14 → `normalized_smiles` đầu
tiên) để tái tạo đúng chuỗi mà overlay sẽ chèn.

## 1. Hiệu chuẩn: 20.000 truy vấn, loại đúng hàng phổ của chính truy vấn

`scripts/calibrate_trainret.py`. Cửa sổ tiền chất 12 ppm + 0,003 Da, cùng chế độ ion, cosine
trên bin 0,01 Da. Bộ tham chiếu là toàn bộ train **trừ đúng dòng truy vấn** — giữ các phổ khác
của cùng chất, vì đó chính là ca Class-1 thật.

| τ | số lần bắn | precision (mọi ca) | CI95 Wilson | precision (bỏ cặp trùng thiết bị/CE) | phủ cùng chất, khác lần đo |
|---:|---:|---:|---|---:|---:|
| 0,80 | 15.843 | 0,864 | [0,859; 0,870] | 0,915 | 0,624 |
| 0,90 | 11.700 | 0,860 | [0,854; 0,866] | 0,906 | 0,367 |
| 0,95 | 8.556 | 0,875 | [0,867; 0,881] | 0,907 | 0,234 |
| 0,97 | 6.751 | **0,897** | [0,890; 0,904] | 0,919 | 0,175 |
| 0,98 | 5.713 | 0,919 | [0,912; 0,926] | 0,923 | 0,145 |
| 0,99 | 4.422 | 0,939 | [0,931; 0,945] | 0,932 | 0,107 |
| 0,995 | 3.582 | **0,944** | [0,936; 0,951] | 0,928 | 0,089 |
| 0,999 | 2.661 | 0,940 | [0,930; 0,949] | 0,929 | 0,074 |
| 0,9999 | 2.334 | 0,939 | [0,928; 0,948] | 0,932 | 0,069 |

Cổng đòi 0,95; **không ngưỡng nào đạt**. Precision đạt đỉnh 0,944 quanh 0,995 rồi *giảm* xuống
0,939 ở 0,9999 — đòi khớp gần tuyệt đối cũng không sạch hơn. Thêm vào đó `wrong_outranks_truth`
= 8,06%: với 8% truy vấn, một cấu trúc KHÁC có cosine cao hơn chính phổ tốt nhất của đáp án.

Con số 0,897 này nói luật sai 1/10 lần khi bắn ở 0,97. Nhưng nó chưa nói gì về *giá trị*: nếu
đáp án vốn đã ở hạng 1 thì thăng hạng là no-op. Phải chạy trên hạng thật.

## 2. Replay trên holdout 400 phân tử với hạng thật của pipeline

`scripts/replay_trainret_holdout.py` chép **đúng** ô 26 của notebook: thu mọi cấu trúc có
cosine ≥ 0,80 và ≥ 6 đỉnh chung, lấy tối đa 3 cấu trúc, chèn bằng chính `normalized_smiles`
của train, khử trùng lặp theo **chuỗi** SMILES, cắt 25, và `_insert` nguyên văn. Điểm được
chấm bằng khoá metric (bỏ stereo + chuẩn hoá tautomer), không phải so chuỗi thô.

Ba khác biệt so với ô gốc, cả ba đều cho luật *nhiều* cơ hội bắn hơn chứ không ít đi: bộ tham
chiếu là toàn bộ 2,44 triệu dòng dùng được thay vì 1,2 triệu dòng đầu, không có hạn giờ, và truy
vấn lấy từ chính train chứ không từ `test.parquet`. Nên nếu luật gốc có ích thì bản này phải
lộ ra.

Tự kiểm: MRR dựng lại của danh sách gốc là **0,80542**, so với 0,80521 trong
`artifacts/holdout_diag_400/report.json` — khớp 4 chữ số, nên đường chấm điểm đúng.

| nhóm | MRR trước | MRR sau | Δ | CI95 | tốt hơn | xấu đi |
|---|---:|---:|---:|---|---:|---:|
| ALL | 0,80542 | 0,72849 | **−0,0769** | [−0,098; −0,058] | **0** | 65 |
| FULL (Class 2) | 0,70542 | 0,64364 | −0,0618 | [−0,087; −0,040] | 0 | 37 |
| PART (Class 1) | 0,90542 | 0,81333 | −0,0921 | [−0,125; −0,061] | 0 | 28 |

**Không một phân tử nào tốt lên; 65 phân tử xấu đi.** Trong 137 phân tử còn dư địa (đáp án
chưa ở hạng 1), luật cứu được **0**; trong 263 phân tử đang đúng hạng 1, nó kéo **37** ca
xuống. Tổng 575 lần can thiệp thì **359 (62,4%) là no-op** vì cấu trúc lấy về đã nằm sẵn
trong danh sách ứng viên.

Lưu ý về độ lớn: holdout này lạc quan (đáp án nằm trong bể ứng viên 100%), nên hạng 1 trước
khi can thiệp cao hơn thực tế và mỗi lần kéo tụt đắt hơn thực tế. Phần *bền* của kết quả không
phải độ lớn −0,077 mà là **số ca tốt lên = 0**: dư địa để cải thiện nằm ở 137 phân tử, và luật
không chạm được ca nào trong đó.

### Phản biện hợp lệ: truy vấn dimer

Tập ẩn **không có adduct dimer** (`data/raw/test.parquet`: cả 7 giá trị adduct đều monomer),
trong khi kho phổ train có 28,7% dòng timsTOF là `[2M+…]`. Chạy lại với chỉ các dòng truy vấn
có precursor ≤ 500 Da (bỏ dimer, giữ monomer) — `--max-precursor 500`:

| nhóm | Δ MRR | CI95 | tốt hơn | xấu đi | số lần bắn ≥0,97 |
|---|---:|---|---:|---:|---:|
| ALL | **−0,0050** | [−0,0100; −0,0012] | 0 | 7 | 50 |
| FULL | −0,0042 | [−0,0105; −0,0002] | 0 | 4 | 18 |
| PART | −0,0058 | [−0,0133; 0,0000] | 0 | 3 | 32 |

Phần lớn thiệt hại ở bảng trên đến từ truy vấn dimer, thứ tập ẩn không có. Nhưng kể cả khi đã
loại chúng, luật vẫn **không dương**: 0 ca tốt lên, 7 ca xấu đi, cận trên CI95 chạm 0 ở đúng
một nhóm. Đây không phải "gần trung tính nên thử" — không có cơ chế nào tạo ra lợi ích để bù.

## 3. Ô trainret của notebook 0,510 là mã chết

`kaggle kernels pull gloriachen0816/casmi26-0510-trainret` — dòng 123 của ô 26:

```python
    # (formula gating omitted: train formula strings are not always present, so cosine is the only gate)    def _insert(smis, new, idx):
```

`def _insert(smis, new, idx):` nằm **bên trong comment**. Hệ quả, kiểm bằng AST chứ không
bằng mắt:

- Ô chỉ định nghĩa **một** hàm: `_train_retrieval_overlay`. `_insert` không bao giờ tồn tại,
  mà các dòng 180, 183, 186 vẫn gọi nó.
- Thân mồ côi của `_insert` (dòng 124-130) bị Python hút vào vòng `for r in
  te.itertuples(...)` ở dòng 108 — xác nhận: `body statement line numbers: [109, 110, 124,
  126, 127, 128, 129, 130]`.
- Dòng 124 đọc biến `new`, mà `new` **không được gán ở đâu trong cả hàm**. Nên vòng thu thập
  truy vấn ném `NameError` ngay dòng test đầu tiên.

Lớp bọc ngoài là `try/except Exception: traceback.print_exc(); print('[train-ret] failed;
existing submission preserved.')`, và `submission.csv` chỉ được ghi đè ở cuối hàm — nên khi
chạy chấm thi ô này in traceback rồi **để nguyên submission**.

⇒ **Lớp trainret đóng góp đúng 0 vào điểm 0,510**, và giả thuyết "ta thiếu đúng tầng này" của
`docs/frontier-diff-2026-11-17.md` là sai. Khoảng cách 0,492 so với 0,510 vẫn chưa có lời
giải; nó không thể đến từ tầng này.

## 4. Vì sao tăng ngưỡng không cứu được

Precision *không* tăng đơn điệu theo cosine theo cách một người trực giác mong đợi. Trên
holdout, tách theo nhóm có/không còn phổ tham chiếu:

| dải cosine | PART còn tham chiếu (n=139) | PART hết tham chiếu (n=61) | FULL (n=200) |
|---|---:|---:|---:|
| [0,80; 0,90) | 0,900 | 0,955 | 0,000 |
| [0,90; 0,97) | 0,692 | 0,739 | 0,000 |
| [0,97; 1,01] | 0,633 | 0,625 | 0,000 |

Độ chính xác **giảm** khi cosine tăng. Nguyên nhân không phải artefact trùng đỉnh (chỉ 7/400
cặp có danh sách bin trùng y nguyên) và không phải tautomer (dùng khoá metric bỏ stereo +
chuẩn hóa tautomer, số ca lật nhãn = **0**). Cái xảy ra là: **lớp sai — một cấu trúc khác
cùng tiền chất — sinh ra chính các cosine cao nhất**, trong khi hai lần đo thật của cùng một
chất lại tản ra ở 0,85-0,95 vì sai số đo là thật. Nên đuôi trên của cosine bị lớp sai chiếm,
và ngưỡng cao hơn chỉ lọc vào đúng lớp đó.

Đó cũng là lý do nhóm FULL có precision 0,000 ở mọi dải: khi không còn phổ tham chiếu, mọi
lần bắn đều là "cấu trúc khác cùng tiền chất", và luật không có cách nào phân biệt.

## 5. Kết luận

1. Cổng đăng ký trước **trượt**: precision tại 0,97 là 0,897 [0,890; 0,904], và ngay 0,99 chỉ
   0,939. Không được thăng hạng 1.
2. Đường lùi (chèn hạng 2) cũng không: replay cho 0 ca tốt lên.
3. Ô công khai là **mã chết**, nên không có gì để chép và không có gì để so.
4. **Không xây overlay này.** Không có biến thể nào của một ngưỡng cosine đơn thuần đáng thử,
   vì lý do ở mục 4 là cấu trúc chứ không phải tinh chỉnh.

Muốn quay lại hướng này thì điều kiện tiên quyết là một bộ phân biệt **khác cosine**: thứ
tách được "cùng chất, đo lại" khỏi "cấu trúc khác, cùng tiền chất". Chín họ đặc trưng chọn
đã thất bại trước đó (CLAUDE.md), nên đây không phải việc của một tham số mới.

## Tệp sinh ra

- `scripts/build_trainret_store.py` → `artifacts/c3_trainret_store/`
- `scripts/calibrate_trainret.py` → `artifacts/c3_trainret_calibration.json`
- `scripts/sim_trainret_holdout.py` → `artifacts/c3_trainret_sim{.json,.csv}`
- `scripts/audit_trainret_identity.py` → `artifacts/c3_trainret_sim_identity.csv`
- `scripts/replay_trainret_holdout.py` → `artifacts/c3_trainret_replay{.json,.csv}`,
  `artifacts/c3_trainret_replay_mono.json`
