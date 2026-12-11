# Fixtures

`reference_smoke12.csv` — submission của lượt chạy Kaggle commit (SMOKE: 12 phân tử
visible, 388 dòng placeholder), dùng làm mốc cấu trúc cho `test_psim_smoke`.

**Không phải mốc byte-exact trên host khác Kaggle.** Đo 2026-12-11 trên vast1: sim chạy
đủ 11/11 overlay cell, s03 pass 400 rows, nhưng đúng 12 dòng visible khác fixture cả về
tập ứng viên (overlap 5–17/25), vì version dataset/scorer trên host khác kernel. Dùng
fixture để so cấu trúc (đủ id, ≤25 SMILES/dòng) và để phát hiện sim gãy, đừng kết luận
"sai" từ chênh lệch nội dung.

Đối chứng 2026-12-11: kernel `casmi26-h20d-0531-pillar2` **v3** chạy lại trên Kaggle
cho submission.csv **trùng byte-exact fixture này** (cùng sha256), tức Kaggle rerun tất
định và fixture đúng nguồn; lệch trên vast1 là do version dataset/scorer của host.
