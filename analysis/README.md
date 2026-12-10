# analysis — phân tích dataset

Script phân tích data cuộc thi (không train, không submit). Kết quả JSON vào
`artifacts/analysis/`.

- `audit_pool_coverage.py` — phủ candidate pool per-class (đọc test visible + pool).
- `adduct_stats.py` — thống kê adduct train/test (phát hiện domain shift dimer).
