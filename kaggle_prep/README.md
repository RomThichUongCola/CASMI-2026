# kaggle_prep — build dataset push lên Kaggle

Mỗi dataset = 1 thư mục với `dataset-metadata.json` ghim phiên bản + file data.

- `push_dataset.sh <dir> [--dry-run]` — `kaggle datasets create|version`; dry-run chỉ in lệnh.
- Metadata phải có `"id": "nguynhucng/<slug>"` và license; version được đọc từ
  `dataset-metadata.json` — script assert không rỗng trước khi push.
