# vast1: dọn ổ đầy + sync đầu tiên

**Ngày:** 2026-12-10 · **Người:** Claude (reorg session)

## Điều gì
vast1 60GB full (còn 502MB). Dọn + sync cây repo mới.

## Đo bằng gì
df -h /workspace; ls cây remote sau sync.

## Kết quả
- Xoá (user duyệt): `/workspace/train.parquet` (3.03 GB). Giữ: c2c3_dev checkpoints,
  fiora_train, dreams_gine, gl_pkg, ice_pkg.
- Df sau: 3.4 GB free.
- `tools/sync_vast1.sh up`: /workspace/repo có experiments, pipeline_sim, src,
  analysis, tools; `import casmi` OK trên server.
- Pull về: `artifacts/stage_cache_502525_clean/` (16 MB — evidence parquet + metrics).

## Quyết định
Cây mới sống ở /workspace/repo; cache stage mới ghi vào pipeline_sim/cache/ và
pull về artifacts/pipeline_cache/ khi có run.

## Phương án bị loại
- Xoá py313 (6.2GB): chưa được duyệt.
- Xoá c3vt/fiora_train: chứa checkpoints có thể còn dùng.
