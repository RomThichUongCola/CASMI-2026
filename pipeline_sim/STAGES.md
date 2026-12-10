# STAGES — map notebook nền (H20d trên 0.531) → pipeline_sim stages

Nguồn sự thật: `kaggle/phase-h20d-0531-pillar2/notebook.ipynb` (45 cells).

## Cấu trúc hai lớp

Notebook có **hai lớp thực thi**:

1. **Lớp orchestrator** (cells 2–11, 13–35 của notebook outer): materialise `p2s_code/`
   (8 module: runner.py, export_evidence.py, neural_scores.py, submission.py, ranking.py,
   bundle.py, consensus.py, outsiders.py) từ MODULES dict + FROZEN_B64 (notebook
   **frozen 0.465** nguyên vẹn, pin SHA-256 `d1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88`),
   rồi chạy `runner.py` = **thi tuần tự 59 cells của frozen notebook trong 1 subprocess**.
2. **Lớp pipeline thật** = các cell code của frozen 0.465 (decode từ FROZEN_B64):
   đó mới là các stage vật lý của pipeline.

## Stage của lớp pipeline (frozen 0.465, cell index trong frozen notebook)

| frozen cell | stage | vai trò |
|---|---|---|
| 02–20 | s_setup | locate mounts, ROLE, EDA release, metric-identity fusion setup |
| 21–24 | s_provenance | credits + provenance + metric audit + safe tail setup |
| 25–29 | s_commit | setup + commit switch (SMOKE 12 molecules khi commit) |
| 31–32 | s_engine2 | Engine 2: hai ranker (BIO + AFIX) subprocess + RRF fusion |
| 33–34 | s_pubchem | PubChem-only channel + popularity prior (V17_PATCH) |
| 35–37 | s_engine1 | Engine 1 (Ahmed v4n) + FPNet bank + spectrum cache |
| 38–39 | s_base_lists | Main candidate lists + pool popularity re-rank |
| 40–41 | s_glacier_iceberg | ICEBERG + GLACIER spectrum simulators (83KB, CLAW FIX) |
| 42–43 | s_pubchem_merge | Gated PubChem merge → submission.csv (baseline) |
| 44–45 | s_two_engine_fusion | Two-engine fusion + final simulator re-rank (ALPHA=0.6, KRR=3.0) |
| 46–48 | s_metric_audit | Final metric audit (METRIC_SOURCE_SHA256 pin) |
| 49–53 | s_overlay | Independent experimental overlay: observer, fragment score, factorial entry, rank-2 placement |
| 54–56 | s_receipt | V43 dataset sources + try/finally |

Sau đó quay lại lớp orchestrator:

| outer cell | stage | vai trò |
|---|---|---|
| 33–34 | s_materialise | decode MODULES + FROZEN_B64, verify pin, ghi `p2s_code/` |
| 35 (cell 31 blob) | s_sim_omni | `_sim_omni_network_synergy` |
| 37 | s_snapshot | copy submission.csv → submission_pre_overlay.csv |
| 38–40 | s_strat | e160 strat overlay + weak-group helper + STRAT late stages |
| 42 | s_rank1_swap | Neural rank-1 swap (nền 0.531 = +0.004) |
| 43 | s_h20c | PHASE H20c: 5-Fold Contrastive FIORA + 4×NegGL trên 0.531 base |
| 44 | s_write | viết submission.csv cuối (csv module) |

## pipeline_sim stage numbering (thứ tự thực thi)

| psim stage | nguồn (outer cell / frozen cell) | I/O chính |
|---|---|---|
| `s00_materialise` | outer 33 + 8 | → `p2s_code/*.py` (8 module) + `frozen_0465.ipynb`, FROZEN pin verify |
| `s01_runner_baseline` | runner.py = frozen 02–56 | subprocess: toàn bộ pipeline 0.465 → `work/submission.csv`, `submission_baseline0465.csv`, `frozen_candidate_evidence.parquet` |
| `s02_overlay_cells` | outer 35–44 (trừ 41, xem exclusion) | subprocess driver chạy 9 overlay cells path-substituted |
| `s03_final_check` | outer 44 checks | assert format + `000-psim-proof.json` |

> **Chạy ở đâu:** s00/s03 local; s01/s02 cần `/kaggle/input` mounts (datasets cuộc thi
> + checkpoints) — chỉ chạy trên Kaggle hoặc sau khi dựng input-like tree. Alias CLI:
> `upto=s00` resolve `s00_materialise`. Overlays split tách theo outer cell —
> s02 chứa 35–44 trừ 41; chi tiết từng cell xem bảng "Stage của lớp pipeline". |

## Quy tắc stage hoá

- Mỗi stage = module `pipeline_sim/stages/sNN_<tên>.py`, hàm `(ctx) -> ctx`,
  đăng ký `registry.register("sNN")`.
- Output ghi vào `pipeline_sim/cache/<stage>/<key>/`, path trả về qua ctx.
- Thân hàm = code cell đưa sang nguyên văn (đổi path `/kaggle/working` → cache dir),
  KHÔNG rewrite logic.
- Stage nào dùng subprocess (runner.py) giữ nguyên cơ chế subprocess khi replay
  (không monkey-patch qua process boundary — learning "hard-won constraints").
