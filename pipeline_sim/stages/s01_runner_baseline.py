"""Stage s01: replay frozen pipeline qua runner.py subprocess.

Nguồn: orchestrator cell 9 (run_stage([sys.executable, CODE/'runner.py', FROZEN,
FROZEN_SHA256, ROOT], ROOT/'submission_pipeline.log', 'Public 0.465 pipeline')).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from pipeline_sim import registry


def build_runner_cmd(
    code_dir: Path, frozen: Path, sha: str, work: Path
) -> tuple[list[str], Path, bool]:
    """Sinh lệnh runner.py + log path + stream flag."""
    cmd = [sys.executable, str(code_dir / "runner.py"), str(frozen), sha, str(work)]
    log = work / "submission_pipeline.log"
    stream = os.environ.get("PSIM_STREAM", "0") == "1"
    return cmd, log, stream


def _run_logged(cmd: list[str], log: Path, stream: bool) -> int:
    t0 = time.time()
    with log.open("w") as handle:
        proc = subprocess.Popen(
            cmd,
            cwd=str(Path.cwd()),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in proc.stdout:
            handle.write(line)
            handle.flush()
            if stream:
                print(line, end="")
        proc.wait()
    print(f"[psim s01] runner exit={proc.returncode} {time.time() - t0:.0f}s")
    return proc.returncode


@registry.register("s01_runner_baseline")
def s01(ctx: dict) -> dict:
    """Chạy runner.py: replay frozen 0.465 → submission.csv + evidence parquet."""
    code_dir = Path(ctx["engine_path"]).resolve()
    frozen = code_dir / "frozen_0465.ipynb"
    sha = ctx["frozen_sha"]
    work = (Path(ctx["cache_dir"]) / "work").resolve()
    cmd, log, stream = build_runner_cmd(code_dir, frozen, sha, work)
    work.mkdir(parents=True, exist_ok=True)
    # Frozen cell 4 fallback Path("data/raw") — chạy CWD=work nên cần symlink
    link = work / "data"
    if not link.exists():
        link.mkdir()
        (link / "raw").symlink_to(Path("data/raw").resolve(), target_is_directory=True)
    # Preflight Kaggle mounts: pipeline cần /kaggle/input tree (datasets này nằm
    # trên Kaggle; local chỉ có kaggle_datasets/. Thiếu → fail rõ ràng TRƯỚC runner.)
    input_root = Path("/kaggle/input")
    if not input_root.exists():
        raise RuntimeError(
            "s01 cần /kaggle/input mounts (casmi26-fold-safe-fpnet v.v.) — "
            "chỉ chạy được trên Kaggle hoặc sau khi tải datasets về /kaggle/input-like tree. "
            "Xem pipeline_sim/STAGES.md mục 'Runs where'."
        )
    sub = work / "submission.csv"
    if ctx.get("allow_partial") and sub.is_file():
        # Submission từ run trước (pipeline 95% xong, fail assert post-processing).
        # Skip runner để giữ file — tái tạo phải chạy 2 giờ.
        print(
            "[psim s01] partial skip: submission.csv đã có (allow_partial), bỏ qua runner"
        )
    else:
        # Runner yêu cầu fresh dir (không submission.csv, không work/spec_meta.parquet)
        stale = [
            q
            for q in (
                work / "submission.csv",
                work / "work" / "spec_meta.parquet",
            )
            if q.exists()
        ]
        if stale:
            raise RuntimeError(f"s01 cần fresh work dir, còn: {stale}")
        rc = _run_logged(cmd, log, stream)
        if rc != 0:
            if ctx.get("allow_partial") and sub.is_file():
                print(
                    f"[psim s01] partial: exit {rc} nhưng submission.csv có; tiếp tục (allow_partial)"
                )
            else:
                raise RuntimeError(f"runner.py exit {rc}, log: {log}")
    sub = work / "submission.csv"
    if not sub.exists():
        raise RuntimeError(f"runner xong nhưng không có submission.csv, log: {log}")
    ctx["submission_csv"] = str(sub)
    ctx["work_dir"] = str(work)
    return ctx
