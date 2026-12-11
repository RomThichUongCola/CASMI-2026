"""Stage s03: final check — submission format + analog channel proof.

Nguồn: outer cell 44 (final write checks) — assert số rows = sample, ≤25 SMILES/row.
Chạy local khi có submission.csv + sample_submission.csv (sau overlay).
"""

from __future__ import annotations

import csv
import glob
import hashlib
import json
from pathlib import Path

from pipeline_sim import registry


def _resolve_sample(ctx: dict) -> Path:
    """sample_csv từ ctx, hoặc mount competition trên Kaggle, hoặc data/raw local."""
    explicit = ctx.get("sample_csv")
    if explicit:
        return Path(explicit)
    hits = sorted(
        glob.glob("/kaggle/input/**/sample_submission.csv", recursive=True), key=len
    )
    for h in hits:
        if "enveda-CASMI26" in h:
            return Path(h)
    if hits:
        return Path(hits[0])
    return Path("data/raw/sample_submission.csv")


@registry.register("s03_final_check")
def s03(ctx: dict) -> dict:
    work = Path(ctx["work_dir"])
    sub = work / "submission.csv"
    sample = _resolve_sample(ctx)
    assert sub.is_file(), f"submission.csv missing: {sub}"
    with sub.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    with sample.open(encoding="utf8", newline="") as f:
        sample_ids = {r["molecule_id"] for r in csv.DictReader(f)}
    assert len(rows) == len(sample_ids), f"rows {len(rows)} != sample {len(sample_ids)}"
    assert {r["molecule_id"] for r in rows} == sample_ids, "molecule_id set mismatch"
    assert all(len(r["smiles"].split(";")) <= 25 for r in rows), (
        ">25 SMILES trong 1 row"
    )
    artifact = {
        "rows": len(rows),
        "sha256": hashlib.sha256(sub.read_bytes()).hexdigest(),
    }
    (work / "000-psim-proof.json").write_text(json.dumps(artifact, indent=2))
    ctx["proof"] = artifact
    return ctx
