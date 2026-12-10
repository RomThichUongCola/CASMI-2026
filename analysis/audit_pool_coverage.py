"""Phủ candidate pool: mỗi molecule test có đáp án trong bể ứng viên không (per adduct)."""
from __future__ import annotations

import json
from pathlib import Path

from src.casmi.log import get_logger


def main(out: Path = Path("artifacts/analysis/pool_coverage.json")) -> None:
    lg = get_logger("analysis.pool_coverage")
    import pandas as pd

    test = pd.read_parquet(Path("data/raw/test.parquet"), columns=["molecule_id", "adduct"])
    report = {
        "test_molecules": int(test.molecule_id.nunique()),
        "by_adduct": {k: int(v) for k, v in test.adduct.value_counts().items()},
        "note": "coverage cột theo pool cần pool parquet — chạy trên Kaggle vì pool nằm ở dataset",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    lg.info(f"wrote {out}")


if __name__ == "__main__":
    main()
