"""Thống kê adduct train/test — phát hiện domain shift (dimer có trong train, không trong test)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from src.casmi.log import get_logger


def adduct_counter(parquet: Path, col: str = "adduct") -> dict[str, int]:
    import pandas as pd

    df = pd.read_parquet(parquet, columns=[col])
    return dict(Counter(df[col].fillna("NA")))


def main(out: Path = Path("artifacts/analysis/adduct_stats.json")) -> None:
    lg = get_logger("analysis.adduct_stats")
    report = {
        "train": adduct_counter(Path("data/raw/train.parquet")),
        "test": adduct_counter(Path("data/raw/test.parquet")),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True))
    lg.info(f"wrote {out}: train {len(report['train'])} adducts, test {len(report['test'])}")


if __name__ == "__main__":
    main()
