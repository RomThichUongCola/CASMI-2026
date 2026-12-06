"""Build a large timsTOF spectrum/structure parquet for fingerprint training.

`gen_train_150k.parquet` only samples 150k timsTOF spectra; the competition has
1.15M. A larger set is the cheapest way to test whether the timsTOF fingerprint
model is data-limited (val soft Tanimoto was 0.176 on 150k rows).

Rows are streamed in batches and written incrementally, so peak memory stays
bounded on a small machine.

Usage:
    .venv/bin/python scripts/build_fp_train_big.py --limit 600000 \
        --out artifacts/c2_fpds/fp_train_timstof_600k.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.casmi.chem import neutral_mass  # noqa: E402

TRAIN = Path("data/raw/train.parquet")
COLUMNS = [
    "inchikey14",
    "normalized_smiles",
    "instrument_type",
    "adduct",
    "precursor_mz",
    "collision_energy_ev",
    "ms2_mzs",
    "ms2_normalized_intensities",
]
SCHEMA = pa.schema(
    [
        ("key", pa.string()),
        ("smiles", pa.string()),
        ("mz", pa.list_(pa.float64())),
        ("intensity", pa.list_(pa.float64())),
        ("precursor_mz", pa.float64()),
        ("neutral_mass", pa.float64()),
        ("adduct", pa.string()),
        ("collision_energy_ev", pa.float64()),
        ("instrument", pa.string()),
    ]
)


def _ce(value) -> float:
    if isinstance(value, (list, tuple, np.ndarray)):
        values = [float(x) for x in value if x is not None]
        return float(np.mean(values)) if values else 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=600_000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=50_000)
    args = parser.parse_args()

    writer = pq.ParquetWriter(args.out, SCHEMA)
    written = 0
    keys: set[str] = set()
    parquet = pq.ParquetFile(TRAIN)
    for batch in parquet.iter_batches(batch_size=args.batch_size, columns=COLUMNS):
        frame = batch.to_pandas()
        tims = frame.loc[
            frame["instrument_type"]
            .astype(str)
            .str.contains("tims", case=False, na=False)
        ]
        if not len(tims):
            continue
        rows = []
        for record in tims.itertuples(index=False):
            if written >= args.limit:
                break
            key = str(record.inchikey14)
            mz = record.ms2_mzs
            intensity = record.ms2_normalized_intensities
            if mz is None or intensity is None or len(mz) == 0:
                continue
            mass = neutral_mass(float(record.precursor_mz), str(record.adduct))
            if mass is None or not np.isfinite(mass):
                continue
            keys.add(key)
            rows.append(
                {
                    "key": key,
                    "smiles": str(record.normalized_smiles),
                    "mz": [float(x) for x in mz],
                    "intensity": [float(x) for x in intensity],
                    "precursor_mz": float(record.precursor_mz),
                    "neutral_mass": float(mass),
                    "adduct": str(record.adduct),
                    "collision_energy_ev": _ce(record.collision_energy_ev),
                    "instrument": str(record.instrument_type),
                }
            )
            written += 1
        if rows:
            writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
        print(f"[big] written {written:,} rows / {len(keys):,} keys", flush=True)
        if written >= args.limit:
            break
    writer.close()
    print(f"[big] done: {written:,} rows / {len(keys):,} keys -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
