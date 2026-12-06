"""Convert Enveda public spectra into the compact generator schema."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

try:
    from .prepare_gen_train import (
        SCHEMA,
        collision_energy_mean,
        formula_exact_mass,
        normalize_adduct,
        normalize_instrument,
        trim_peaks,
    )
except ImportError:
    from prepare_gen_train import (
        SCHEMA,
        collision_energy_mean,
        formula_exact_mass,
        normalize_adduct,
        normalize_instrument,
        trim_peaks,
    )

ENVEDA_COLUMNS = [
    "inchikey",
    "smiles",
    "formula",
    "adduct",
    "pepmass",
    "collision_energies",
    "instrument",
    "ionmode",
    "num_peaks",
    "mzs",
    "intensities",
]
SOURCE_NAME = "enveda-180-public-novel"


def load_exclude_keys(paths: list[Path]) -> set[str]:
    """Load InChIKey14 exclusions from train or project key tables."""
    keys: set[str] = set()
    for path in paths:
        available = set(pq.ParquetFile(path).schema_arrow.names)
        if "inchikey14" in available:
            column = "inchikey14"
        elif "key14" in available:
            column = "key14"
        elif "key" in available:
            column = "key"
        else:
            raise ValueError(f"no key column in {path}")
        values = pq.read_table(path, columns=[column])[column].to_pylist()
        keys.update(
            str(value)[:14]
            for value in values
            if value is not None and str(value).strip().lower() not in {"", "nan", "none"}
        )
    return keys


def _parse_peak_values(values) -> np.ndarray:
    output: list[float] = []
    for value in values or []:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(number):
            output.append(number)
    return np.asarray(output, dtype=np.float64)


def enveda_row_to_record(
    row,
    *,
    max_peaks: int,
    min_peaks: int,
    intensity_floor: float,
    instrument_policy: str,
    exclude_keys: set[str],
) -> dict | None:
    """Build one generator row from an Enveda filtered-parquet record."""
    if instrument_policy not in {"timsTOF", "source"}:
        raise ValueError(f"unknown instrument policy: {instrument_policy}")

    key = str(getattr(row, "inchikey", "")).strip()[:14]
    if len(key) != 14 or key in exclude_keys:
        return None
    smiles = str(getattr(row, "smiles", "")).strip()
    if not smiles or smiles.lower() in {"nan", "none"}:
        return None
    try:
        precursor = float(getattr(row, "pepmass"))
    except (TypeError, ValueError):
        return None
    if not np.isfinite(precursor) or precursor <= 0:
        return None

    mz = _parse_peak_values(getattr(row, "mzs", []))
    intensity = _parse_peak_values(getattr(row, "intensities", []))
    if len(mz) != len(intensity):
        return None
    mz, intensity = trim_peaks(
        mz,
        intensity,
        max_peaks=max_peaks,
        precursor_mz=precursor,
        intensity_floor=intensity_floor,
    )
    if len(mz) < min_peaks:
        return None

    neutral = formula_exact_mass(getattr(row, "formula", ""))
    instrument = (
        "timsTOF"
        if instrument_policy == "timsTOF"
        else normalize_instrument(getattr(row, "instrument", ""))
    )
    return {
        "key": key,
        "smiles": smiles,
        "precursor_mz": precursor,
        "neutral_mass": float(neutral) if np.isfinite(neutral) else 0.0,
        "adduct": normalize_adduct(getattr(row, "adduct", "")),
        "collision_energy_ev": collision_energy_mean(
            getattr(row, "collision_energies", None)
        ),
        "instrument": instrument,
        "source": SOURCE_NAME,
        "mz": mz.tolist(),
        "intensity": intensity.tolist(),
    }


def prepare_enveda(
    parquet_path: Path,
    out_path: Path,
    *,
    exclude_keys: set[str],
    instrument_policy: str = "timsTOF",
    max_peaks: int = 256,
    min_peaks: int = 5,
    intensity_floor: float = 0.01,
    max_smiles: int = 318,
    batch_size: int = 25000,
) -> dict:
    """Stream Enveda spectra and write the generator parquet schema."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if instrument_policy not in {"timsTOF", "source"}:
        raise ValueError(f"unknown instrument policy: {instrument_policy}")

    parquet_file = pq.ParquetFile(parquet_path)
    missing = set(ENVEDA_COLUMNS) - set(parquet_file.schema_arrow.names)
    if missing:
        raise ValueError(f"missing Enveda columns: {sorted(missing)}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    value_set = pa.array(sorted(exclude_keys), type=pa.string())
    scanned = 0
    written = 0
    skipped = 0
    selected_keys: set[str] = set()
    pending: list[dict] = []
    with pq.ParquetWriter(tmp_path, SCHEMA, compression="zstd") as writer:
        for batch in parquet_file.iter_batches(
            batch_size=batch_size,
            columns=ENVEDA_COLUMNS,
        ):
            scanned += batch.num_rows
            if exclude_keys:
                key_column = pc.utf8_slice_codeunits(
                    batch.column("inchikey").cast(pa.string()),
                    0,
                    14,
                )
                batch = batch.filter(
                    pc.invert(pc.is_in(key_column, value_set=value_set))
                )
            for row in batch.to_pylist():
                key = str(row["inchikey"])[:14]
                if len(str(row["smiles"])) > max_smiles:
                    skipped += 1
                    continue
                record = enveda_row_to_record(
                    SimpleNamespace(**row),
                    max_peaks=max_peaks,
                    min_peaks=min_peaks,
                    intensity_floor=intensity_floor,
                    instrument_policy=instrument_policy,
                    exclude_keys=exclude_keys,
                )
                if record is None:
                    skipped += 1
                    continue
                pending.append(record)
                selected_keys.add(key)
                written += 1
                if len(pending) >= 10000:
                    writer.write_table(pa.Table.from_pylist(pending, schema=SCHEMA))
                    pending.clear()
            print(
                f"[enveda] scanned={scanned:,} written={written:,} "
                f"keys={len(selected_keys):,}",
                flush=True,
            )
        if pending:
            writer.write_table(pa.Table.from_pylist(pending, schema=SCHEMA))

    os.replace(tmp_path, out_path)
    return {
        "rows": written,
        "keys": len(selected_keys),
        "scanned": scanned,
        "skipped": skipped,
        "instrument_policy": instrument_policy,
        "out": str(out_path),
        "bytes": out_path.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude-keys", type=Path, action="append", default=[])
    parser.add_argument(
        "--instrument-policy",
        choices=["timsTOF", "source"],
        default="timsTOF",
    )
    parser.add_argument("--max-peaks", type=int, default=256)
    parser.add_argument("--min-peaks", type=int, default=5)
    parser.add_argument("--intensity-floor", type=float, default=0.01)
    parser.add_argument("--max-smiles", type=int, default=318)
    parser.add_argument("--batch-size", type=int, default=25000)
    args = parser.parse_args()

    exclude_keys = load_exclude_keys(args.exclude_keys)
    report = prepare_enveda(
        args.parquet,
        args.out,
        exclude_keys=exclude_keys,
        instrument_policy=args.instrument_policy,
        max_peaks=args.max_peaks,
        min_peaks=args.min_peaks,
        intensity_floor=args.intensity_floor,
        max_smiles=args.max_smiles,
        batch_size=args.batch_size,
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
