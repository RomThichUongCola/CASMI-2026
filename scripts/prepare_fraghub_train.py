"""Prepare FragHub experimental spectra for generator training."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

try:
    from .prepare_gen_train import (
        SCHEMA,
        collision_energy_mean,
        formula_exact_mass,
        normalize_adduct,
        normalize_instrument,
        rows_to_table,
        trim_peaks,
    )
except ImportError:
    from prepare_gen_train import (
        SCHEMA,
        collision_energy_mean,
        formula_exact_mass,
        normalize_adduct,
        normalize_instrument,
        rows_to_table,
        trim_peaks,
    )

FRAGHUB_COLUMNS = [
    "FILENAME",
    "PREDICTED",
    "MSLEVEL",
    "PRECURSORMZ",
    "EXACTMASS",
    "FORMULA",
    "PRECURSORTYPE",
    "INSTRUMENTTYPE",
    "SMILES",
    "INCHIKEY",
    "COLLISIONENERGY",
    "PEAKS_LIST",
]
SOURCE_PRIORITY = {
    "MassBankRIKEN.msp": 100,
    "MassBankNIST.msp": 95,
    "MoNA-export-Experimental_Spectra.json": 90,
    "ALL_GNPS.json": 80,
    "MSMS-Public_all-pos-VS19.msp": 75,
    "Metaboanalyst_POS.csv": 60,
    "20250828_targetmol_hts_np_pos_ms2.json": 55,
    "20250828_mcediv_50k_sub_pos_ms2.json": 50,
}


def parse_peak_list(value) -> tuple[np.ndarray, np.ndarray]:
    """Parse FragHub's ``mz intensity; ...`` peak representation."""
    mzs: list[float] = []
    intensities: list[float] = []
    text = str(value).replace("\n", ";").replace(",", " ")
    for item in text.split(";"):
        parts = item.split()
        if len(parts) < 2:
            continue
        try:
            mz = float(parts[0])
            intensity = float(parts[1])
        except ValueError:
            continue
        if np.isfinite(mz) and np.isfinite(intensity):
            mzs.append(mz)
            intensities.append(intensity)
    if not mzs:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)
    order = np.argsort(mzs, kind="stable")
    return (
        np.asarray(mzs, dtype=np.float64)[order],
        np.asarray(intensities, dtype=np.float64)[order],
    )


def fraghub_row_to_record(
    row,
    max_peaks: int,
    min_peaks: int,
    intensity_floor: float,
    exclude_keys: set[str],
) -> dict | None:
    if str(getattr(row, "PREDICTED", "")).strip().lower() not in {
        "false",
        "0",
        "no",
        "f",
    }:
        return None
    if str(getattr(row, "MSLEVEL", "")).strip() not in {"2", "2.0"}:
        return None

    key = str(getattr(row, "INCHIKEY", "")).strip()[:14]
    if len(key) != 14 or key in exclude_keys:
        return None
    smiles = str(getattr(row, "SMILES", "")).strip()
    if not smiles or smiles.lower() in {"nan", "none", "not found"}:
        return None
    try:
        precursor = float(getattr(row, "PRECURSORMZ"))
    except (TypeError, ValueError):
        return None
    if not np.isfinite(precursor) or precursor <= 0:
        return None

    mz, intensity = parse_peak_list(getattr(row, "PEAKS_LIST", ""))
    mz, intensity = trim_peaks(
        mz,
        intensity,
        max_peaks=max_peaks,
        precursor_mz=precursor,
        intensity_floor=intensity_floor,
    )
    if len(mz) < min_peaks:
        return None

    neutral = formula_exact_mass(getattr(row, "FORMULA", ""))
    if not np.isfinite(neutral):
        try:
            neutral = float(getattr(row, "EXACTMASS"))
        except (TypeError, ValueError):
            neutral = float("nan")
    return {
        "key": key,
        "smiles": smiles,
        "precursor_mz": precursor,
        "neutral_mass": float(neutral) if np.isfinite(neutral) else 0.0,
        "adduct": normalize_adduct(getattr(row, "PRECURSORTYPE", "")),
        "collision_energy_ev": collision_energy_mean(
            getattr(row, "COLLISIONENERGY", None)
        ),
        "instrument": normalize_instrument(getattr(row, "INSTRUMENTTYPE", "")),
        "source": str(getattr(row, "FILENAME", "")),
        "mz": mz.tolist(),
        "intensity": intensity.tolist(),
    }


def prepare_fraghub(
    tsv_path: Path,
    out_path: Path,
    exclude_keys: set[str],
    max_peaks: int = 128,
    min_peaks: int = 5,
    intensity_floor: float = 0.01,
    chunk_size: int = 100000,
    max_records: int = 0,
) -> dict:
    """Convert FragHub's TSV export into the generator parquet schema."""
    import pandas as pd
    import pyarrow.parquet as pq

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    scanned = 0
    written = 0
    skipped = 0
    selected_keys: set[str] = set()
    reached_limit = False
    with pq.ParquetWriter(tmp_path, SCHEMA, compression="zstd") as writer:
        chunks = pd.read_csv(
            tsv_path,
            sep="\t",
            usecols=FRAGHUB_COLUMNS,
            dtype=str,
            chunksize=chunk_size,
            on_bad_lines="warn",
        )
        for frame in chunks:
            scanned += len(frame)
            pending: list[dict] = []
            for row in frame.itertuples(index=False):
                record = fraghub_row_to_record(
                    row,
                    max_peaks=max_peaks,
                    min_peaks=min_peaks,
                    intensity_floor=intensity_floor,
                    exclude_keys=exclude_keys,
                )
                if record is None:
                    skipped += 1
                    continue
                pending.append(record)
                selected_keys.add(record["key"])
                written += 1
                if max_records and written >= max_records:
                    reached_limit = True
                    break
            if pending:
                writer.write_table(rows_to_table(pending))
            print(
                f"[fraghub] scanned={scanned:,} written={written:,} "
                f"keys={len(selected_keys):,}",
                flush=True,
            )
            if reached_limit:
                break
    os.replace(tmp_path, out_path)
    return {
        "rows": written,
        "keys": len(selected_keys),
        "scanned": scanned,
        "skipped": skipped,
        "out": str(out_path),
        "bytes": out_path.stat().st_size,
    }


def select_spectra_per_key(table, max_per_key: int = 2):
    """Keep the most authoritative, peak-rich spectra for each structure."""
    if max_per_key < 1:
        raise ValueError("max_per_key must be positive")
    if table.num_rows == 0:
        return table

    import pyarrow.compute as pc

    meta = table.select(["key", "source"]).to_pandas()
    meta["_row"] = np.arange(len(meta))
    meta["_n_peaks"] = pc.list_value_length(table["mz"]).to_numpy()
    meta["_priority"] = (
        meta["source"].map(SOURCE_PRIORITY).fillna(0).astype(np.int32)
    )
    ordered = meta.sort_values(
        ["key", "_priority", "_n_peaks"],
        ascending=[True, False, False],
        kind="stable",
    )
    selected = ordered.groupby("key", sort=False, observed=True).head(max_per_key)
    indices = np.sort(selected["_row"].to_numpy(dtype=np.int64))
    return table.take(indices)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tsv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude-keys", type=Path)
    parser.add_argument("--max-peaks", type=int, default=128)
    parser.add_argument("--min-peaks", type=int, default=5)
    parser.add_argument("--intensity-floor", type=float, default=0.01)
    parser.add_argument("--chunk-size", type=int, default=100000)
    parser.add_argument("--max-records", type=int, default=0)
    args = parser.parse_args()

    exclude_keys: set[str] = set()
    if args.exclude_keys:
        import pandas as pd

        frame = pd.read_parquet(args.exclude_keys)
        column = "key14" if "key14" in frame else "key"
        exclude_keys = set(frame[column].astype(str))

    report = prepare_fraghub(
        args.tsv,
        args.out,
        exclude_keys=exclude_keys,
        max_peaks=args.max_peaks,
        min_peaks=args.min_peaks,
        intensity_floor=args.intensity_floor,
        chunk_size=args.chunk_size,
        max_records=args.max_records,
    )
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
