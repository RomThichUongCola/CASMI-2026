"""Build a compact spectrum-to-SMILES training set for the generator."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

COLUMNS = [
    "inchikey14",
    "normalized_smiles",
    "precursor_mz",
    "instrument_type",
    "ms2_mzs",
    "ms2_normalized_intensities",
    "adduct",
    "collision_energy_ev",
    "ingest_lib",
    "molecular_formula",
]

SCHEMA = pa.schema(
    [
        ("key", pa.string()),
        ("smiles", pa.string()),
        ("precursor_mz", pa.float32()),
        ("neutral_mass", pa.float32()),
        ("adduct", pa.string()),
        ("collision_energy_ev", pa.float32()),
        ("instrument", pa.string()),
        ("source", pa.string()),
        ("mz", pa.list_(pa.float32())),
        ("intensity", pa.list_(pa.float32())),
    ]
)

TEST_ADDUCTS = [
    "[M+H]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M-H]-",
    "[M-H2O-H]-",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
]

ADDUCT_DELTAS = {
    "[M+H]+": 1.007276,
    "[M+NH4]+": 18.033823,
    "[M-H2O+H]+": -17.003289,
    "[M-2H2O+H]+": -35.013853,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M-H]-": -1.007276,
    "[M-H2O-H]-": -19.018390,
    "[M+CH2O2-H]-": 44.998204,
    "[M+Cl]-": 34.969402,
}

ATOMIC_MASSES = {
    "C": 12.0,
    "H": 1.00782503223,
    "N": 14.00307400443,
    "O": 15.99491461957,
    "P": 30.97376199842,
    "S": 31.9720711744,
    "F": 18.99840316273,
    "Cl": 34.968852682,
    "Br": 78.9183376,
    "I": 126.9044719,
    "Si": 27.97692653465,
    "Na": 22.9897692820,
    "K": 38.9637064864,
    "Ca": 39.96259098,
    "Mg": 23.985041697,
    "Fe": 55.93493633,
    "Zn": 63.92914201,
    "Se": 79.9165218,
}

FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")

SOURCE_PRIORITY = {
    "riken": 100,
    "gnps": 95,
    "massbank": 90,
    "mona": 85,
    "spectraverse": 80,
    "pluskal_ms2": 75,
    "enveda-np-examples": 70,
    "msdial": 60,
    "masaryk": 55,
    "drug_plus": 50,
    "enveda-180": 10,
}


def normalize_adduct(adduct) -> str:
    """Map source spellings to the adduct vocabulary used by the test set."""
    value = str(adduct).strip()
    aliases = {
        "[M+FA-H]-": "[M+CH2O2-H]-",
        "[M+H-H2O]+": "[M-H2O+H]+",
        "[M+CH3COO]-": "[M+CH2O2-H]-",
    }
    return aliases.get(value, value)


def collision_energy_mean(value) -> float:
    """Read a scalar or a list-like collision-energy field."""
    if value is None:
        return 0.0
    text = str(value)
    nums = np.asarray(
        [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)],
        dtype=np.float64,
    )
    nums = nums[np.isfinite(nums)]
    return float(nums.mean()) if len(nums) else 0.0


def normalize_instrument(value) -> str:
    text = str(value).strip().lower()
    if "tims" in text:
        return "timsTOF"
    if "orbitrap" in text or "fourier" in text or text in {"ft", "hybrid ft"}:
        return "Orbitrap"
    if "qtof" in text or "q-tof" in text or "tof" in text:
        return "QTOF"
    if "iontrap" in text or "ion trap" in text or "it" in text:
        return "IonTrap"
    return "Other"


def formula_exact_mass(formula) -> float:
    """Parse a neutral molecular formula into monoisotopic mass."""
    text = str(formula).strip()
    if not text or text.lower() in {"nan", "none"}:
        return float("nan")
    total = 0.0
    pos = 0
    for match in FORMULA_TOKEN.finditer(text):
        if match.start() != pos:
            return float("nan")
        element, count = match.groups()
        if element not in ATOMIC_MASSES:
            return float("nan")
        total += ATOMIC_MASSES[element] * (int(count) if count else 1)
        pos = match.end()
    if pos != len(text) or total <= 0:
        return float("nan")
    return total


def neutral_mass_from_adduct(precursor_mz: float, adduct) -> float:
    delta = ADDUCT_DELTAS.get(normalize_adduct(adduct))
    if delta is None:
        return float("nan")
    return float(precursor_mz) - delta


def trim_peaks(
    mzs,
    intensities,
    max_peaks: int,
    precursor_mz: float | None = None,
    intensity_floor: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep the strongest peaks, then sort by m/z."""
    mz = np.asarray(mzs, dtype=np.float64)
    intensity = np.asarray(intensities, dtype=np.float64)
    if mz.shape != intensity.shape:
        raise ValueError("mz and intensity lengths differ")
    valid = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
    if precursor_mz is not None and np.isfinite(precursor_mz):
        valid &= mz <= float(precursor_mz) + 2.0
    mz, intensity = mz[valid], intensity[valid]
    if not len(mz):
        return mz.astype(np.float32), intensity.astype(np.float32)
    if intensity_floor > 0:
        floor = float(intensity.max()) * intensity_floor
        keep = intensity >= floor
        mz, intensity = mz[keep], intensity[keep]
    if not len(mz):
        return mz.astype(np.float32), intensity.astype(np.float32)
    keep = np.argsort(-intensity, kind="stable")[:max_peaks]
    keep = keep[np.argsort(mz[keep], kind="stable")]
    mz = mz[keep]
    intensity = intensity[keep]
    return mz.astype(np.float32), intensity.astype(np.float32)


def rows_to_table(rows: list[dict]) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=SCHEMA)


def _row_to_record(
    row,
    max_peaks: int,
    min_peaks: int,
    intensity_floor: float,
) -> dict | None:
    key = str(row.inchikey14)
    smiles = str(row.normalized_smiles)
    if not key or key == "nan" or not smiles or smiles == "nan":
        return None
    try:
        precursor = float(row.precursor_mz)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(precursor) or precursor <= 0:
        return None
    mz, intensity = trim_peaks(
        row.ms2_mzs,
        row.ms2_normalized_intensities,
        max_peaks,
        precursor_mz=precursor,
        intensity_floor=intensity_floor,
    )
    if len(mz) < min_peaks:
        return None
    neutral = formula_exact_mass(getattr(row, "molecular_formula", ""))
    if not np.isfinite(neutral):
        neutral = neutral_mass_from_adduct(precursor, getattr(row, "adduct", ""))
    return {
        "key": key,
        "smiles": smiles,
        "precursor_mz": precursor,
        "neutral_mass": float(neutral) if np.isfinite(neutral) else 0.0,
        "adduct": normalize_adduct(getattr(row, "adduct", "")),
        "collision_energy_ev": collision_energy_mean(
            getattr(row, "collision_energy_ev", None)
        ),
        "instrument": normalize_instrument(getattr(row, "instrument_type", "")),
        "source": str(getattr(row, "ingest_lib", "")),
        "mz": mz.tolist(),
        "intensity": intensity.tolist(),
    }


def prepare_class3(
    train_path: Path,
    out_path: Path,
    max_non_enveda_keys: int,
    max_enveda_keys: int,
    max_spectra_per_key: int,
    max_smiles: int,
    max_peaks: int,
    min_peaks: int,
    intensity_floor: float,
    write_batch: int = 20000,
) -> dict:
    """Select diverse structures and retain up to a few spectra per structure."""
    pf = pq.ParquetFile(train_path)
    selected: dict[str, list[dict]] = {}
    n_non_enveda = 0
    n_enveda = 0
    scanned = 0

    for rg in range(pf.metadata.num_row_groups):
        frame = pf.read_row_group(rg, columns=COLUMNS).to_pandas()
        for row in frame.itertuples(index=False):
            scanned += 1
            source = str(getattr(row, "ingest_lib", ""))
            key = str(getattr(row, "inchikey14", ""))
            if not key or key == "nan":
                continue
            is_enveda = source == "enveda-180"
            if key not in selected:
                if is_enveda and n_enveda >= max_enveda_keys:
                    continue
                if not is_enveda and n_non_enveda >= max_non_enveda_keys:
                    continue
                if is_enveda:
                    n_enveda += 1
                else:
                    n_non_enveda += 1
                selected[key] = []

            smiles = str(getattr(row, "normalized_smiles", ""))
            if not smiles or smiles == "nan" or len(smiles) > max_smiles:
                continue
            prior = selected[key]
            if len(prior) >= max_spectra_per_key:
                worst = min(
                    prior,
                    key=lambda rec: (
                        SOURCE_PRIORITY.get(rec["source"], 0),
                        len(rec["mz"]),
                    ),
                )
                if (
                    SOURCE_PRIORITY.get(source, 0),
                    len(str(getattr(row, "ms2_mzs", []))),
                ) <= (
                    SOURCE_PRIORITY.get(worst["source"], 0),
                    len(worst["mz"]),
                ):
                    continue
                prior.remove(worst)
            record = _row_to_record(
                row,
                max_peaks=max_peaks,
                min_peaks=min_peaks,
                intensity_floor=intensity_floor,
            )
            if record is not None:
                prior.append(record)
        print(
            f"[prepare-class3] rg={rg + 1}/{pf.metadata.num_row_groups} "
            f"keys={len(selected):,} non_enveda={n_non_enveda:,} "
            f"enveda={n_enveda:,} scanned={scanned:,}",
            flush=True,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    pending: list[dict] = []
    written = 0
    with pq.ParquetWriter(tmp_path, SCHEMA, compression="zstd") as writer:
        for key in sorted(selected):
            for record in selected[key]:
                pending.append(record)
                written += 1
                if len(pending) >= write_batch:
                    writer.write_table(rows_to_table(pending))
                    pending.clear()
        if pending:
            writer.write_table(rows_to_table(pending))
    os.replace(tmp_path, out_path)
    return {
        "rows": written,
        "keys": len(selected),
        "scanned": scanned,
        "out": str(out_path),
        "bytes": out_path.stat().st_size,
    }


def prepare(
    train_path: Path,
    out_path: Path,
    limit: int,
    max_smiles: int,
    max_peaks: int,
    write_batch: int = 20000,
) -> dict:
    pf = pq.ParquetFile(train_path)
    seen: set[str] = set()
    pending: list[dict] = []
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if tmp_path.exists():
        tmp_path.unlink()

    scanned = 0
    kept = 0
    with pq.ParquetWriter(tmp_path, SCHEMA, compression="zstd") as writer:
        for rg in range(pf.metadata.num_row_groups):
            frame = pf.read_row_group(rg, columns=COLUMNS).to_pandas()
            tims = frame.instrument_type.astype(str).str.contains(
                "tims", case=False, na=False
            )
            frame = frame[tims]
            for row in frame.itertuples(index=False):
                scanned += 1
                key = str(row.inchikey14)
                smiles = str(row.normalized_smiles)
                if (
                    not key
                    or key == "nan"
                    or key in seen
                    or not smiles
                    or smiles == "nan"
                    or len(smiles) > max_smiles
                ):
                    continue
                try:
                    precursor = float(row.precursor_mz)
                except (TypeError, ValueError):
                    continue
                if not np.isfinite(precursor) or precursor <= 0:
                    continue
                record = _row_to_record(
                    row,
                    max_peaks=max_peaks,
                    min_peaks=3,
                    intensity_floor=0.0,
                )
                if record is None:
                    continue
                seen.add(key)
                pending.append(record)
                kept += 1
                if len(pending) >= write_batch:
                    writer.write_table(rows_to_table(pending))
                    pending.clear()
                    print(
                        f"[prepare] rg={rg + 1}/{pf.metadata.num_row_groups} "
                        f"kept={kept:,} scanned={scanned:,}",
                        flush=True,
                    )
                if limit and kept >= limit:
                    break
            if pending:
                writer.write_table(rows_to_table(pending))
                pending.clear()
            print(
                f"[prepare] finished rg={rg + 1}/{pf.metadata.num_row_groups} "
                f"kept={kept:,} scanned={scanned:,}",
                flush=True,
            )
            if limit and kept >= limit:
                break

    os.replace(tmp_path, out_path)
    return {
        "rows": kept,
        "scanned": scanned,
        "out": str(out_path),
        "bytes": out_path.stat().st_size,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--out", default="artifacts/gen_train_150k.parquet")
    ap.add_argument(
        "--mode",
        choices=["one", "class3"],
        default="one",
        help="one: one spectrum per structure; class3: diverse multi-spectrum set",
    )
    ap.add_argument("--limit", type=int, default=150000)
    ap.add_argument("--max-smiles", type=int, default=318)
    ap.add_argument("--max-peaks", type=int, default=256)
    ap.add_argument("--min-peaks", type=int, default=5)
    ap.add_argument("--intensity-floor", type=float, default=0.01)
    ap.add_argument("--max-non-enveda-keys", type=int, default=150000)
    ap.add_argument("--max-enveda-keys", type=int, default=150000)
    ap.add_argument("--max-spectra-per-key", type=int, default=3)
    args = ap.parse_args()
    if args.mode == "class3":
        result = prepare_class3(
            Path(args.train),
            Path(args.out),
            max_non_enveda_keys=args.max_non_enveda_keys,
            max_enveda_keys=args.max_enveda_keys,
            max_spectra_per_key=args.max_spectra_per_key,
            max_smiles=args.max_smiles,
            max_peaks=args.max_peaks,
            min_peaks=args.min_peaks,
            intensity_floor=args.intensity_floor,
        )
    else:
        result = prepare(
            Path(args.train),
            Path(args.out),
            limit=args.limit,
            max_smiles=args.max_smiles,
            max_peaks=args.max_peaks,
        )
    print(result, flush=True)


if __name__ == "__main__":
    main()
