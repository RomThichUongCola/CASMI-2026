"""Build a compact COCONUT sodium-salt candidate pool for Class-3 tail rescue."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.casmi.chem import monoisotopic_mass  # noqa: E402
from src.casmi.salt_injection import (  # noqa: E402
    sodium_formula_count,
    standardized_key14,
)

OUTPUT_COLUMNS = [
    "candidate_key",
    "smiles",
    "formula",
    "exact_mass",
    "n_entries",
    "coconut_id",
    "source",
]
CSV_COLUMNS = [
    "identifier",
    "canonical_smiles",
    "molecular_formula",
    "exact_molecular_weight",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_coconut_csv(path: Path, *, chunksize: int = 100_000) -> pd.DataFrame:
    """Load and normalize the latest COCONUT CSV without retaining all rows."""
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        path,
        usecols=CSV_COLUMNS,
        chunksize=chunksize,
        low_memory=False,
    ):
        mask = (
            chunk["molecular_formula"]
            .fillna("")
            .astype(str)
            .str.contains("Na", regex=False)
        )
        if mask.any():
            parts.append(chunk.loc[mask].copy())
    if not parts:
        return pd.DataFrame(
            columns=[
                "coconut_id",
                "smiles",
                "formula",
                "exact_mass",
                "n_entries",
                "source",
            ]
        )
    frame = pd.concat(parts, ignore_index=True).rename(
        columns={
            "identifier": "coconut_id",
            "canonical_smiles": "smiles",
            "molecular_formula": "formula",
            "exact_molecular_weight": "exact_mass",
        }
    )
    frame["n_entries"] = 1
    frame["source"] = "coconut_2026"
    return frame


def build_salt_pool(
    frame: pd.DataFrame,
    *,
    mass_tolerance_ppm: float = 2.0,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Keep valid, single-sodium structures and deduplicate by standardized key."""
    if mass_tolerance_ppm < 0:
        raise ValueError("mass_tolerance_ppm must be non-negative")
    audit = {
        "input_rows": int(len(frame)),
        "output_rows": 0,
        "rejected_sodium_count": 0,
        "rejected_invalid": 0,
        "rejected_mass": 0,
        "deduplicated": 0,
    }
    rows: list[dict] = []
    seen: set[str] = set()
    for row in frame.itertuples(index=False):
        formula = getattr(row, "formula", "")
        if sodium_formula_count(formula) != 1:
            audit["rejected_sodium_count"] += 1
            continue
        smiles = getattr(row, "smiles", "")
        if not isinstance(smiles, str) or not smiles.strip():
            audit["rejected_invalid"] += 1
            continue
        key = standardized_key14(smiles)
        formula_mass = monoisotopic_mass(str(formula))
        try:
            supplied_mass = float(getattr(row, "exact_mass"))
        except (TypeError, ValueError):
            supplied_mass = float("nan")
        if (
            key is None
            or formula_mass is None
            or not np.isfinite(formula_mass)
            or formula_mass <= 0
            or not np.isfinite(supplied_mass)
            or supplied_mass <= 0
        ):
            audit["rejected_invalid"] += 1
            continue
        ppm = abs(supplied_mass - formula_mass) / formula_mass * 1e6
        if ppm > mass_tolerance_ppm:
            audit["rejected_mass"] += 1
            continue
        if key in seen:
            audit["deduplicated"] += 1
            continue
        seen.add(key)
        rows.append(
            {
                "candidate_key": key,
                "smiles": smiles,
                "formula": str(formula),
                "exact_mass": supplied_mass,
                "n_entries": getattr(row, "n_entries", 0),
                "coconut_id": str(getattr(row, "coconut_id", "")),
                "source": str(getattr(row, "source", "coconut")),
            }
        )

    result = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    if len(result):
        result = result.sort_values(
            ["exact_mass", "candidate_key"],
            kind="stable",
        ).reset_index(drop=True)
    audit["output_rows"] = int(len(result))
    return result, audit


def write_salt_pool(
    frame: pd.DataFrame,
    root: Path,
    *,
    audit: dict[str, int],
    source_sha256: str,
    source_path: Path,
    source_name: str = "COCONUT 11/2026",
    license_name: str = "CC0 1.0",
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    output = root / "salt_candidates.parquet"
    frame.to_parquet(output, index=False)
    manifest = {
        "rows": int(len(frame)),
        "columns": OUTPUT_COLUMNS,
        "source": source_name,
        "source_path": str(source_path),
        "source_sha256": str(source_sha256),
        "license": license_name,
        "filter": {
            "formula_sodium_atoms": 1,
            "formula_mass_tolerance_ppm": 2.0,
            "deduplication": "tautomer-standardized InChIKey14",
        },
        "audit": audit,
        "output_sha256": _sha256(output),
    }
    (root / "salt_candidates_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            "data/external/coconut/coconut_csv-11-2026.csv"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/datasets/kaggle/c3_salt_candidates"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.source.suffix.lower() == ".csv":
        source = load_coconut_csv(args.source)
        source_name = "COCONUT 11/2026"
        license_name = "CC0 1.0"
    else:
        source = pd.read_parquet(args.source)
        source_name = "COCONUT candidate structures"
        license_name = "CC BY 4.0"
    frame, audit = build_salt_pool(source)
    write_salt_pool(
        frame,
        args.out,
        audit=audit,
        source_sha256=_sha256(args.source),
        source_path=args.source,
        source_name=source_name,
        license_name=license_name,
    )
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
