"""Stream NPLIB1's pickled spectra into a slim metadata parquet.

The source file is a top-level dictionary of spectrum dictionaries. Loading it
with pandas materializes every peak array and can exhaust memory. The custom
unpickler emits one top-level record at a time and does not retain the source
dictionary.
"""

from __future__ import annotations

import argparse
import pickle
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

_EMPTY_DICT_OPCODE = ord("}")


def _clean(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _inchikey14(value: object) -> str:
    key = _clean(value)
    return key.split("-", 1)[0] if key else ""


def metadata_row(spectrum_id: str, record: dict) -> dict:
    """Return only fields needed for provenance and overlap audits."""
    peaks = np.asarray(record.get("ms"))
    if peaks.ndim == 2 and peaks.shape[1] == 2:
        intensity = pd.to_numeric(peaks[:, 0], errors="coerce")
        mz = pd.to_numeric(peaks[:, 1], errors="coerce")
        n_peaks = int(peaks.shape[0])
        mz_min = float(np.nanmin(mz)) if len(mz) else np.nan
        mz_max = float(np.nanmax(mz)) if len(mz) else np.nan
        intensity_max = float(np.nanmax(intensity)) if len(intensity) else np.nan
    elif peaks.ndim == 2 and peaks.shape[0] == 2:
        mz = pd.to_numeric(peaks[0], errors="coerce")
        intensity = pd.to_numeric(peaks[1], errors="coerce")
        n_peaks = int(peaks.shape[1])
        mz_min = float(np.nanmin(mz)) if len(mz) else np.nan
        mz_max = float(np.nanmax(mz)) if len(mz) else np.nan
        intensity_max = float(np.nanmax(intensity)) if len(intensity) else np.nan
    else:
        n_peaks = 0
        mz_min = np.nan
        mz_max = np.nan
        intensity_max = np.nan

    return {
        "spectrum_id": str(spectrum_id),
        "instrument": _clean(record.get("Instrument")),
        "precursor": _clean(record.get("Precursor")),
        "formula": _clean(record.get("Formula")),
        "inchikey": _clean(record.get("inchikey")),
        "inchikey14": _inchikey14(record.get("inchikey")),
        "precursor_mz": pd.to_numeric(record.get("PrecursorMZ"), errors="coerce"),
        "nce": pd.to_numeric(record.get("NCE"), errors="coerce"),
        "nce_level": _clean(record.get("NCE_level")),
        "ace": pd.to_numeric(record.get("ACE"), errors="coerce"),
        "n_peaks": n_peaks,
        "mz_min": mz_min,
        "mz_max": mz_max,
        "intensity_max": intensity_max,
    }


class _RecordingRoot(dict):
    def __init__(self, emit: Callable[[str, dict], None]) -> None:
        super().__init__()
        self._emit = emit

    def __setitem__(self, key: object, value: object) -> None:
        if isinstance(value, dict):
            self._emit(str(key), value)


class NplibMetadataUnpickler(pickle._Unpickler):
    """Pure-Python unpickler that discards top-level dictionary entries."""

    dispatch = pickle._Unpickler.dispatch.copy()

    def __init__(
        self,
        file,
        emit: Callable[[str, dict], None],
    ) -> None:
        super().__init__(file)
        self.dispatch = self.dispatch.copy()
        self.dispatch[_EMPTY_DICT_OPCODE] = type(self).load_empty_dictionary
        self._emit = emit

    def load_empty_dictionary(self) -> None:
        if not self.stack:
            self.append(_RecordingRoot(self._emit))
            return
        self.append({})


def extract_metadata(source: Path, output: Path) -> pd.DataFrame:
    rows: list[dict] = []

    def emit(spectrum_id: str, record: dict) -> None:
        rows.append(metadata_row(spectrum_id, record))

    with source.open("rb") as handle:
        NplibMetadataUnpickler(handle, emit).load()
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError(f"no spectra found in {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/external/nplib1/data_dict.pkl"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/nplib1/metadata.parquet"),
    )
    args = parser.parse_args()
    frame = extract_metadata(args.source, args.out)
    print(frame.describe(include="all").to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
