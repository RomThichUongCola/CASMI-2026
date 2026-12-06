"""Build a compact, random-accessible store of every train spectrum.

The train-retrieval overlay needs, for a given precursor window, the spectra of
the rows inside it.  Parquet gives no row-level random access, so this pass
streams the file once and writes:

  meta.npy      per-row: precursor, mode, key14 id, instrument id, ce, offset, n
  peaks_bin.npy flat int32 bin index (0.01 Da bins, capped at 2000 Da)
  peaks_int.npy flat float32 sqrt-intensity, L2-normalised
  keys.json     key14 string per id, plus the instrument/mode vocabularies

Peaks are capped at 40 by intensity, exactly as the overlay does.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
BIN_WIDTH = 0.01
MAX_MZ = 2000.0
CAP = 40


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "data/raw/train.parquet")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "artifacts/c3_trainret_store"
    )
    parser.add_argument("--batch-rows", type=int, default=32768)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    parquet = pq.ParquetFile(args.train)
    total = parquet.metadata.num_rows
    print(f"[store] rows {total} row_groups {parquet.num_row_groups}", flush=True)

    precursors: list[np.ndarray] = []
    modes: list[np.ndarray] = []
    key_ids: list[np.ndarray] = []
    instruments: list[np.ndarray] = []
    energies: list[np.ndarray] = []
    counts: list[np.ndarray] = []
    peaks_bin = np.zeros(total * CAP, dtype=np.int32)
    peaks_int = np.zeros(total * CAP, dtype=np.float32)
    peak_position = 0

    key_to_id: dict[str, int] = {}
    instrument_to_id: dict[str, int] = {"": 0}
    mode_to_id: dict[str, int] = {"": 0}

    columns = [
        "precursor_mz",
        "ionization_mode",
        "instrument_type",
        "inchikey14",
        "collision_energy_ev",
        "ms2_mzs",
        "ms2_normalized_intensities",
    ]
    row_offset = 0
    for batch_index, batch in enumerate(
        parquet.iter_batches(batch_size=args.batch_rows, columns=columns)
    ):
        data = batch.to_pydict()
        n = len(data["precursor_mz"])
        prec = np.zeros(n, dtype=np.float32)
        mode = np.zeros(n, dtype=np.int16)
        key = np.zeros(n, dtype=np.int32)
        inst = np.zeros(n, dtype=np.int16)
        energy = np.full(n, np.nan, dtype=np.float32)
        count = np.zeros(n, dtype=np.int16)
        bins_chunk: list[np.ndarray] = []
        ints_chunk: list[np.ndarray] = []
        for j in range(n):
            precursor = data["precursor_mz"][j]
            if precursor is not None and np.isfinite(precursor) and precursor > 0:
                prec[j] = precursor
            mode_name = str(data["ionization_mode"][j] or "")
            mode_id = mode_to_id.get(mode_name)
            if mode_id is None:
                mode_id = len(mode_to_id)
                mode_to_id[mode_name] = mode_id
            mode[j] = mode_id
            key_name = str(data["inchikey14"][j] or "")
            key_id = key_to_id.get(key_name)
            if key_id is None:
                key_id = len(key_to_id)
                key_to_id[key_name] = key_id
            key[j] = key_id
            inst_name = str(data["instrument_type"][j] or "")
            inst_id = instrument_to_id.get(inst_name)
            if inst_id is None:
                inst_id = len(instrument_to_id)
                instrument_to_id[inst_name] = inst_id
            inst[j] = inst_id
            ce = data["collision_energy_ev"][j]
            if ce:
                values = [float(x) for x in ce if x is not None]
                if values:
                    energy[j] = float(sum(values) / len(values))
            mz = data["ms2_mzs"][j]
            it = data["ms2_normalized_intensities"][j]
            if not mz or not it:
                continue
            a_mz = np.asarray(mz, dtype=np.float64)
            a_it = np.asarray(it, dtype=np.float64)
            keep = (
                np.isfinite(a_mz)
                & np.isfinite(a_it)
                & (a_it > 0)
                & (a_mz > 0)
                & (a_mz <= MAX_MZ)
            )
            if keep.sum() < 3:
                continue
            a_mz, a_it = a_mz[keep], a_it[keep]
            if len(a_mz) > CAP:
                top = np.argpartition(-a_it, CAP)[:CAP]
                a_mz, a_it = a_mz[top], a_it[top]
            idx = (a_mz / BIN_WIDTH).astype(np.int64)
            order = np.argsort(idx, kind="stable")
            idx, a_it = idx[order], a_it[order]
            first = np.empty(idx.size, dtype=bool)
            first[0] = True
            np.not_equal(idx[1:], idx[:-1], out=first[1:])
            group = np.cumsum(first) - 1
            best = np.zeros(group[-1] + 1, dtype=np.float64)
            np.maximum.at(best, group, a_it)
            idx = idx[first]
            values = np.sqrt(best)
            norm = float(np.linalg.norm(values))
            if norm <= 0:
                continue
            bins_chunk.append(idx.astype(np.int32))
            ints_chunk.append((values / norm).astype(np.float32))
            count[j] = len(idx)
        precursors.append(prec)
        modes.append(mode)
        key_ids.append(key)
        instruments.append(inst)
        energies.append(energy)
        counts.append(count)
        for chunk_bins, chunk_ints in zip(bins_chunk, ints_chunk):
            stop = peak_position + len(chunk_bins)
            if stop > len(peaks_bin):
                raise AssertionError("peak buffer overflow")
            peaks_bin[peak_position:stop] = chunk_bins
            peaks_int[peak_position:stop] = chunk_ints
            peak_position = stop
        row_offset += n
        if batch_index % 10 == 0:
            print(
                f"[store] {row_offset}/{total} rows, keys {len(key_to_id)} "
                f"({time.time() - started:.0f}s)",
                flush=True,
            )

    precursor = np.concatenate(precursors)
    mode = np.concatenate(modes)
    key = np.concatenate(key_ids)
    instrument = np.concatenate(instruments)
    energy = np.concatenate(energies)
    count = np.concatenate(counts)
    peaks_bin = peaks_bin[:peak_position]
    peaks_int = peaks_int[:peak_position]
    offsets = np.zeros(len(count) + 1, dtype=np.int64)
    np.cumsum(count.astype(np.int64), out=offsets[1:])
    if offsets[-1] != len(peaks_bin):
        raise AssertionError(
            f"peak offsets {offsets[-1]} != stored peaks {len(peaks_bin)}"
        )

    np.save(out / "precursor.npy", precursor)
    np.save(out / "mode.npy", mode)
    np.save(out / "key.npy", key)
    np.save(out / "instrument.npy", instrument)
    np.save(out / "energy.npy", energy)
    np.save(out / "offsets.npy", offsets)
    np.save(out / "peaks_bin.npy", peaks_bin)
    np.save(out / "peaks_int.npy", peaks_int)
    (out / "vocabulary.json").write_text(
        json.dumps(
            {"instruments": list(instrument_to_id), "modes": list(mode_to_id)}
        )
    )
    id_to_key = {value: name for name, value in key_to_id.items()}
    with (out / "key_ids.json").open("w") as handle:
        json.dump(id_to_key, handle)

    summary = {
        "rows": int(len(count)),
        "rows_with_peaks": int((count > 0).sum()),
        "distinct_key14": len(key_to_id),
        "distinct_instruments": len(instrument_to_id),
        "distinct_modes": len(mode_to_id),
        "peaks_total": int(len(peaks_bin)),
        "peak_cap": CAP,
        "bin_width": BIN_WIDTH,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    (out / "meta.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
