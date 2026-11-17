"""Replace the 611 MB per-pair legal index list with an 11-bit context mask.

The legal class set of a parent is, by construction in
build_c3_edit_dataset.py, the union of whole context ranges of the vocabulary.
So it is exactly reconstructible from a per-pair bitmask over the 11 contexts.
This script verifies that equality for every pair -- byte-for-byte against the
stored arrays -- and only then drops the big file.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(
    "/var/home/nguyenhuucong/ExtendStorage/PycharmProjects/CASMI-2026/artifacts/c3_edit_dataset"
)


def main() -> None:
    classes = json.loads((DATA / "classes.json").read_text())
    ranges = classes["context_ranges"]
    names = list(ranges)
    context_of_class = np.array(classes["class_context"], dtype=np.int64)
    n_classes = len(classes["classes"])

    pairs = pd.read_parquet(DATA / "pairs.parquet")
    legal_flat = np.load(DATA / "legal_idx.npy", mmap_mode="r")
    starts = pairs["legal_start"].to_numpy()
    stops = pairs["legal_stop"].to_numpy()

    range_list = [np.arange(*ranges[name], dtype=np.int32) for name in names]
    masks = np.zeros(len(pairs), dtype=np.uint16)
    expected = np.array([len(item) for item in range_list])
    mismatches = 0
    for index in range(len(pairs)):
        stored = np.asarray(legal_flat[starts[index] : stops[index]])
        if len(stored):
            counts = np.bincount(
                context_of_class[stored], minlength=len(names)
            )
        else:
            counts = np.zeros(len(names), dtype=np.int64)
        present = counts == expected
        mask = int(
            sum(1 << bit for bit in range(len(names)) if present[bit])
        )
        rebuilt = (
            np.sort(
                np.concatenate(
                    [range_list[b] for b in range(len(names)) if mask >> b & 1]
                )
            )
            if mask
            else np.empty(0, np.int32)
        )
        if len(rebuilt) != len(stored) or not np.array_equal(rebuilt, stored):
            mismatches += 1
            if mismatches < 4:
                print(
                    f"[compact] pair {index}: rebuilt {len(rebuilt)} vs "
                    f"stored {len(stored)}",
                    flush=True,
                )
        masks[index] = mask
        if index and index % 50000 == 0:
            print(f"[compact] {index}/{len(pairs)}", flush=True)

    if mismatches:
        raise AssertionError(f"{mismatches} pairs do not round-trip")

    compact = pairs.drop(columns=["legal_start", "legal_stop"]).assign(
        context_mask=masks
    )
    compact.to_parquet(DATA / "pairs_compact.parquet", index=False)
    print(
        f"[compact] all {len(pairs)} pairs round-trip exactly; "
        f"contexts used per pair: median "
        f"{float(np.median([bin(int(m)).count('1') for m in masks]))}",
        flush=True,
    )
    print("[compact] wrote pairs_compact.parquet", flush=True)


if __name__ == "__main__":
    main()
