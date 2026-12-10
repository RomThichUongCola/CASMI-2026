"""Assemble the Class-3 edit-head training set.

Inputs (all produced by scripts/build_c3_edit_labels.py or the runtime pack):
  artifacts/c3_edit_labels/{labels,pairs}.parquet
  kaggle/c3-runtime-expanded-v1/assets/gallery.parquet      key -> smiles
  kaggle/c3-runtime-expanded-v1/assets/gallery_adapted.npy  row embeddings
  artifacts/timstof_union_fragment_vocabulary_top200.json   the class space

Outputs (artifacts/c3_edit_dataset/):
  classes.json        ordered (context, substituent) class list, 1982 cells
  emb.npz             key -> mean L2-normalised embedding, float16
  pairs.parquet       query_idx, parent_idx, parent_rank, parent_score,
                      n_labels, pos_class_idx (list), legal_offsets/legal_idx
  meta.json           counts and the leak audit

Every structural signal here is computed from the gallery, which excludes all
29.4k query keys by construction in build_c3_edit_labels.py.  This script
re-checks that and refuses to write if a query key appears among the parents.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from casmi.fragment_edit import FragmentVocabulary, single_cut_splits  # noqa: E402

from build_c3_edit_labels import (  # noqa: E402
    l2_normalize,
    load_gallery_rows,
    norm_fragment,
)


def build_class_index(vocabulary: FragmentVocabulary):
    """Stable ordering of the 1982 (context, substituent) cells."""
    classes: list[dict] = []
    context_ranges: dict[str, list[int]] = {}
    for context in vocabulary.contexts:
        context_ranges[context] = [len(classes), 0]
        for item in vocabulary.contexts[context]:
            classes.append(
                {
                    "context": context,
                    "substituent": item.smiles,
                    "key": norm_fragment(item.smiles),
                    "support": int(item.support),
                }
            )
        context_ranges[context][1] = len(classes)
    return classes, context_ranges


def mean_embeddings(
    npy_path: Path,
    frame: pd.DataFrame,
    needed_keys: set[str],
    *,
    block: int = 20_000,
):
    """(keys, float16 matrix) of per-key mean L2-normalised embeddings."""
    keys_all = frame["key"].astype(str).to_numpy()
    rows = np.flatnonzero(np.isin(keys_all, list(needed_keys)))
    if not len(rows):
        raise ValueError("no rows for the requested keys")
    unique_keys, group_ids = np.unique(keys_all[rows], return_inverse=True)
    array = np.load(npy_path, mmap_mode="r")
    acc = np.zeros((len(unique_keys), array.shape[1]), dtype=np.float32)
    for start in range(0, len(rows), block):
        stop = min(start + block, len(rows))
        values = np.asarray(array[rows[start:stop]], dtype=np.float32)
        np.add.at(acc, group_ids[start:stop], l2_normalize(values))
    counts = np.bincount(group_ids, minlength=len(unique_keys)).astype(np.float32)
    counts[counts <= 0] = 1.0
    return unique_keys, l2_normalize(acc / counts[:, None]).astype(np.float16)


def parent_legal_classes(
    smiles: str,
    context_ranges: dict[str, list[int]],
) -> np.ndarray:
    """Class indices the channel can actually emit from this parent."""
    present = {split.context for split in single_cut_splits(str(smiles))}
    pieces = [
        np.arange(*context_ranges[context], dtype=np.int32)
        for context in present
        if context in context_ranges
    ]
    if not pieces:
        return np.empty(0, dtype=np.int32)
    return np.sort(np.concatenate(pieces))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--labels-dir", type=Path, default=ROOT / "artifacts/c3_edit_labels"
    )
    parser.add_argument(
        "--gallery",
        type=Path,
        default=ROOT / "kaggle/c3-runtime-expanded-v1/assets/gallery.parquet",
    )
    parser.add_argument(
        "--gallery-embeddings",
        type=Path,
        default=ROOT / "kaggle/c3-runtime-expanded-v1/assets/gallery_adapted.npy",
    )
    parser.add_argument(
        "--vocabulary",
        type=Path,
        default=ROOT / "artifacts/timstof_union_fragment_vocabulary_top200.json",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/c3_edit_dataset")
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    with Path(args.vocabulary).open() as handle:
        vocabulary = FragmentVocabulary.from_dict(json.load(handle))
    classes, context_ranges = build_class_index(vocabulary)
    contexts = list(context_ranges)
    context_of_class = [contexts.index(item["context"]) for item in classes]
    (out_dir / "classes.json").write_text(
        json.dumps(
            {
                "classes": classes,
                "context_ranges": context_ranges,
                "context_names": contexts,
                "class_context": context_of_class,
            }
        )
    )
    print(f"[dataset] classes: {len(classes)}", flush=True)

    pairs = pd.read_parquet(Path(args.labels_dir) / "pairs.parquet")
    labels = pd.read_parquet(Path(args.labels_dir) / "labels.parquet")
    pairs["key"] = pairs["key"].astype(str)
    pairs["parent_key"] = pairs["parent_key"].astype(str)
    print(
        f"[dataset] pairs: {len(pairs)} queries: {pairs.key.nunique()} "
        f"parents: {pairs.parent_key.nunique()}",
        flush=True,
    )

    class_index = {
        (item["context"], item["substituent"]): index
        for index, item in enumerate(classes)
    }
    missing = 0
    positives: dict[tuple[str, str], list[int]] = {}
    for row in labels.itertuples(index=False):
        index = class_index.get((row.context, row.to_substituent))
        if index is None:
            missing += 1
            continue
        positives.setdefault((row.key, row.parent_key), []).append(index)
    print(
        f"[dataset] labelled pairs: {len(positives)} unknown class ids: {missing}",
        flush=True,
    )

    frame = pd.read_parquet(args.gallery, columns=["key", "smiles", "instrument"])
    frame["key"] = frame["key"].astype(str)
    query_keys = [str(key) for key in pd.unique(pairs["key"])]
    parent_keys = [str(key) for key in pd.unique(pairs["parent_key"])]
    needed = set(query_keys) | set(parent_keys)
    if set(query_keys) & set(parent_keys):
        raise AssertionError("a query key is also used as a parent")
    keys, vectors = mean_embeddings(args.gallery_embeddings, frame, needed)
    if len(keys) != len(needed):
        print(
            f"[dataset] WARNING {len(needed) - len(keys)} keys have no spectrum",
            flush=True,
        )
    np.save(out_dir / "vectors.npy", vectors)
    pd.DataFrame({"key": keys.astype(str)}).to_parquet(
        out_dir / "keys.parquet", index=False
    )
    position = {str(key): index for index, key in enumerate(keys)}
    print(f"[dataset] embeddings: {len(keys)} x {vectors.shape[1]}", flush=True)

    smiles_by_key = frame.drop_duplicates("key").set_index("key")["smiles"].to_dict()

    unique_parents = list(dict.fromkeys(parent_keys))
    legal_cache: dict[str, np.ndarray] = {}
    workers = max(1, int(args.workers))

    def compute(smiles: str) -> np.ndarray:
        return parent_legal_classes(smiles, context_ranges)

    todo = [key for key in unique_parents if smiles_by_key.get(key) is not None]
    print(
        f"[dataset] legal-class sets for {len(todo)} parents ({workers} workers)",
        flush=True,
    )
    if workers > 1:
        import multiprocessing
        from functools import partial

        with multiprocessing.get_context("fork").Pool(workers) as handle:
            results = handle.map(
                partial(_legal_worker, context_ranges),
                [smiles_by_key[key] for key in todo],
                chunksize=200,
            )
        for key, value in zip(todo, results):
            legal_cache[key] = value
    else:
        for step, key in enumerate(todo, start=1):
            legal_cache[key] = compute(smiles_by_key[key])
            if step % 5000 == 0:
                print(f"[dataset] legal {step}/{len(todo)}", flush=True)

    records = []
    offsets = [0]
    legal_values: list[np.ndarray] = []
    dropped = 0
    for row in pairs.itertuples(index=False):
        if row.key not in position or row.parent_key not in position:
            dropped += 1
            continue
        legal = legal_cache.get(row.parent_key)
        if legal is None or not len(legal):
            dropped += 1
            continue
        positive = positives.get((row.key, row.parent_key), [])
        if positive and not np.isin(positive, legal).all():
            raise AssertionError("a positive class is not legal for its parent")
        records.append(
            {
                "query_idx": position[row.key],
                "parent_idx": position[row.parent_key],
                "parent_rank": int(row.parent_rank),
                "parent_score": float(row.parent_score),
                "n_labels": int(row.n_labels),
                "pos_class_idx": list(map(int, positive)),
            }
        )
        legal_values.append(legal)
        offsets.append(offsets[-1] + len(legal))

    table = pd.DataFrame(records)
    table["legal_start"] = offsets[:-1]
    table["legal_stop"] = offsets[1:]
    table.to_parquet(out_dir / "pairs.parquet", index=False)
    np.save(
        out_dir / "legal_idx.npy",
        np.concatenate(legal_values) if legal_values else np.empty(0, np.int32),
    )

    meta = {
        "n_classes": len(classes),
        "n_keys": int(len(keys)),
        "n_pairs": int(len(table)),
        "n_positive_pairs": int(table["n_labels"].gt(0).sum()),
        "n_queries": int(table["query_idx"].nunique()),
        "n_parents": int(table["parent_idx"].nunique()),
        "legal_per_pair": {
            "mean": float((table["legal_stop"] - table["legal_start"]).mean()),
            "median": float(np.median(table["legal_stop"] - table["legal_start"])),
            "p90": float(np.percentile(table["legal_stop"] - table["legal_start"], 90)),
        },
        "dropped_pairs": int(dropped),
        "unknown_class_ids": int(missing),
        "query_parent_overlap": 0,
        "elapsed_seconds": round(time.time() - started, 1),
        "labels_dir": str(args.labels_dir),
        "vocabulary": str(args.vocabulary),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def _legal_worker(context_ranges, smiles):
    return parent_legal_classes(smiles, context_ranges)


if __name__ == "__main__":
    main()
