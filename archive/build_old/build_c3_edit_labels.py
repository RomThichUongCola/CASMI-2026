"""Build (attachment context, substituent) edit labels for the Class-3 model.

For every training query: retrieve DreaMS-adapter parents from a key-disjoint
gallery, then ask whether the truth is reachable by exactly ONE MMPA
substitution of a retrieved parent, restricted to the mined
(context -> substituent) vocabulary.  Writes a per-query label table plus the
label-density statistics that gate the model work.

Two modes:
  --verify-report <artifact.json>   replay the stored parents of a measured
                                    run and compare against its stored hits.
  (default)                         retrieve parents and build labels.

The parent-label test does not generate candidates.  Truth and parent are both
MMPA-split once; a label exists when they share a one-cut core and the truth's
substituent at that core is in the vocabulary for the core's attachment
context.  Every label is then rebuilt with molzip and checked against the truth
InChIKey14, so a silent split mismatch cannot pass as a label.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from bisect import bisect_left
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from casmi.analog import (  # noqa: E402
    build_spectrum_lookup,
    rerank_parent_candidates,
)
from casmi.fragment_edit import (  # noqa: E402
    FragmentVocabulary,
    single_cut_splits,
)
from eval_timstof_analog_editing import _key14  # noqa: E402


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------


def l2_normalize(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    norms[norms <= 1e-12] = 1.0
    return values / norms


@lru_cache(maxsize=600_000)
def exact_mass(smiles: str) -> float | None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors

    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        return None
    try:
        return float(Descriptors.ExactMolWt(molecule))
    except Exception:
        return None


_DUMMY_PATTERN = re.compile(r"\[\*:\d+\]")


def norm_fragment(smiles: str) -> str:
    """Drop the MMPA dummy map number so cut sites compare by graph only."""
    return _DUMMY_PATTERN.sub("[*]", str(smiles))


def _force_single_dummy_map(molecule) -> bool:
    dummies = [a for a in molecule.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 1:
        return False
    dummies[0].SetAtomMapNum(1)
    dummies[0].SetIsotope(0)
    return True


def zip_smiles(core: str, substituent: str) -> str | None:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    core_mol = Chem.MolFromSmiles(str(core))
    sub_mol = Chem.MolFromSmiles(str(substituent))
    if core_mol is None or sub_mol is None:
        return None
    if not (_force_single_dummy_map(core_mol) and _force_single_dummy_map(sub_mol)):
        return None
    try:
        product = Chem.molzip(Chem.Mol(core_mol), sub_mol)
        Chem.SanitizeMol(product)
        return Chem.MolToSmiles(product, canonical=True)
    except Exception:
        return None


@lru_cache(maxsize=400_000)
def core_map(smiles: str):
    """One-cut core -> (attachment context, tuple of substituents)."""
    grouped: dict[str, list] = {}
    for split in single_cut_splits(str(smiles)):
        entry = grouped.setdefault(
            norm_fragment(split.core), [split.core, split.context, []]
        )
        substituent = norm_fragment(split.substituent)
        if substituent not in entry[2]:
            entry[2].append(substituent)
    return {
        core: (raw_core, context, tuple(substituents))
        for core, (raw_core, context, substituents) in grouped.items()
    }


def vocabulary_maps(vocabulary: FragmentVocabulary):
    """context -> {substituent: support}, and context -> sorted support ranks."""
    lookup = {}
    ranked = {}
    for context, items in vocabulary.contexts.items():
        lookup[context] = {
            norm_fragment(item.smiles): (item.smiles, int(item.support))
            for item in items
        }
        pairs = sorted(((-item.support, item.smiles) for item in items))
        ranked[context] = (pairs, [pair[0] for pair in pairs])
    return lookup, ranked


def support_rank_ahead(ranked, context, support, substituent) -> int:
    """Candidates ranked before this class by (-support, smiles), per split."""
    pairs, keys = ranked.get(context, ((), []))
    if not pairs:
        return 0
    target = (-int(support), str(substituent))
    return bisect_left(pairs, target)


# --------------------------------------------------------------------------
# data loading
# --------------------------------------------------------------------------


def load_vocabulary(path: Path) -> FragmentVocabulary:
    with Path(path).open() as handle:
        return FragmentVocabulary.from_dict(json.load(handle))


def load_gallery_rows(frame: pd.DataFrame, instrument: str | None):
    """Per-key table of gallery rows and the row positions behind each key."""
    keys = frame["key"].astype(str).to_numpy()
    if instrument is None:
        mask = np.ones(len(frame), dtype=bool)
    else:
        mask = (
            frame["instrument"]
            .astype(str)
            .str.contains(str(instrument), case=False, na=False)
            .to_numpy()
        )
    rows = np.flatnonzero(mask)
    unique_keys, group_ids = np.unique(keys[rows], return_inverse=True)
    first_index = np.full(len(unique_keys), -1, dtype=np.int64)
    first_index[group_ids[::-1]] = np.arange(len(rows))[::-1]
    if np.any(first_index < 0):
        raise AssertionError("a gallery key has no first row")
    return keys, rows, unique_keys, group_ids, first_index


def grouped_embeddings(
    npy_path: Path,
    rows: np.ndarray,
    group_ids: np.ndarray,
    n_groups: int,
    block: int = 20_000,
) -> np.ndarray:
    """Mean of L2-normalised row embeddings per group (one row per structure)."""
    array = np.load(npy_path, mmap_mode="r")
    if array.ndim != 2:
        raise ValueError("embedding file must be 2-D")
    acc = np.zeros((n_groups, array.shape[1]), dtype=np.float32)
    for start in range(0, len(rows), block):
        stop = min(start + block, len(rows))
        values = np.asarray(array[rows[start:stop]], dtype=np.float32)
        np.add.at(acc, group_ids[start:stop], l2_normalize(values))
    counts = np.bincount(group_ids, minlength=n_groups).astype(np.float32)
    counts[counts <= 0] = 1.0
    return l2_normalize(acc / counts[:, None])


# --------------------------------------------------------------------------
# label test
# --------------------------------------------------------------------------


def find_labels(truth_cores, parent_cores, vocab_lookup, ranked):
    """Classes (context, substituent) that turn this parent into the truth."""
    labels: dict[tuple[str, str], dict] = {}
    # derive_fragment_candidates emits one block of candidates per parent cut,
    # so the ranked list a class competes in is that of every cut sharing the
    # context.  Counting them keeps the top-100 cap honest.
    cuts_per_context: dict[str, int] = {}
    for (_core, context, _substs) in parent_cores.values():
        cuts_per_context[context] = cuts_per_context.get(context, 0) + 1
    for core, (raw_core, parent_context, parent_substs) in (
        parent_cores.items()
    ):
        truth_entry = truth_cores.get(core)
        if truth_entry is None:
            continue
        _tcore, _tcontext, truth_substs = truth_entry
        context = parent_context
        vocabulary = vocab_lookup.get(context)
        if not vocabulary:
            continue
        for substituent in truth_substs:
            entry = vocabulary.get(substituent)
            if entry is None:
                continue
            raw_substituent, support = entry
            for parent_substituent in parent_substs:
                if parent_substituent == substituent:
                    continue
                key = (context, raw_substituent)
                candidate = {
                    "context": context,
                    "to_substituent": raw_substituent,
                    "from_substituent": parent_substituent,
                    "support": support,
                    "core": raw_core,
                    "ahead": cuts_per_context.get(context, 1)
                    * support_rank_ahead(
                        ranked, context, support, substituent
                    ),
                }
                previous = labels.get(key)
                if previous is None or candidate["ahead"] < previous["ahead"]:
                    labels[key] = candidate
    return labels


def label_one_query(
    truth_smiles: str,
    truth_key: str,
    parent_keys: list[str],
    parent_smiles: list[str],
    parent_scores: list[float],
    vocab_lookup,
    ranked,
    check_products: bool = True,
):
    truth_cores = core_map(truth_smiles)
    found = []
    mismatches = 0
    for rank, (parent_key, parent_smiles_value, score) in enumerate(
        zip(parent_keys, parent_smiles, parent_scores)
    ):
        if _key14(parent_smiles_value) == truth_key:
            raise AssertionError("truth leaked into parent retrieval")
        labels = find_labels(
            truth_cores, core_map(parent_smiles_value), vocab_lookup, ranked
        )
        for (context, substituent), payload in labels.items():
            if check_products:
                product = zip_smiles(
                    payload["core"], payload["to_substituent"]
                )
                if product is None or _key14(product) != truth_key:
                    mismatches += 1
                    continue
            found.append(
                {
                    "parent_key": parent_key,
                    "parent_rank": rank + 1,
                    "parent_score": float(score),
                    "context": context,
                    "to_substituent": substituent,
                    "from_substituent": payload["from_substituent"],
                    "support": payload["support"],
                    "support_rank": payload["ahead"] + 1,
                    "capped100": (payload["ahead"] + 1) <= 100,
                }
            )
    return found, mismatches, len(truth_cores)


# --------------------------------------------------------------------------
# retrieval
# --------------------------------------------------------------------------


def retrieve_parents(
    query_vectors: np.ndarray,
    corpus_vectors: np.ndarray,
    *,
    k: int,
    chunk: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    corpus = l2_normalize(np.asarray(corpus_vectors, dtype=np.float32))
    scores = np.empty((len(query_vectors), k), dtype=np.float32)
    indices = np.empty((len(query_vectors), k), dtype=np.int32)
    for start in range(0, len(query_vectors), chunk):
        stop = min(start + chunk, len(query_vectors))
        block = l2_normalize(
            np.asarray(query_vectors[start:stop], dtype=np.float32)
        )
        sims = block @ corpus.T
        kk = min(k, sims.shape[1])
        part = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
        part_scores = np.take_along_axis(sims, part, axis=1)
        order = np.argsort(-part_scores, axis=1, kind="stable")
        scores[start:stop] = np.take_along_axis(part_scores, order, axis=1)
        indices[start:stop] = np.take_along_axis(part, order, axis=1)
    return scores, indices



# --------------------------------------------------------------------------
# per-query worker (fork-friendly: state set in the parent before Pool)
# --------------------------------------------------------------------------

_WORKER: dict = {}


def process_range(start: int, stop: int) -> tuple[list, list, list, int]:
    """Label every query in [start, stop) using the inherited worker state."""
    state = _WORKER
    queries = state["queries"]
    usable = state["usable"]
    labels_out: list[dict] = []
    rows_out: list[dict] = []
    pairs_out: list[dict] = []
    mismatches = 0
    for position in range(start, stop):
        query_key = usable[position]
        row = queries.iloc[state["query_row_index"][query_key]]
        truth_smiles = str(row["smiles"])
        truth_key = _key14(truth_smiles)
        if truth_key is None:
            continue
        indices = state["pool_indices"][position]
        scores = state["pool_scores"][position]
        if state["rerank"]:
            indices, scores = rerank_parent_candidates(
                indices,
                scores,
                state["spectrum_lookup"].get(query_key, ()),
                state["corpus_key_list"],
                state["spectrum_lookup"],
                top_k=state["parents"],
                spectral_weight=state["spectral_weight"],
            )
        else:
            indices = indices[: state["parents"]]
            scores = scores[: state["parents"]]
        parent_keys = [
            state["corpus_key_list"][int(index)] for index in indices
        ]
        parent_smiles = [str(state["smiles_by_key"][key]) for key in parent_keys]
        labels, bad, n_truth_cores = label_one_query(
            truth_smiles,
            truth_key,
            parent_keys,
            parent_smiles,
            [float(score) for score in scores],
            state["vocab_lookup"],
            state["ranked"],
            check_products=state["check_products"],
        )
        mismatches += bad
        by_parent: dict[str, list] = {}
        for label in labels:
            label.update({"key": query_key, "truth_key": truth_key})
            labels_out.append(label)
            by_parent.setdefault(label["parent_key"], []).append(
                (label["context"], label["to_substituent"])
            )
        for parent_rank, (parent_key, parent_score) in enumerate(
            zip(parent_keys, scores), start=1
        ):
            pairs_out.append(
                {
                    "key": query_key,
                    "truth_key": truth_key,
                    "parent_key": parent_key,
                    "parent_rank": parent_rank,
                    "parent_score": float(parent_score),
                    "n_labels": len(by_parent.get(parent_key, ())),
                }
            )
        rows_out.append(
            {
                "key": query_key,
                "truth_key": truth_key,
                "n_labels": len(labels),
                "n_positive_parents": len(
                    {label["parent_key"] for label in labels}
                ),
                "best_parent_rank": min(
                    (label["parent_rank"] for label in labels), default=None
                ),
                "capped100": any(label["capped100"] for label in labels),
                "n_truth_cores": n_truth_cores,
                "top_parent_score": float(scores[0]) if len(scores) else None,
            }
        )
    return labels_out, rows_out, pairs_out, mismatches


# --------------------------------------------------------------------------
# modes
# --------------------------------------------------------------------------


def run_verify(args) -> dict:
    """Replay the stored parents of a measured run and compare its hits."""
    report = json.loads(Path(args.verify_report).read_text())
    rows = report["rows"]
    gallery = pd.read_parquet(
        args.gallery, columns=["key", "smiles", "instrument"]
    )
    gallery["key"] = gallery["key"].astype(str)
    smiles_by_key = dict(zip(gallery["key"], gallery["smiles"]))
    vocabulary = load_vocabulary(args.vocabulary)
    vocab_lookup, ranked = vocabulary_maps(vocabulary)

    queries = pd.read_parquet(args.queries, columns=["key", "smiles"])
    queries["key"] = queries["key"].astype(str)
    truth_by_key = dict(zip(queries["key"], queries["smiles"]))

    agree = disagree = missing = skipped = 0
    detail = []
    for row in rows:
        query_key = str(row["key"])
        truth_smiles = truth_by_key.get(query_key)
        # metric_key is already a tautomer-standardised InChIKey14
        truth_key = str(row.get("metric_key") or query_key)
        if truth_smiles is None or truth_key is None:
            missing += 1
            continue
        parents = [str(key) for key in row["parent_keys"]]
        parent_smiles = [smiles_by_key.get(key) for key in parents]
        if any(value is None for value in parent_smiles):
            skipped += 1
            continue
        labels, mismatches, n_cores = label_one_query(
            truth_smiles,
            truth_key,
            parents,
            parent_smiles,
            [float(score) for score in row["parent_scores"]],
            vocab_lookup,
            ranked,
        )
        predicted = bool(labels)
        stored = bool(row.get("target_generated"))
        if predicted == stored:
            agree += 1
        else:
            disagree += 1
            detail.append(
                {
                    "key": query_key,
                    "predicted": predicted,
                    "stored": stored,
                    "stored_rank": row.get("generated_rank"),
                    "labels": labels[:4],
                    "parent_ranks": sorted({l["parent_rank"] for l in labels}),
                    "n_truth_cores": n_cores,
                }
            )
        if mismatches:
            detail.append({"key": query_key, "zip_mismatches": mismatches})
    total = agree + disagree
    return {
        "mode": "verify",
        "report": str(args.verify_report),
        "n_rows": len(rows),
        "n_missing_truth": missing,
        "n_skipped_parent": skipped,
        "n_compared": total,
        "agree": agree,
        "disagree": disagree,
        "agreement": (agree / total) if total else None,
        "stored_positive_rate": (
            sum(1 for row in rows if row.get("target_generated")) / len(rows)
        ),
        "detail": detail[:40],
    }


def run_labels(args) -> dict:
    started = time.time()
    vocabulary = load_vocabulary(args.vocabulary)
    vocab_lookup, ranked = vocabulary_maps(vocabulary)

    queries = pd.read_parquet(args.queries)
    queries["key"] = queries["key"].astype(str)
    if args.query_seed is not None:
        # Deterministic random sample; never the alphabetically first keys.
        queries = queries.sample(
            frac=1.0, random_state=args.query_seed
        ).reset_index(drop=True)
    if args.exclude_from:
        excluded: set[str] = set()
        for path in args.exclude_from:
            report = json.loads(Path(path).read_text())
            excluded.update(str(key) for key in report.get("query_keys", ()))
        before = len(queries)
        queries = queries.loc[
            ~queries["key"].isin(excluded)
        ].reset_index(drop=True)
        print(
            f"[labels] excluded {before - len(queries)} evaluation query keys "
            f"from {len(args.exclude_from)} reports",
            flush=True,
        )
    if args.limit:
        queries = queries.head(args.limit).reset_index(drop=True)
    query_keys = queries["key"].tolist()
    query_key_set = set(query_keys)
    print(f"[labels] queries: {len(queries)}", flush=True)

    gallery_frame = pd.read_parquet(
        args.gallery,
        columns=["key", "smiles", "neutral_mass", "instrument"],
    )
    instrument = (
        None
        if str(args.gallery_instrument).lower() == "all"
        else args.gallery_instrument
    )
    keys_all, rows, unique_keys, group_ids, first_index = load_gallery_rows(
        gallery_frame, instrument
    )
    print(
        f"[labels] gallery rows: {len(rows)} keys: {len(unique_keys)}",
        flush=True,
    )

    vectors = grouped_embeddings(
        args.gallery_embeddings, rows, group_ids, len(unique_keys)
    )
    key_to_group = {key: index for index, key in enumerate(unique_keys)}

    # query vectors: same per-key mean as the gallery, cosine with the corpus
    missing_embedding = [key for key in query_keys if key not in key_to_group]
    usable = [key for key in query_keys if key in key_to_group]
    corpus_mask = np.array(
        [key not in query_key_set for key in unique_keys], dtype=bool
    )
    corpus_keys = unique_keys[corpus_mask]
    corpus_vectors = vectors[corpus_mask]
    query_vectors = vectors[[key_to_group[key] for key in usable]]
    print(
        f"[labels] usable queries: {len(usable)} "
        f"missing embedding: {len(missing_embedding)} "
        f"corpus: {len(corpus_keys)}",
        flush=True,
    )

    pool = args.parent_pool if args.rerank else args.parents
    pool_scores, pool_indices = retrieve_parents(
        query_vectors, corpus_vectors, k=pool, chunk=args.chunk
    )

    spectrum_lookup = {}
    if args.rerank:
        spectra = pd.read_parquet(
            args.gallery, columns=["key", "instrument", "mz", "intensity"]
        )
        spectra["key"] = spectra["key"].astype(str)
        if instrument is not None:
            spectra = spectra.loc[
                spectra["instrument"]
                .astype(str)
                .str.contains(str(instrument), case=False, na=False)
            ]
        spectrum_lookup = build_spectrum_lookup(
            spectra,
            key_column="key",
            mz_column="mz",
            intensity_column="intensity",
            max_spectra=args.spectral_max_spectra,
        )
        print(
            f"[labels] spectrum lookup: {len(spectrum_lookup)} keys",
            flush=True,
        )
        del spectra

    row_smiles = gallery_frame["smiles"].to_numpy()[rows]
    smiles_by_key = dict(zip(unique_keys, row_smiles[first_index]))
    corpus_key_list = [str(key) for key in corpus_keys]
    query_row_index = {key: index for index, key in enumerate(query_keys)}

    _WORKER.clear()
    _WORKER.update(
        {
            "queries": queries,
            "usable": usable,
            "query_row_index": query_row_index,
            "pool_indices": pool_indices,
            "pool_scores": pool_scores,
            "corpus_key_list": corpus_key_list,
            "smiles_by_key": smiles_by_key,
            "vocab_lookup": vocab_lookup,
            "ranked": ranked,
            "spectrum_lookup": spectrum_lookup,
            "rerank": bool(args.rerank),
            "parents": args.parents,
            "spectral_weight": args.spectral_weight,
            "check_products": not args.skip_product_check,
        }
    )
    mass_ppm: list[float] = []
    for query_key in usable:
        row = queries.iloc[query_row_index[query_key]]
        target_mass = float(row["neutral_mass"])
        truth_mass = exact_mass(str(row["smiles"]))
        if truth_mass is not None and target_mass > 0:
            mass_ppm.append(1e6 * (truth_mass - target_mass) / target_mass)

    # the embedding matrices are not needed past retrieval; dropping them
    # keeps the forked workers' copy-on-write footprint small
    del vectors, query_vectors, corpus_vectors
    import gc

    gc.collect()

    workers = max(1, int(args.workers))
    chunks = [
        (start, min(start + args.worker_chunk, len(usable)))
        for start in range(0, len(usable), args.worker_chunk)
    ]
    label_rows: list[dict] = []
    per_query: list[dict] = []
    pair_rows: list[dict] = []
    total_mismatch = 0
    if workers == 1:
        for start, stop in chunks:
            labels_out, rows_out, pairs_out, bad = process_range(start, stop)
            label_rows.extend(labels_out)
            per_query.extend(rows_out)
            pair_rows.extend(pairs_out)
            total_mismatch += bad
            print(
                f"[labels] {stop}/{len(usable)} ({time.time() - started:.0f}s)",
                flush=True,
            )
    else:
        import multiprocessing

        with multiprocessing.get_context("fork").Pool(workers) as pool_handle:
            for step, (labels_out, rows_out, pairs_out, bad) in enumerate(
                pool_handle.starmap(process_range, chunks), start=1
            ):
                label_rows.extend(labels_out)
                per_query.extend(rows_out)
                pair_rows.extend(pairs_out)
                total_mismatch += bad
                print(
                    f"[labels] chunk {step}/{len(chunks)} "
                    f"({time.time() - started:.0f}s)",
                    flush=True,
                )

    label_frame = pd.DataFrame(label_rows)
    query_frame = pd.DataFrame(per_query)
    stats = summarize(
        query_frame,
        label_frame,
        vocabulary,
        mass_ppm,
        total_mismatch,
        elapsed=time.time() - started,
        config={
            "queries": str(args.queries),
            "gallery": str(args.gallery),
            "gallery_embeddings": str(args.gallery_embeddings),
            "vocabulary": str(args.vocabulary),
            "gallery_instrument": str(args.gallery_instrument),
            "rerank": bool(args.rerank),
            "parents": args.parents,
            "parent_pool": pool,
            "spectral_weight": args.spectral_weight,
            "limit": args.limit,
            "query_seed": args.query_seed,
            "n_corpus": int(len(corpus_keys)),
            "n_usable_queries": len(usable),
        },
    )
    return {
        "stats": stats,
        "labels": label_frame,
        "queries": query_frame,
        "pairs": pd.DataFrame(pair_rows),
        "missing_embedding": missing_embedding,
    }


def summarize(
    query_frame: pd.DataFrame,
    label_frame: pd.DataFrame,
    vocabulary: FragmentVocabulary,
    mass_ppm: list[float],
    mismatches: int,
    *,
    elapsed: float,
    config: dict,
) -> dict:
    n_queries = int(len(query_frame))
    positives = query_frame.loc[query_frame["n_labels"] > 0]
    n_positive = int(len(positives))
    classes = Counter(
        zip(label_frame.get("context", []), label_frame.get("to_substituent", []))
    ) if len(label_frame) else Counter()
    contexts = Counter(label_frame["context"]) if len(label_frame) else Counter()
    per_context_classes: dict[str, dict] = {}
    total_possible = 0
    for context, items in vocabulary.contexts.items():
        total_possible += len(items)
        counts = [
            classes.get((context, item.smiles), 0) for item in items
        ]
        per_context_classes[context] = {
            "vocabulary": len(items),
            "touched": int(sum(1 for value in counts if value)),
            "ge2": int(sum(1 for value in counts if value >= 2)),
            "ge5": int(sum(1 for value in counts if value >= 5)),
            "ge10": int(sum(1 for value in counts if value >= 10)),
            "samples": int(sum(counts)),
        }
    class_counts = sorted(classes.values(), reverse=True)
    label_counts = label_frame.groupby("key").size() if len(label_frame) else pd.Series(dtype=int)
    return {
        "elapsed_seconds": round(elapsed, 1),
        "config": config,
        "n_queries": n_queries,
        "n_positive_queries": n_positive,
        "positive_rate": (n_positive / n_queries) if n_queries else None,
        "n_capped100_queries": int(query_frame["capped100"].sum()) if n_queries else 0,
        "capped100_rate": (
            float(query_frame["capped100"].mean()) if n_queries else None
        ),
        "n_labels": int(len(label_frame)),
        "labels_per_positive_query": {
            "median": float(label_counts.median()) if len(label_counts) else None,
            "mean": float(label_counts.mean()) if len(label_counts) else None,
            "max": int(label_counts.max()) if len(label_counts) else None,
        },
        "positive_parents_per_query": {
            "mean": float(positives["n_positive_parents"].mean()) if n_positive else None,
            "counts": Counter(positives["n_positive_parents"].tolist()) if n_positive else {},
        },
        "best_parent_rank_histogram": (
            Counter(positives["best_parent_rank"].dropna().astype(int).tolist())
            if n_positive
            else {}
        ),
        "n_classes_possible": total_possible,
        "n_classes_touched": len(classes),
        "classes_ge2": int(sum(1 for value in class_counts if value >= 2)),
        "classes_ge5": int(sum(1 for value in class_counts if value >= 5)),
        "classes_ge10": int(sum(1 for value in class_counts if value >= 10)),
        "classes_ge20": int(sum(1 for value in class_counts if value >= 20)),
        "top_class_share": (
            sum(class_counts[:20]) / sum(class_counts) if class_counts else None
        ),
        "n_contexts_touched": len(contexts),
        "per_context": {
            str(key): int(value) for key, value in contexts.most_common()
        },
        "per_context_classes": per_context_classes,
        "mass_ppm": {
            "n": len(mass_ppm),
            "median_abs": float(np.median(np.abs(mass_ppm))) if mass_ppm else None,
            "p95_abs": float(np.percentile(np.abs(mass_ppm), 95)) if mass_ppm else None,
            "max_abs": float(np.max(np.abs(mass_ppm))) if mass_ppm else None,
            "over_10ppm": int(sum(1 for value in mass_ppm if abs(value) > 10.0)),
        },
        "zip_key_mismatches": mismatches,
    }


# --------------------------------------------------------------------------
# cli
# --------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--queries",
        type=Path,
        default=ROOT / "artifacts/gen_train_timstof_30k_meta.parquet",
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
    parser.add_argument("--gallery-instrument", default="all")
    parser.add_argument("--parents", type=int, default=8)
    parser.add_argument("--parent-pool", type=int, default=256)
    parser.add_argument("--spectral-weight", type=float, default=0.25)
    parser.add_argument("--spectral-max-spectra", type=int, default=8)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--query-seed", type=int, default=17)
    parser.add_argument(
        "--exclude-from",
        type=Path,
        nargs="*",
        default=[
            ROOT / "artifacts/timstof_fragment_editing_adapter_top200_seed0.json",
            ROOT / "artifacts/timstof_fragment_editing_adapter_union_top200_seed1.json",
            ROOT / "artifacts/timstof_fragment_editing_adapter_union_top200_seed2.json",
        ],
    )
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker-chunk", type=int, default=500)
    parser.add_argument("--skip-product-check", action="store_true")
    parser.add_argument("--verify-report", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.verify_report is not None:
        result = run_verify(args)
        text = json.dumps(result, indent=2, default=str)
        print(text)
        out = args.out or ROOT / "artifacts/c3_edit_labels_verify.json"
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text)
        print(f"[labels] wrote {out}")
        return

    result = run_labels(args)
    out_dir = args.out or ROOT / "artifacts/c3_edit_labels"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    result["labels"].to_parquet(Path(out_dir) / "labels.parquet", index=False)
    result["queries"].to_parquet(Path(out_dir) / "per_query.parquet", index=False)
    result["pairs"].to_parquet(Path(out_dir) / "pairs.parquet", index=False)
    text = json.dumps(result["stats"], indent=2, default=str)
    (Path(out_dir) / "stats.json").write_text(text)
    print(text)
    print(f"[labels] wrote {out_dir}")


if __name__ == "__main__":
    main()
