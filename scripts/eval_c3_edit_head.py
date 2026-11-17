"""Score the trained edit head against the channel's own ordering.

Uses the parents already stored in the three measured timsTOF reports
(seed 0/1/2, 192 queries each), so the comparison shares the parent set with
the baseline and only the ordering differs.

Baseline: the report's stored `generated_rank` / `target_generated`, i.e. the
channel's own _candidate_score order.

Every variant emits the same kind of list -- the top-K classes of each parent,
applied to every core of that parent carrying the class's attachment context,
deduplicated by InChIKey14 -- and differs only in the score:

  support        vocabulary support, ties by vocabulary order (the deployed rule)
  class          the head's class probability alone
  blend<alpha>   log p(class) + alpha * log support, optionally times the pair head

The truth is read only for the final rank lookup.
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from casmi.fragment_edit import single_cut_splits  # noqa: E402
from eval_timstof_analog_editing import (  # noqa: E402
    _fingerprint,
    _key14,
    _tanimoto,
)
from train_c3_edit_head import build_legal_index  # noqa: E402

from build_c3_edit_labels import exact_mass, zip_smiles  # noqa: E402


@lru_cache(maxsize=400_000)
def splits_of(smiles: str):
    return tuple(
        (split.context, split.core, split.substituent)
        for split in single_cut_splits(str(smiles))
    )


def context_mask_of(smiles: str, names: tuple[str, ...]) -> int:
    present = {context for context, _core, _sub in splits_of(smiles)}
    return sum(1 << bit for bit, name in enumerate(names) if name in present)


def cores_for_context(smiles: str, context: str) -> tuple[str, ...]:
    cores = []
    for split_context, core, _substituent in splits_of(smiles):
        if split_context == context and core not in cores:
            cores.append(core)
    return tuple(cores)


def own_substituents(smiles: str) -> dict[str, set[str]]:
    """core -> the substituents this parent already carries there."""
    owned: dict[str, set[str]] = {}
    for _context, core, substituent in splits_of(smiles):
        owned.setdefault(core, set()).add(substituent)
    return owned


@lru_cache(maxsize=3_000_000)
def product_info(core: str, substituent: str):
    """(InChIKey14, canonical SMILES) of the edited molecule."""
    product = zip_smiles(core, substituent)
    if product is None:
        return None
    key = _key14(product)
    if key is None:
        return None
    return key, product


@lru_cache(maxsize=400_000)
def fold_tanimoto(left_smiles: str, right_smiles: str) -> float:
    return _tanimoto(_fingerprint(left_smiles), _fingerprint(right_smiles))


CHANNEL_MODEL_BETAS = (0.5, 1.0)


def support_boost(support: float) -> float:
    """The channel's own support multiplier, capped at +25%."""
    return 1.0 + min(0.25, 0.03 * np.log1p(float(support)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "artifacts/c3_edit_dataset")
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
        "--reports",
        type=Path,
        nargs="*",
        default=[
            ROOT / "artifacts/timstof_fragment_editing_adapter_top200_seed0.json",
            ROOT / "artifacts/timstof_fragment_editing_adapter_union_top200_seed1.json",
            ROOT / "artifacts/timstof_fragment_editing_adapter_union_top200_seed2.json",
        ],
    )
    parser.add_argument("--top-k-classes", type=int, nargs="*", default=[5, 25])
    parser.add_argument("--alphas", type=float, nargs="*", default=[0.5, 1.0, 1.5])
    parser.add_argument("--cutoff", type=int, default=25)
    parser.add_argument("--ppm", type=float, default=10.0)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "artifacts/c3_edit_head_eval"
    )
    return parser.parse_args()


def mean_vectors(npy_path: Path, frame: pd.DataFrame, needed: set[str]):
    keys_all = frame["key"].astype(str).to_numpy()
    rows = np.flatnonzero(np.isin(keys_all, list(needed)))
    unique_keys, group_ids = np.unique(keys_all[rows], return_inverse=True)
    array = np.load(npy_path, mmap_mode="r")
    acc = np.zeros((len(unique_keys), array.shape[1]), dtype=np.float32)
    for start in range(0, len(rows), 20_000):
        stop = min(start + 20_000, len(rows))
        values = np.asarray(array[rows[start:stop]], dtype=np.float32)
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        norms[norms <= 1e-12] = 1.0
        np.add.at(acc, group_ids[start:stop], values / norms)
    counts = np.bincount(group_ids, minlength=len(unique_keys)).astype(np.float32)
    counts[counts <= 0] = 1.0
    mean = acc / counts[:, None]
    norms = np.linalg.norm(mean, axis=1, keepdims=True)
    norms[norms <= 1e-12] = 1.0
    return unique_keys, mean / norms


def build_head(checkpoint: dict, n_classes: int, dim_in: int):
    import torch

    features_kind = checkpoint["features"]
    dim = checkpoint["dim"]
    hidden = checkpoint["hidden"]
    feature_dim = dim_in * 3 + 2 if features_kind in {"pair", "shuffle"} else dim_in + 2

    class Head(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = torch.nn.Sequential(
                torch.nn.Linear(feature_dim, hidden),
                torch.nn.GELU(),
                torch.nn.Dropout(0.0),
                torch.nn.Linear(hidden, dim),
                torch.nn.GELU(),
            )
            self.embedding = torch.nn.Parameter(torch.zeros(n_classes, dim))
            self.pair_head = torch.nn.Linear(dim, 1)

    model = Head()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, features_kind


def batch_features(kind, q_vecs, p_vecs, ranks, scores):
    scalars = np.stack([ranks / 8.0, scores], axis=1).astype(np.float32)
    if kind == "parent":
        parts = [p_vecs, scalars]
    elif kind == "query":
        parts = [q_vecs, scalars]
    else:
        parts = [q_vecs, p_vecs, q_vecs * p_vecs, scalars]
    return np.concatenate(parts, axis=1)


def main() -> None:
    args = parse_args()
    import torch

    data_dir = Path(args.data)
    classes = json.loads((data_dir / "classes.json").read_text())
    names = tuple(classes["context_names"])
    legal_of = build_legal_index(classes)
    substituent_of = [item["substituent"] for item in classes["classes"]]
    context_of = [names[index] for index in classes["class_context"]]
    support = np.array(
        [item["support"] for item in classes["classes"]], dtype=np.float64
    )
    log_support = np.log(np.maximum(support, 1.0))
    n_classes = len(classes["classes"])

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    vectors = np.load(data_dir / "vectors.npy", mmap_mode="r")
    model, features_kind = build_head(checkpoint, n_classes, vectors.shape[1])
    print(
        f"[eval] features {features_kind} epoch {checkpoint.get('epoch')} "
        f"val_mrr {checkpoint.get('val_mrr')}",
        flush=True,
    )

    gallery = pd.read_parquet(args.gallery, columns=["key", "smiles"])
    gallery["key"] = gallery["key"].astype(str)
    smiles_by_key = gallery.drop_duplicates("key").set_index("key")["smiles"].to_dict()

    reports = [json.loads(Path(path).read_text()) for path in args.reports]
    needed: set[str] = set()
    for report in reports:
        for row in report["rows"]:
            needed.add(str(row["key"]))
            needed.update(str(key) for key in row["parent_keys"])
    keys, embeddings = mean_vectors(args.gallery_embeddings, gallery, needed)
    if embeddings.shape[1] != vectors.shape[1]:
        raise AssertionError("eval vectors and training vectors differ in width")
    position = {str(key): index for index, key in enumerate(keys)}

    variant_specs: dict[str, tuple[str, float]] = {
        "support": ("support", 0.0),
        "class": ("class", 0.0),
    }
    for alpha in args.alphas:
        variant_specs[f"blend{alpha}"] = ("blend", float(alpha))
        # centred: remove the per-parent scale of the log-softmax.  Does not
        # change the order inside one parent, only the merge across parents.
        variant_specs[f"center{alpha}"] = ("center", float(alpha))
    # the channel's own ordering, for an instrument check
    variant_specs["channel"] = ("channel", 0.0)
    for beta in CHANNEL_MODEL_BETAS:
        variant_specs[f"chanmodel{beta}"] = ("chanmodel", float(beta))

    results: dict[str, dict] = {}
    for report in reports:
        seed = report.get("config", {}).get("seed")
        baseline_rr: list[float] = []
        baseline_recall = 0
        per_rank: dict[str, list[int]] = {}
        n_used = 0
        for row in report["rows"]:
            query_key = str(row["key"])
            truth_key = str(row.get("metric_key") or query_key)
            parent_keys = [str(key) for key in row["parent_keys"]]
            parent_scores = np.asarray(
                [float(value) for value in row["parent_scores"]],
                dtype=np.float32,
            )
            if query_key not in position or any(
                key not in position for key in parent_keys
            ):
                continue
            if any(smiles_by_key.get(key) is None for key in parent_keys):
                continue
            n_used += 1
            stored_rank = row.get("generated_rank")
            if stored_rank is not None and stored_rank <= args.cutoff:
                baseline_rr.append(1.0 / stored_rank)
                baseline_recall += 1
            else:
                baseline_rr.append(0.0)

            q_vecs = np.repeat(
                np.asarray(embeddings[position[query_key]], dtype=np.float32)[None, :],
                len(parent_keys),
                axis=0,
            )
            p_vecs = np.stack(
                [
                    np.asarray(embeddings[position[key]], dtype=np.float32)
                    for key in parent_keys
                ]
            )
            ranks = np.arange(1, len(parent_keys) + 1, dtype=np.float32)
            feats = batch_features(features_kind, q_vecs, p_vecs, ranks, parent_scores)
            with torch.no_grad():
                hidden = model.trunk(torch.from_numpy(feats))
                logits = (hidden @ model.embedding.t()).numpy()
                gate = torch.sigmoid(model.pair_head(hidden).squeeze(-1)).numpy()

            k_max = max(args.top_k_classes)
            target_mass = float(row.get("neutral_mass") or 0.0)
            tol_da = target_mass * args.ppm * 1e-6
            emitted: dict[str, list[list[tuple[str, float, float]]]] = {
                name: [] for name in variant_specs
            }
            for slot, parent_key in enumerate(parent_keys):
                parent_smiles = smiles_by_key[parent_key]
                mask = context_mask_of(parent_smiles, names)
                legal = legal_of(mask)
                if not len(legal):
                    for name in variant_specs:
                        emitted[name].append([])
                    continue
                # the channel filters candidates by mass BEFORE ranking them;
                # fragment masses are additive, so the window is applied here
                # without building a single product
                passing = []
                for place, class_index in enumerate(legal):
                    class_index = int(class_index)
                    substituent = substituent_of[class_index]
                    sub_mass = exact_mass(substituent)
                    if sub_mass is None:
                        continue
                    for core in cores_for_context(
                        parent_smiles, context_of[class_index]
                    ):
                        core_mass = exact_mass(core)
                        if core_mass is None:
                            continue
                        if abs(core_mass + sub_mass - target_mass) <= tol_da:
                            passing.append(place)
                            break
                passing_array = np.asarray(passing, dtype=np.int64)
                values = logits[slot][legal]
                log_prob = values - np.log(np.exp(values).sum())
                prior = log_support[legal]
                centered = log_prob - log_prob.mean()

                # every mass-passing candidate of this parent, built once
                pool: dict[int, list[tuple[str, str]]] = {}
                owned = own_substituents(parent_smiles)
                for class_position in passing_array:
                    class_index = int(legal[class_position])
                    substituent = substituent_of[class_index]
                    sub_mass = exact_mass(substituent)
                    if sub_mass is None:
                        continue
                    for core in cores_for_context(
                        parent_smiles, context_of[class_index]
                    ):
                        if substituent in owned.get(core, ()):
                            continue
                        core_mass = exact_mass(core)
                        if core_mass is None:
                            continue
                        if abs(core_mass + sub_mass - target_mass) > tol_da:
                            continue
                        info = product_info(core, substituent)
                        if info is None:
                            continue
                        pool.setdefault(int(class_position), []).append(info)

                for name, (kind, alpha) in variant_specs.items():
                    if kind in {"channel", "chanmodel"}:
                        scored = []
                        for class_position, entries in pool.items():
                            class_index = int(legal[class_position])
                            boost = support_boost(support[class_index])
                            log_p = float(log_prob[class_position])
                            for key, product in entries:
                                base = (
                                    0.4 * float(parent_scores[slot])
                                    + 0.6 * fold_tanimoto(product, parent_smiles)
                                ) * boost
                                if kind == "chanmodel":
                                    value = np.log(max(base, 1e-9)) + alpha * log_p
                                else:
                                    value = base
                                scored.append((key, float(value), float(gate[slot])))
                        scored.sort(key=lambda record: -record[1])
                        emitted[name].append(scored[:k_max])
                        continue
                    if kind == "support":
                        score = prior
                    elif kind == "class":
                        score = log_prob
                    elif kind == "center":
                        score = centered + alpha * prior
                    else:
                        score = log_prob + alpha * prior
                    order = passing_array[
                        np.argsort(-score[passing_array], kind="stable")
                    ][:k_max]
                    records = []
                    for place in order:
                        for key14, _product in pool.get(int(place), ()):
                            records.append(
                                (key14, float(score[place]), float(gate[slot]))
                            )
                    emitted[name].append(records)

            for name in variant_specs:
                for k in args.top_k_classes:
                    for gated in (False, True):
                        label = f"{name}_k{k}" + ("_gate" if gated else "")
                        buckets: dict[str, float] = {}
                        for records in emitted[name]:
                            for key14, value, gate_value in records[:k]:
                                blended = value * gate_value if gated else value
                                if blended > buckets.get(key14, -1e18):
                                    buckets[key14] = blended
                        order = sorted(buckets.items(), key=lambda kv: -kv[1])
                        rank = 0
                        for place, (key14, _value) in enumerate(
                            order[: args.cutoff], start=1
                        ):
                            if key14 == truth_key:
                                rank = place
                                break
                        per_rank.setdefault(label, []).append(rank)

        summary = {
            "seed": seed,
            "n_queries": n_used,
            "baseline_mrr": float(np.mean(baseline_rr)) if baseline_rr else None,
            "baseline_recall": baseline_recall,
            "variants": {},
        }
        for label, ranks in per_rank.items():
            rrs = [1.0 / rank if rank else 0.0 for rank in ranks]
            summary["variants"][label] = {
                "mrr": float(np.mean(rrs)),
                "delta_mrr": float(np.mean(rrs)) - float(np.mean(baseline_rr)),
                "recall": int(sum(1 for rank in ranks if rank)),
                "top1": int(sum(1 for rank in ranks if rank == 1)),
            }
        # keep per-query ranks so the delta gets a paired bootstrap, and the
        # query keys so the resampling unit is the molecule, not the row
        kept_rr = np.asarray(baseline_rr)
        generator = np.random.default_rng(11)
        for label, ranks in per_rank.items():
            values = np.where(
                (np.asarray(ranks) > 0) & (np.asarray(ranks) <= args.cutoff),
                1.0 / np.maximum(np.asarray(ranks), 1),
                0.0,
            )
            deltas = np.empty(2000)
            for step in range(2000):
                pick = generator.integers(0, len(values), len(values))
                deltas[step] = values[pick].mean() - kept_rr[pick].mean()
            summary["variants"][label]["ci95"] = [
                float(np.percentile(deltas, 2.5)),
                float(np.percentile(deltas, 97.5)),
            ]
            summary["variants"][label]["prob_better"] = float(
                (deltas > 0).mean()
            )
        results[f"seed_{seed}"] = summary
        print(json.dumps(summary, indent=2), flush=True)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "report.json").write_text(json.dumps(results, indent=2))
    print(f"[eval] wrote {args.out}/report.json", flush=True)


if __name__ == "__main__":
    main()
