"""Does the trained class head add anything on top of the vocabulary prior?

Rebuilds the exact query-disjoint validation split of train_c3_edit_head.py and
ranks the legal classes of every held-out positive pair by

    score = log p_model(class) + alpha * log support(class)

alpha = 0 is the model alone; alpha = 1e6 is the existing rule (pure support
order).  Per-pair ranks are kept so every column gets a paired bootstrap 95%
CI against the pure-support column, clustered by query -- pairs of the same
query share a parent pool, so they are not independent.

If no alpha beats pure support with a CI above zero, the head contributes
nothing the rule does not already have.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from eval_c3_edit_head import build_head  # noqa: E402
from train_c3_edit_head import build_legal_index  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "artifacts/c3_edit_dataset")
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="*",
        default=[0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
    )
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "artifacts/c3_edit_head_blend/report.json",
    )
    return parser.parse_args()


def metrics(ranks: np.ndarray, cutoff: int = 25) -> dict:
    reciprocal = np.where(
        (ranks > 0) & (ranks <= cutoff), 1.0 / np.maximum(ranks, 1), 0.0
    )
    return {
        "mrr": float(reciprocal.mean()),
        "top1": float((ranks == 1).mean()),
        "top5": float(((ranks > 0) & (ranks <= 5)).mean()),
        "top25": float(((ranks > 0) & (ranks <= cutoff)).mean()),
        "n": int(len(ranks)),
    }


def main() -> None:
    args = parse_args()
    import torch

    data_dir = Path(args.data)
    classes = json.loads((data_dir / "classes.json").read_text())
    legal_of = build_legal_index(classes)
    support = np.array(
        [item["support"] for item in classes["classes"]], dtype=np.float64
    )

    pairs = pd.read_parquet(data_dir / "pairs_compact.parquet")
    vectors = np.load(data_dir / "vectors.npy", mmap_mode="r")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model, features_kind = build_head(
        checkpoint, len(classes["classes"]), vectors.shape[1]
    )

    query_idx = pairs["query_idx"].to_numpy()
    parent_idx = pairs["parent_idx"].to_numpy()
    parent_rank = pairs["parent_rank"].to_numpy(dtype=np.float32)
    parent_score = pairs["parent_score"].to_numpy(dtype=np.float32)
    context_mask = pairs["context_mask"].to_numpy()
    positives = pairs["pos_class_idx"].tolist()
    has_label = np.array([len(item) > 0 for item in positives])

    unique_queries = np.unique(query_idx)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(unique_queries)
    n_val = max(1, int(len(unique_queries) * args.val_frac))
    val_queries = set(unique_queries[:n_val].tolist())
    is_val = np.array([q in val_queries for q in query_idx])
    val_rows = np.flatnonzero(is_val & has_label)
    print(
        f"[blend] features {features_kind} epoch {checkpoint.get('epoch')} "
        f"val positive pairs {len(val_rows)}",
        flush=True,
    )

    ranks = {alpha: np.zeros(len(val_rows), dtype=np.int32) for alpha in args.alphas}
    support_ranks = np.zeros(len(val_rows), dtype=np.int32)
    with torch.no_grad():
        for start in range(0, len(val_rows), 256):
            chunk = val_rows[start : start + 256]
            q_vecs = np.stack(
                [np.asarray(vectors[i], dtype=np.float32) for i in query_idx[chunk]]
            )
            p_vecs = np.stack(
                [np.asarray(vectors[i], dtype=np.float32) for i in parent_idx[chunk]]
            )
            scalars = np.stack(
                [parent_rank[chunk] / 8.0, parent_score[chunk]], axis=1
            ).astype(np.float32)
            if features_kind == "parent":
                parts = [p_vecs, scalars]
            elif features_kind == "query":
                parts = [q_vecs, scalars]
            else:
                parts = [q_vecs, p_vecs, q_vecs * p_vecs, scalars]
            feats = np.concatenate(parts, axis=1)
            hidden = model.trunk(torch.from_numpy(feats))
            logits = (hidden @ model.embedding.t()).numpy()
            for slot, row in enumerate(chunk):
                legal = legal_of(context_mask[row])
                if not len(legal):
                    continue
                targets = positives[row]
                values = logits[slot][legal]
                log_prob = values - np.log(np.exp(values).sum())
                prior = np.log(np.maximum(support[legal], 1.0))
                # the deployed rule: support desc, ties by vocabulary order
                stable = legal[np.argsort(-support[legal], kind="stable")]
                stable_rank = {
                    int(cls): place + 1 for place, cls in enumerate(stable)
                }
                support_ranks[start + slot] = min(
                    stable_rank[int(t)] for t in targets
                )
                for alpha in args.alphas:
                    score = log_prob + alpha * prior
                    order = np.argsort(-score)
                    rank_of = {
                        int(legal[i]): place + 1 for place, i in enumerate(order)
                    }
                    ranks[alpha][start + slot] = min(rank_of[int(t)] for t in targets)

    columns = {str(alpha): metrics(ranks[alpha]) for alpha in args.alphas}
    columns["support_rule"] = metrics(support_ranks)

    def reciprocal(values: np.ndarray, cutoff: int = 25) -> np.ndarray:
        return np.where(
            (values > 0) & (values <= cutoff), 1.0 / np.maximum(values, 1), 0.0
        )

    cluster = query_idx[val_rows]
    unique_clusters, pair_cluster = np.unique(cluster, return_inverse=True)
    n_clusters = len(unique_clusters)
    generator = np.random.default_rng(7)
    weights = generator.multinomial(
        n_clusters,
        np.full(n_clusters, 1.0 / n_clusters),
        size=args.bootstrap,
    )
    reference = reciprocal(support_ranks)
    for alpha in args.alphas:
        values = reciprocal(ranks[alpha])
        deltas = np.empty(args.bootstrap)
        for step in range(args.bootstrap):
            w = weights[step][pair_cluster].astype(np.float64)
            total = w.sum()
            deltas[step] = float(
                (w * values).sum() / total - (w * reference).sum() / total
            )
        columns[str(alpha)]["delta_vs_support_rule"] = float(
            values.mean() - reference.mean()
        )
        columns[str(alpha)]["ci95"] = [
            float(np.percentile(deltas, 2.5)),
            float(np.percentile(deltas, 97.5)),
        ]
        columns[str(alpha)]["prob_better"] = float((deltas > 0).mean())

    columns["support_rule"]["delta_vs_support_rule"] = 0.0
    columns["support_rule"]["ci95"] = [0.0, 0.0]
    columns["support_rule"]["prob_better"] = 0.0
    print(json.dumps(columns, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(columns, indent=2))
    print(f"[blend] wrote {args.out}")


if __name__ == "__main__":
    main()
