"""Train the Class-3 edit head and answer exactly one question.

    On query-disjoint held-out pairs, can a head reading (spectrum embedding,
    parent embedding) rank the correct (attachment context, substituent) class
    above the ~600 classes the channel could emit from that parent -- better
    than ordering those same classes by vocabulary support?

Controls that make the answer readable:
  --features pair     [q, p, q*p, scalars]   (the model under test)
  --features shuffle  same, with q permuted across pairs; if the metrics do not
                      fall, the model is not using the spectrum at all
  --features parent   spectrum dropped
  --features query    parent dropped
Baselines printed alongside: support order over the legal set, and random
(1/|legal|).  Weight movement is logged every epoch so a run that trains
nothing cannot read as a run that trains well.

Data: artifacts/c3_edit_dataset/ (pairs_compact.parquet, vectors.npy,
classes.json).  Legal class sets are reconstructed from an 11-bit context mask;
scripts/compact_c3_edit_dataset.py verified that reconstruction is exact for
all 233,584 pairs.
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "artifacts/c3_edit_dataset")
    parser.add_argument(
        "--features",
        default="pair",
        choices=["pair", "parent", "query", "shuffle"],
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--head-lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--pair-loss-weight", type=float, default=0.1)
    parser.add_argument("--pair-positive-weight", type=float, default=30.0)
    parser.add_argument("--pair-sample", type=float, default=1.0)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--limit-pairs", type=int, default=0)
    return parser.parse_args()


def build_legal_index(classes: dict):
    """mask -> sorted class indices it unlocks, memoised over 2**11 masks."""
    ranges = classes["context_ranges"]
    names = list(ranges)
    range_list = [np.arange(*ranges[name], dtype=np.int64) for name in names]
    cache: dict[int, np.ndarray] = {}

    def legal(mask: int) -> np.ndarray:
        mask = int(mask)
        found = cache.get(mask)
        if found is None:
            pieces = [range_list[bit] for bit in range(len(names)) if mask >> bit & 1]
            found = np.sort(np.concatenate(pieces)) if pieces else np.empty(0, np.int64)
            cache[mask] = found
        return found

    return legal


def main() -> None:
    args = parse_args()
    import torch

    torch.set_num_threads(max(1, args.threads))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    started = time.time()

    data_dir = Path(args.data)
    classes = json.loads((data_dir / "classes.json").read_text())
    pairs = pd.read_parquet(data_dir / "pairs_compact.parquet")
    vectors = np.load(data_dir / "vectors.npy", mmap_mode="r")
    if args.limit_pairs:
        pairs = pairs.head(args.limit_pairs).reset_index(drop=True)

    n_classes = len(classes["classes"])
    support = np.array([item["support"] for item in classes["classes"]])
    legal = build_legal_index(classes)
    support_order = {
        # stable: ties must fall back to vocabulary order (support desc, then
        # smiles asc) exactly as mine_fragment_vocabulary sorted them, not to
        # whatever quicksort happens to do
        mask: torch.from_numpy(
            legal(mask)[np.argsort(-support[legal(mask)], kind="stable")]
        )
        for mask in np.unique(pairs["context_mask"].to_numpy())
    }

    positives = pairs["pos_class_idx"].tolist()
    has_label = np.array([len(item) > 0 for item in positives])
    context_mask = pairs["context_mask"].to_numpy()
    query_idx = pairs["query_idx"].to_numpy()
    parent_idx = pairs["parent_idx"].to_numpy()
    parent_rank = pairs["parent_rank"].to_numpy(dtype=np.float32)
    parent_score = pairs["parent_score"].to_numpy(dtype=np.float32)
    print(
        f"[train] pairs {len(pairs)} classes {n_classes} "
        f"queries {pairs.query_idx.nunique()} positives {int(has_label.sum())} "
        f"contexts/pair median {float(np.median([bin(int(m)).count('1') for m in context_mask])):.0f}",
        flush=True,
    )

    unique_queries = np.unique(query_idx)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(unique_queries)
    n_val = max(1, int(len(unique_queries) * args.val_frac))
    val_queries = set(unique_queries[:n_val].tolist())
    is_val = np.array([q in val_queries for q in query_idx])

    if args.features == "shuffle":
        query_idx = query_idx.copy()
        np.random.default_rng(args.seed + 991).shuffle(query_idx)

    train_rows = np.flatnonzero(~is_val)
    val_rows = np.flatnonzero(is_val)
    train_pos = train_rows[has_label[train_rows]]
    val_pos = val_rows[has_label[val_rows]]
    print(
        f"[train] val queries {len(val_queries)} val positives {len(val_pos)} "
        f"train positives {len(train_pos)}",
        flush=True,
    )

    dim_in = vectors.shape[1]
    feature_dim = {
        "pair": dim_in * 3 + 2,
        "shuffle": dim_in * 3 + 2,
        "parent": dim_in + 2,
        "query": dim_in + 2,
    }[args.features]

    class Head(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = torch.nn.Sequential(
                torch.nn.Linear(feature_dim, args.hidden),
                torch.nn.GELU(),
                torch.nn.Dropout(args.dropout),
                torch.nn.Linear(args.hidden, args.dim),
                torch.nn.GELU(),
            )
            self.embedding = torch.nn.Parameter(torch.randn(n_classes, args.dim) * 0.02)
            self.pair_head = torch.nn.Linear(args.dim, 1)

    model = Head().to(args.device)
    initial_embedding = model.embedding.detach().clone()

    trunk_params = [p for name, p in model.named_parameters() if name != "embedding"]
    optimiser = torch.optim.AdamW(
        trunk_params, lr=args.lr, weight_decay=args.weight_decay
    )
    # the class table is touched a handful of times per epoch: no decay, own lr
    head_optimiser = torch.optim.Adam([model.embedding], lr=args.head_lr)

    def features(rows: np.ndarray) -> torch.Tensor:
        q = np.asarray(vectors[query_idx[rows]], dtype=np.float32)
        p = np.asarray(vectors[parent_idx[rows]], dtype=np.float32)
        scalars = np.stack(
            [parent_rank[rows] / 8.0, parent_score[rows]], axis=1
        ).astype(np.float32)
        if args.features == "parent":
            parts = [p, scalars]
        elif args.features == "query":
            parts = [q, scalars]
        else:
            parts = [q, p, q * p, scalars]
        return torch.from_numpy(np.concatenate(parts, axis=1))

    def legal_mask(rows: np.ndarray) -> torch.Tensor:
        mask = torch.zeros((len(rows), n_classes), dtype=torch.bool)
        for slot, row in enumerate(rows):
            mask[slot, torch.from_numpy(legal(context_mask[row]))] = True
        return mask

    def evaluate(rows: np.ndarray) -> dict:
        model.eval()
        totals = {
            "ce": 0.0,
            "top1": 0,
            "top5": 0,
            "top25": 0,
            "mrr": 0.0,
            "support_top1": 0,
            "support_top5": 0,
            "support_top25": 0,
            "support_mrr": 0.0,
            "random_top1": 0.0,
            "n": 0,
        }
        with torch.no_grad():
            for start in range(0, len(rows), 512):
                chunk = rows[start : start + 512]
                mask = legal_mask(chunk)
                hidden = model.trunk(features(chunk))
                logits = (hidden @ model.embedding.t()).masked_fill(
                    ~mask, float("-inf")
                )
                probability = torch.log_softmax(logits, dim=-1)
                for slot, row in enumerate(chunk):
                    targets = positives[row]
                    if len(targets) == 0:
                        continue
                    order = torch.argsort(-logits[slot]).tolist()
                    rank_of = {cls: i for i, cls in enumerate(order)}
                    best = min(rank_of[t] for t in targets)
                    totals["ce"] += float(-probability[slot, targets].mean())
                    totals["top1"] += int(best == 0)
                    totals["top5"] += int(best < 5)
                    totals["top25"] += int(best < 25)
                    totals["mrr"] += 1.0 / (best + 1)
                    totals["n"] += 1
                    ordered = support_order[context_mask[row]].tolist()
                    srank = {cls: i for i, cls in enumerate(ordered)}
                    sbest = min(srank[t] for t in targets)
                    totals["support_top1"] += int(sbest == 0)
                    totals["support_top5"] += int(sbest < 5)
                    totals["support_top25"] += int(sbest < 25)
                    totals["support_mrr"] += 1.0 / (sbest + 1)
                    totals["random_top1"] += 1.0 / len(ordered)
        n = max(1, totals["n"])
        for key in ("ce", "mrr", "support_mrr", "random_top1"):
            totals[key] /= n
        for key in (
            "top1",
            "top5",
            "top25",
            "support_top1",
            "support_top5",
            "support_top25",
        ):
            totals[key] /= n
        return totals

    def pair_auc(rows: np.ndarray) -> float:
        model.eval()
        scores = []
        with torch.no_grad():
            for start in range(0, len(rows), 1024):
                chunk = rows[start : start + 1024]
                hidden = model.trunk(features(chunk))
                scores.append(
                    torch.sigmoid(model.pair_head(hidden).squeeze(-1)).cpu().numpy()
                )
        values = np.concatenate(scores) if scores else np.empty(0)
        target = has_label[rows].astype(bool)
        if not len(values) or not target.any() or target.all():
            return float("nan")
        order = np.argsort(values)
        ranks = np.empty(len(values), dtype=np.float64)
        ranks[order] = np.arange(1, len(values) + 1)
        n_pos = int(target.sum())
        n_neg = len(values) - n_pos
        return float((ranks[target].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

    history: list[dict] = []
    best: dict | None = None
    best_state: dict | None = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(train_pos)
        total_ce = 0.0
        seen = 0
        for start in range(0, len(order), args.batch_size):
            rows = order[start : start + args.batch_size]
            mask = legal_mask(rows)
            hidden = model.trunk(features(rows))
            logits = (hidden @ model.embedding.t()).masked_fill(~mask, float("-inf"))
            log_prob = torch.log_softmax(logits, dim=-1)
            target_logp = torch.stack(
                [log_prob[slot, positives[row]].mean() for slot, row in enumerate(rows)]
            )
            loss = -target_logp.mean()
            total_ce += float(loss.detach()) * len(rows)
            seen += len(rows)
            optimiser.zero_grad()
            head_optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            head_optimiser.step()

        pair_loss = 0.0
        if args.pair_loss_weight > 0 and args.features != "query":
            perm = np.random.permutation(train_rows)
            if 0.0 < args.pair_sample < 1.0:
                perm = perm[: max(1, int(len(perm) * args.pair_sample))]
            for start in range(0, len(perm), 1024):
                rows = perm[start : start + 1024]
                hidden = model.trunk(features(rows))
                score = model.pair_head(hidden).squeeze(-1)
                target = torch.from_numpy(has_label[rows].astype(np.float32))
                weight = torch.where(
                    target > 0.5,
                    torch.full_like(target, args.pair_positive_weight),
                    torch.ones_like(target),
                )
                bce = torch.nn.functional.binary_cross_entropy_with_logits(
                    score, target, weight=weight
                )
                pair_loss += float(bce) * len(rows)
                optimiser.zero_grad()
                (args.pair_loss_weight * bce).backward()
                optimiser.step()
            pair_loss /= max(1, len(perm))

        metrics = evaluate(val_pos)
        record = {
            "epoch": epoch,
            "train_ce": total_ce / max(1, seen),
            "pair_bce": pair_loss,
            "val_ce": metrics["ce"],
            "val_top1": metrics["top1"],
            "val_top5": metrics["top5"],
            "val_top25": metrics["top25"],
            "val_mrr": metrics["mrr"],
            "val_support_top1": metrics["support_top1"],
            "val_support_top5": metrics["support_top5"],
            "val_support_top25": metrics["support_top25"],
            "val_support_mrr": metrics["support_mrr"],
            "val_random_top1": metrics["random_top1"],
            "val_pair_auc": pair_auc(val_rows),
            "max_abs_embedding_move": float(
                (model.embedding.detach() - initial_embedding).abs().max()
            ),
            "max_abs_trunk_weight": max(
                float(p.detach().abs().max()) for p in trunk_params
            ),
            "seconds": round(time.time() - started, 1),
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if best is None or record["val_mrr"] > best["val_mrr"]:
            best = dict(record)
            best_state = {
                name: tensor.detach().clone()
                for name, tensor in model.state_dict().items()
            }

    summary = {
        "features": args.features,
        "best": best,
        "final": history[-1] if history else None,
        "n_val_positive": int(len(val_pos)),
        "n_train_positive": int(len(train_pos)),
        "n_classes": int(n_classes),
        "args": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
        "history": history,
    }
    out = (
        Path(args.out) if args.out else ROOT / f"artifacts/c3_edit_head_{args.features}"
    )
    out.mkdir(parents=True, exist_ok=True)
    if best_state is not None:
        import torch as _torch

        _torch.save(
            {
                "state_dict": best_state,
                "features": args.features,
                "dim": args.dim,
                "hidden": args.hidden,
                "epoch": best["epoch"] if best else None,
                "val_mrr": best["val_mrr"] if best else None,
                "args": summary["args"],
            },
            out / "model.pt",
        )
    (out / "report.json").write_text(json.dumps(summary, indent=2))
    print(
        json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2),
        flush=True,
    )
    print(f"[train] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
