"""GPU listwise MLP ranker for the Class-2 candidate table.

Self-contained so it can run on the remote RTX 3060 environment. One positive
candidate per query, softmax listwise loss plus a small pointwise BCE term.
Model selection uses validation MRR, never validation loss.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


ID_COLUMNS = {"query", "identity", "smiles", "label"}
GLACIER_COLUMNS = {
    "glacier_score",
    "glacier_z",
    "glacier_rank",
    "has_glacier",
    "query_glacier_count",
    "query_glacier_available",
}


class MlpRanker(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def feature_columns(
    frame: pd.DataFrame,
    drop_glacier: bool,
    drop_prefusion: bool = False,
) -> list[str]:
    columns = [
        column
        for column in frame.columns
        if column not in ID_COLUMNS
    ]
    if drop_glacier:
        columns = [
            column for column in columns if column not in GLACIER_COLUMNS
        ]
    if drop_prefusion:
        blocked = {"rrf_score", "rrf_z", "n_sources", "query_n_candidates"}
        columns = [
            column
            for column in columns
            if column not in blocked
            and "pref" not in column
            and "tail" not in column
            and "overflow" not in column
        ]
    return columns


def load_table(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    return frame.sort_values("query", kind="stable").reset_index(drop=True)


def group_indices(frame: pd.DataFrame) -> tuple[list[np.ndarray], list[int]]:
    groups = []
    positives = []
    labels = frame["label"].to_numpy(dtype=np.int64)
    for _query, rows in frame.groupby("query", sort=False):
        index = rows.index.to_numpy(dtype=np.int64)
        local = np.flatnonzero(labels[index] == 1)
        groups.append(index)
        positives.append(int(local[0]) if len(local) else -1)
    return groups, positives


def assign_folds(
    queries: list[str],
    *,
    seed: int,
    n_folds: int,
    groups: dict[str, str] | None = None,
) -> dict[str, int]:
    strata: dict[str, list[str]] = {}
    for query in queries:
        key = groups.get(query, "all") if groups else "all"
        strata.setdefault(str(key), []).append(query)
    folds = {}
    for key, values in strata.items():
        ordered = sorted(
            values,
            key=lambda query: hashlib.sha256(
                f"{seed}:{query}".encode("utf-8")
            ).hexdigest(),
        )
        offset = seed % n_folds
        for index, query in enumerate(ordered):
            folds[query] = (index + offset) % n_folds
    return folds


def prepare_fold(
    x: np.ndarray,
    train_index: np.ndarray,
    valid_index: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_values = x[train_index]
    median = np.nanmedian(train_values, axis=0)
    scale = np.nanstd(train_values, axis=0)
    median = np.nan_to_num(median, nan=0.0)
    scale = np.nan_to_num(scale, nan=1.0)
    scale[scale < 1e-6] = 1.0
    return median, scale, train_values, x[valid_index]


def transform(x: np.ndarray, median: np.ndarray, scale: np.ndarray) -> np.ndarray:
    z = (x - median) / scale
    z = np.nan_to_num(z, nan=0.0, posinf=8.0, neginf=-8.0)
    return np.clip(z, -8.0, 8.0).astype(np.float32)


def validation_mrr(
    logits: np.ndarray,
    groups: list[np.ndarray],
    positives: list[int],
    queries: list[str],
) -> dict:
    reciprocal_ranks = []
    covered = 0
    top1 = 0
    for query, index, positive in zip(queries, groups, positives, strict=True):
        if positive < 0:
            reciprocal_ranks.append(0.0)
            continue
        values = logits[index]
        order = np.argsort(-values, kind="stable")
        rank = int(np.flatnonzero(order == positive)[0]) + 1
        hit = rank <= 25
        covered += hit
        top1 += rank == 1
        reciprocal_ranks.append(1.0 / rank if hit else 0.0)
    return {
        "molecules": len(queries),
        "covered": int(covered),
        "coverage": float(covered / len(queries)),
        "top1": float(top1 / len(queries)),
        "mrr": float(np.mean(reciprocal_ranks)),
    }


def train_one(
    x: np.ndarray,
    y: np.ndarray,
    groups: list[np.ndarray],
    positives: list[int],
    train_group_ids: list[int],
    valid_group_ids: list[int],
    *,
    hidden: int,
    dropout: float,
    epochs: int,
    batch_queries: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    seed: int,
    patience: int,
) -> tuple[MlpRanker, np.ndarray, np.ndarray, int]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    train_rows = np.concatenate([groups[index] for index in train_group_ids])
    valid_rows = np.concatenate([groups[index] for index in valid_group_ids])
    median, scale, _train_values, _valid_values = prepare_fold(
        x, train_rows, valid_rows
    )
    x_train = transform(x, median, scale)
    x_tensor = torch.from_numpy(x_train).to(device)
    y_tensor = torch.from_numpy(y.astype(np.float32)).to(device)
    model = MlpRanker(x.shape[1], hidden, dropout).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    best_state = copy.deepcopy(model.state_dict())
    best_mrr = -1.0
    best_epoch = 0
    stale = 0
    trainable = [index for index in train_group_ids if positives[index] >= 0]
    for epoch in range(1, epochs + 1):
        model.train()
        rng.shuffle(trainable)
        for start in range(0, len(trainable), batch_queries):
            batch = trainable[start : start + batch_queries]
            if not batch:
                continue
            row_index = np.concatenate([groups[index] for index in batch])
            offset = 0
            listwise = []
            logits_all = model(x_tensor[row_index])
            for index in batch:
                size = len(groups[index])
                logits = logits_all[offset : offset + size]
                target = torch.tensor(
                    [positives[index]], device=device, dtype=torch.long
                )
                listwise.append(
                    F.cross_entropy(logits.unsqueeze(0), target)
                )
                offset += size
            pointwise = F.binary_cross_entropy_with_logits(
                logits_all, y_tensor[row_index]
            )
            loss = torch.stack(listwise).mean() + 0.1 * pointwise
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            valid_logits = model(x_tensor[valid_rows]).cpu().numpy()
        valid_group_arrays = [groups[index] for index in valid_group_ids]
        local_positives = [positives[index] for index in valid_group_ids]
        valid_queries = [str(index) for index in valid_group_ids]
        # Remap global row ids to local row positions for validation_mrr.
        positions = {
            int(row): position for position, row in enumerate(valid_rows)
        }
        local_groups = [
            np.asarray([positions[int(row)] for row in group])
            for group in valid_group_arrays
        ]
        metric = validation_mrr(
            valid_logits, local_groups, local_positives, valid_queries
        )
        if metric["mrr"] > best_mrr + 1e-6:
            best_mrr = metric["mrr"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, median, scale, best_epoch


def predict_table(
    model: MlpRanker,
    frame: pd.DataFrame,
    features: list[str],
    median: np.ndarray,
    scale: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    x = transform(
        frame[features].to_numpy(dtype=np.float32), median, scale
    )
    with torch.no_grad():
        return (
            model(torch.from_numpy(x).to(device))
            .cpu()
            .numpy()
        )


def base_order(frame: pd.DataFrame, queries: list[str]) -> dict[str, list[str]]:
    output = {}
    for query in queries:
        group = frame.loc[frame["query"] == query]
        group = group.sort_values("rank_base", kind="stable")
        output[query] = group.loc[
            group["rank_base"].notna(), "identity"
        ].tolist()
    return output


def order_from_scores(
    frame: pd.DataFrame,
    scores: np.ndarray,
) -> dict[str, list[str]]:
    scored = frame[["query", "identity", "rank_base"]].copy()
    scored["score"] = scores
    output = {}
    for query, group in scored.groupby("query", sort=False):
        group = group.sort_values(
            ["score", "rank_base", "identity"],
            ascending=[False, True, True],
            na_position="last",
        )
        output[str(query)] = group["identity"].tolist()
    return output


def rank_metrics(
    order: dict[str, list[str]],
    truth: dict[str, str],
    *,
    cutoff: int = 25,
) -> dict:
    reciprocal_ranks = []
    covered = 0
    top1 = 0
    for query, target in truth.items():
        rank = None
        seen = set()
        for identity in order.get(query, []):
            if identity in seen:
                continue
            seen.add(identity)
            if identity == target:
                rank = len(seen)
                break
        hit = rank is not None and rank <= cutoff
        covered += hit
        top1 += rank == 1
        reciprocal_ranks.append(1.0 / rank if hit else 0.0)
    count = len(truth)
    return {
        "molecules": count,
        "covered": int(covered),
        "coverage": float(covered / count) if count else 0.0,
        "top1": float(top1 / count) if count else 0.0,
        "mrr": float(np.mean(reciprocal_ranks)) if count else 0.0,
    }


def metrics_by_group(
    order: dict[str, list[str]],
    truth: dict[str, str],
    groups: dict[str, str],
) -> dict:
    report = {}
    for name in ("ALL", "FULL", "PART"):
        selected = (
            list(truth)
            if name == "ALL"
            else [query for query in truth if groups.get(query) == name]
        )
        report[name] = rank_metrics(
            {query: order.get(query, []) for query in selected},
            {query: truth[query] for query in selected},
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-table",
        type=Path,
        default=Path("candidate_rows.parquet"),
    )
    parser.add_argument("--transfer-table", type=Path, default=None)
    parser.add_argument("--transfer-truth", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("mlp_out"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-queries", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--keep-glacier", action="store_true")
    parser.add_argument(
        "--honest",
        action="store_true",
        help="drop prefusion/tail/overflow/RRF features",
    )
    args = parser.parse_args()

    device = torch.device(
        args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    )
    if device.type == "cuda":
        # Leave most of the 12 GB card to the user's other training jobs.
        index = (
            device.index
            if device.index is not None
            else torch.cuda.current_device()
        )
        torch.cuda.set_per_process_memory_fraction(0.25, index)
        torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)
    print("device", device, flush=True)
    frame = load_table(args.train_table)
    features = feature_columns(
        frame,
        drop_glacier=not args.keep_glacier,
        drop_prefusion=args.honest,
    )
    queries = frame["query"].drop_duplicates().tolist()
    query_to_index = {query: index for index, query in enumerate(queries)}
    groups, positives = group_indices(frame)
    x = frame[features].to_numpy(dtype=np.float32)
    y = frame["label"].to_numpy(dtype=np.int64)
    truth = {
        str(row.query): str(row.identity)
        for row in frame.loc[frame["label"] == 1, ["query", "identity"]]
        .itertuples(index=False)
    }
    print(
        f"train rows={len(frame)} queries={len(queries)} "
        f"features={len(features)} positives={len(truth)}",
        flush=True,
    )

    oof = np.full(len(frame), np.nan, dtype=np.float64)
    best_epochs = []
    fold_records = []
    for repeat in range(args.repeats):
        folds = assign_folds(
            queries, seed=args.seed + repeat, n_folds=args.folds
        )
        for fold in range(args.folds):
            train_queries = [
                query for query in queries if folds[query] != fold
            ]
            valid_queries = [
                query for query in queries if folds[query] == fold
            ]
            train_ids = [query_to_index[q] for q in train_queries]
            valid_ids = [query_to_index[q] for q in valid_queries]
            model, median, scale, best_epoch = train_one(
                x,
                y,
                groups,
                positives,
                train_ids,
                valid_ids,
                hidden=args.hidden,
                dropout=args.dropout,
                epochs=args.epochs,
                batch_queries=args.batch_queries,
                lr=args.lr,
                weight_decay=args.weight_decay,
                device=device,
                seed=args.seed + repeat * 100 + fold,
                patience=args.patience,
            )
            valid_rows = np.concatenate([groups[index] for index in valid_ids])
            scores = predict_table(
                model, frame.iloc[valid_rows], features, median, scale, device
            )
            for repeat_score, row in zip(scores, valid_rows, strict=True):
                if np.isnan(oof[row]):
                    oof[row] = repeat_score
                else:
                    oof[row] += repeat_score
            best_epochs.append(best_epoch)
            fold_records.append(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "best_epoch": best_epoch,
                    "valid_queries": len(valid_queries),
                }
            )
            print(
                f"repeat={repeat} fold={fold} best_epoch={best_epoch}",
                flush=True,
            )
    oof /= args.repeats
    full = order_from_scores(frame, oof)
    base = base_order(frame, queries)
    base_report = rank_metrics(base, truth)
    full_report = rank_metrics(full, truth)
    tail = {
        query: (
            base[query][:1]
            + [
                identity
                for identity in full.get(query, [])
                if identity not in set(base[query][:1])
            ]
        )[:25]
        for query in queries
    }
    tail_report = rank_metrics(tail, truth)
    report = {
        "train": {
            "rows": len(frame),
            "queries": len(queries),
            "features": len(features),
            "positives": len(truth),
            "base": base_report,
            "mlp_full": full_report,
            "mlp_tail_safe": tail_report,
            "best_epochs": best_epochs,
            "folds": fold_records,
        }
    }
    print(json.dumps(report["train"], indent=2), flush=True)

    final_epoch = max(int(np.median(best_epochs)), 5)
    all_ids = list(range(len(groups)))
    final_model, median, scale, final_best = train_one(
        x,
        y,
        groups,
        positives,
        all_ids,
        all_ids,
        hidden=args.hidden,
        dropout=args.dropout,
        epochs=final_epoch,
        batch_queries=args.batch_queries,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
        seed=args.seed,
        patience=final_epoch + 1,
    )

    if args.transfer_table is not None:
        transfer = load_table(args.transfer_table)
        transfer_scores = predict_table(
            final_model, transfer, features, median, scale, device
        )
        transfer_order = order_from_scores(transfer, transfer_scores)
        transfer_queries = transfer["query"].drop_duplicates().tolist()
        transfer_base = base_order(transfer, transfer_queries)
        transfer_tail = {
            query: (
                transfer_base[query][:1]
                + [
                    identity
                    for identity in transfer_order.get(query, [])
                    if identity not in set(transfer_base[query][:1])
                ]
            )[:25]
            for query in transfer_queries
        }
        transfer_report = {}
        if args.transfer_truth is not None:
            truth_frame = pd.read_csv(args.transfer_truth, dtype=str)
            transfer_truth = {
                str(row.molecule_id): str(row.inchikey14)
                for row in truth_frame.itertuples(index=False)
            }
            transfer_groups = {
                str(row.molecule_id): str(row.group)
                for row in truth_frame.itertuples(index=False)
            }
            keep = [
                query for query in transfer_queries if query in transfer_truth
            ]
            transfer_report = {
                "base": metrics_by_group(
                    transfer_base, transfer_truth, transfer_groups
                ),
                "mlp_full": metrics_by_group(
                    transfer_order, transfer_truth, transfer_groups
                ),
                "mlp_tail_safe": metrics_by_group(
                    transfer_tail, transfer_truth, transfer_groups
                ),
                "n_queries": len(keep),
            }
        report["transfer"] = transfer_report
        print(json.dumps(transfer_report, indent=2), flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {
                key: value.cpu()
                for key, value in final_model.state_dict().items()
            },
            "median": median,
            "scale": scale,
            "features": features,
            "hidden": args.hidden,
            "dropout": args.dropout,
        },
        args.out / "mlp_ranker.pt",
    )
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
