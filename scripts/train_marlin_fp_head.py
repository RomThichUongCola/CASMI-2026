"""Train a MARLIN-compatible fingerprint head on cached DreaMS embeddings."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


FP_BITS = 4096
FP_RADIUS = 2


def filter_training_frame(
    frame: pd.DataFrame,
    *,
    excluded_keys: set[str] | frozenset[str] = frozenset(),
    excluded_source_terms: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Remove evaluation keys and explicitly disallowed source families."""
    if "key" not in frame:
        raise ValueError("training frame is missing the key column")
    indexed = frame.copy()
    if "_source_index" not in indexed:
        indexed["_source_index"] = np.arange(len(indexed), dtype=np.int64)
    keep = ~frame["key"].astype(str).isin(
        {str(key) for key in excluded_keys}
    )
    if excluded_source_terms and "source" in frame:
        pattern = "|".join(re.escape(term) for term in excluded_source_terms)
        keep &= ~frame["source"].fillna("").astype(str).str.contains(
            pattern,
            case=False,
            regex=True,
        )
    return indexed.loc[keep].reset_index(drop=True)


def split_frame_by_key(
    frame: pd.DataFrame,
    *,
    val_fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows by molecule key so no key crosses train and validation."""
    if not 0.0 < float(val_fraction) < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    if "key" not in frame:
        raise ValueError("training frame is missing the key column")
    keys = sorted(frame["key"].astype(str).unique().tolist())
    if len(keys) < 2:
        raise ValueError("need at least two keys")
    n_validation = max(
        1,
        min(
            len(keys) - 1,
            int(round(len(keys) * float(val_fraction))),
        ),
    )
    rng = np.random.default_rng(int(seed))
    validation_keys = set(
        rng.permutation(keys)[:n_validation].astype(str).tolist()
    )
    is_validation = frame["key"].astype(str).isin(validation_keys)
    train = frame.loc[~is_validation].reset_index(drop=True)
    validation = frame.loc[is_validation].reset_index(drop=True)
    if set(train["key"]) & set(validation["key"]):
        raise AssertionError("train and validation keys overlap")
    if len(train) + len(validation) != len(frame):
        raise AssertionError("split did not preserve every row")
    return train, validation


def pack_morgan_fingerprints(
    smiles_values,
    *,
    bits: int = FP_BITS,
    radius: int = FP_RADIUS,
) -> np.ndarray:
    """Return row-aligned Morgan fingerprints packed into uint8 bytes."""
    if bits <= 0 or bits % 8:
        raise ValueError("bits must be a positive multiple of 8")
    if radius < 0:
        raise ValueError("radius must be non-negative")
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    output = np.zeros((len(smiles_values), bits // 8), dtype=np.uint8)
    for index, smiles in enumerate(smiles_values):
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            raise ValueError(f"invalid SMILES at row {index}: {smiles!r}")
        unpacked = np.zeros((bits,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(
            AllChem.GetMorganFingerprintAsBitVect(
                molecule,
                int(radius),
                nBits=int(bits),
            ),
            unpacked,
        )
        output[index] = np.packbits(unpacked)
    return output


def binary_tanimoto(
    predictions: np.ndarray,
    targets: np.ndarray,
) -> float:
    """Mean row-wise Tanimoto for aligned binary fingerprint matrices."""
    predicted = np.asarray(predictions, dtype=bool)
    truth = np.asarray(targets, dtype=bool)
    if predicted.shape != truth.shape:
        raise ValueError("predictions and targets must have the same shape")
    if predicted.ndim != 2:
        raise ValueError("fingerprints must be two-dimensional")
    intersection = np.logical_and(predicted, truth).sum(axis=1)
    union = np.logical_or(predicted, truth).sum(axis=1)
    valid = union > 0
    if not valid.any():
        return 0.0
    return float(np.mean(intersection[valid] / union[valid]))


def soft_tanimoto(predictions, targets):
    """Differentiable row-wise soft Tanimoto."""
    import torch

    intersection = (predictions * targets).sum(dim=1)
    union = predictions.sum(dim=1) + targets.sum(dim=1) - intersection
    return intersection / union.clamp_min(1e-6)


def _key_column(path: Path) -> str:
    import pyarrow.parquet as pq

    available = set(pq.ParquetFile(path).schema_arrow.names)
    for column in ("key14", "source_key14", "key"):
        if column in available:
            return column
    raise ValueError(f"{path} has no key14/source_key14/key column")


def load_excluded_keys(paths: list[Path]) -> set[str]:
    """Load every evaluation key from the supplied parquet files."""
    output: set[str] = set()
    for path in paths:
        column = _key_column(path)
        frame = pd.read_parquet(path, columns=[column])
        output.update(frame[column].dropna().astype(str))
    return output


def _unpack_targets(packed: np.ndarray, bits: int) -> np.ndarray:
    return np.unpackbits(np.asarray(packed), axis=1)[:, :bits].astype(
        np.float32
    )


def _predict_probabilities(
    model,
    embeddings: np.ndarray,
    rows: np.ndarray,
    *,
    batch_size: int,
    device,
) -> np.ndarray:
    import torch

    outputs = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            index = rows[start : start + batch_size]
            batch = torch.as_tensor(
                np.asarray(embeddings[index], dtype=np.float32),
                device=device,
            )
            outputs.append(model.predict_proba(batch).cpu().numpy())
    return np.concatenate(outputs, axis=0)


def _evaluate_probabilities(
    probabilities: np.ndarray,
    packed_targets: np.ndarray,
    *,
    thresholds: np.ndarray,
) -> dict:
    targets = _unpack_targets(packed_targets, probabilities.shape[1])
    threshold_scores = {
        float(threshold): binary_tanimoto(
            (probabilities >= float(threshold)).astype(np.uint8),
            targets,
        )
        for threshold in thresholds
    }
    best_threshold = max(
        threshold_scores,
        key=lambda threshold: (
            threshold_scores[threshold],
            -abs(threshold - 0.3),
        ),
    )
    return {
        "binary_tanimoto": threshold_scores,
        "best_threshold": best_threshold,
        "best_tanimoto": threshold_scores[best_threshold],
        "mean_on_bits": float(
            (probabilities >= best_threshold).sum(axis=1).mean()
        ),
        "mean_target_bits": float(targets.sum(axis=1).mean()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--embeddings", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--marlin-src", required=True, type=Path)
    parser.add_argument("--exclude-parquet", action="append", default=[], type=Path)
    parser.add_argument(
        "--exclude-source-term",
        action="append",
        default=["nist", "pluskal_ms2"],
    )
    parser.add_argument("--eval", action="append", nargs=3, default=[],
                        metavar=("NAME", "PARQUET", "EMBEDDINGS"))
    parser.add_argument("--hidden-dim", type=int, default=1536)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--pos-weight", type=float, default=4.0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    from torch.nn import functional as F

    if str(args.marlin_src) not in sys.path:
        sys.path.insert(0, str(args.marlin_src))
    from marlin.dreams_fphead import DreamsFPHead

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    exclude_paths = list(args.exclude_parquet)
    for _, parquet, _ in args.eval:
        exclude_paths.append(Path(parquet))
    excluded_keys = load_excluded_keys(exclude_paths)

    available = pd.read_parquet(args.train)
    required = {"key", "smiles"}
    missing = required - set(available.columns)
    if missing:
        raise ValueError(f"training frame is missing: {sorted(missing)}")
    filtered = filter_training_frame(
        available,
        excluded_keys=excluded_keys,
        excluded_source_terms=tuple(args.exclude_source_term),
    )
    train, validation = split_frame_by_key(
        filtered,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    embeddings = np.load(args.embeddings, mmap_mode="r")
    if len(embeddings) != len(available):
        raise ValueError("embedding and parquet row counts differ")
    train_rows = np.asarray(train["_source_index"], dtype=np.int64)
    validation_rows = np.asarray(
        validation["_source_index"],
        dtype=np.int64,
    )
    train_packed = pack_morgan_fingerprints(
        train["smiles"].astype(str).tolist()
    )
    validation_packed = pack_morgan_fingerprints(
        validation["smiles"].astype(str).tolist()
    )

    model = DreamsFPHead(
        in_dim=int(embeddings.shape[1]),
        bits=FP_BITS,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        dropout=args.dropout,
        set_input=False,
        iterative="none",
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.epochs, 1),
    )
    pos_weight = torch.full(
        (FP_BITS,),
        args.pos_weight,
        dtype=torch.float32,
        device=device,
    )
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    thresholds = np.asarray(
        [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5],
        dtype=np.float32,
    )
    best = {
        "epoch": -1,
        "threshold": 0.3,
        "tanimoto": -math.inf,
        "state_dict": None,
    }
    history = []
    stale = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(len(train_rows))
        losses = []
        for start in range(0, len(order), args.batch_size):
            index = order[start : start + args.batch_size]
            embedding_index = train_rows[index]
            x = torch.as_tensor(
                np.asarray(embeddings[embedding_index], dtype=np.float32),
                device=device,
            )
            target = torch.as_tensor(
                _unpack_targets(train_packed[index], FP_BITS),
                device=device,
            )
            logits = model(x)
            probabilities = torch.sigmoid(logits)
            loss = bce(logits, target) + (
                1.0 - soft_tanimoto(probabilities, target)
            ).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()

        probabilities = _predict_probabilities(
            model,
            embeddings,
            validation_rows,
            batch_size=args.eval_batch_size,
            device=device,
        )
        metrics = _evaluate_probabilities(
            probabilities,
            validation_packed,
            thresholds=thresholds,
        )
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            **metrics,
            "vram_gib": float(torch.cuda.max_memory_allocated() / 2**30)
            if device.type == "cuda"
            else 0.0,
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if metrics["best_tanimoto"] > best["tanimoto"]:
            best = {
                "epoch": epoch,
                "threshold": metrics["best_threshold"],
                "tanimoto": metrics["best_tanimoto"],
                "state_dict": {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
            }
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    if best["state_dict"] is None:
        raise RuntimeError("training did not produce a checkpoint")
    model.load_state_dict(best["state_dict"])
    model.to(device).eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(
        str(args.out),
        emb_kind="backbone",
        threshold=float(best["threshold"]),
        extra={
            "val_tanimoto": float(best["tanimoto"]),
            "val_epoch": int(best["epoch"]),
            "train_rows": int(len(train)),
            "val_rows": int(len(validation)),
            "excluded_keys": int(len(excluded_keys)),
            "source": str(args.train),
        },
    )

    eval_reports = {}
    training_keys = set(train["key"]) | set(validation["key"])
    for name, parquet_value, embedding_value in args.eval:
        parquet = Path(parquet_value)
        frame = pd.read_parquet(parquet)
        key_column = _key_column(parquet)
        eval_keys = set(frame[key_column].dropna().astype(str))
        if eval_keys & set(filtered["key"]):
            raise AssertionError(f"{name}: evaluation keys leaked into training")
        eval_embeddings = np.load(embedding_value, mmap_mode="r")
        if len(eval_embeddings) != len(frame):
            raise ValueError(f"{name}: embedding and parquet rows differ")
        eval_packed = pack_morgan_fingerprints(
            frame["smiles"].astype(str).tolist()
        )
        probabilities = _predict_probabilities(
            model,
            eval_embeddings,
            np.arange(len(frame), dtype=np.int64),
            batch_size=args.eval_batch_size,
            device=device,
        )
        eval_reports[name] = {
            **_evaluate_probabilities(
                probabilities,
                eval_packed,
                thresholds=thresholds,
            ),
            "rows": int(len(frame)),
            "training_key_overlap": int(
                len(eval_keys & training_keys)
            ),
        }

    report = {
        "config": vars(args) | {
            "train": str(args.train),
            "embeddings": str(args.embeddings),
            "out": str(args.out),
            "marlin_src": str(args.marlin_src),
            "exclude_parquet": [str(path) for path in args.exclude_parquet],
        },
        "rows": {
            "available": int(len(available)),
            "filtered": int(len(filtered)),
            "train": int(len(train)),
            "validation": int(len(validation)),
        },
        "best": {
            key: value
            for key, value in best.items()
            if key != "state_dict"
        },
        "history": history,
        "eval": eval_reports,
    }
    args.out.with_suffix(".json").write_text(
        json.dumps(report, indent=1, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"best": report["best"], "eval": eval_reports}, indent=1), flush=True)


if __name__ == "__main__":
    main()
