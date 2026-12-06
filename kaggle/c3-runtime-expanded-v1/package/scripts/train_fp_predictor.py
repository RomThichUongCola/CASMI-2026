"""Train a compact DreaMS-embedding to Morgan-fingerprint predictor."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

try:
    from .eval_gen_candidate_coverage import build_molecule_table
    from .train_gen_bf16 import configure_cuda_memory_limit, split_keys
except ImportError:
    from eval_gen_candidate_coverage import build_molecule_table
    from train_gen_bf16 import configure_cuda_memory_limit, split_keys


FP_BITS = 2048
FP_RADIUS = 2
EVAL_SEEDS = (0, 1)


class FingerprintPredictor(nn.Module):
    """Predict independent Morgan bits from a normalized spectrum embedding."""

    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int = 1024,
        fp_bits: int = FP_BITS,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, fp_bits),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.network(F.normalize(embeddings, dim=-1))


def soft_tanimoto(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Generalized Tanimoto between soft predictions and binary targets."""
    intersection = (probabilities * targets).sum(dim=1)
    union = probabilities.sum(dim=1) + targets.sum(dim=1) - intersection
    return intersection / union.clamp_min(eps)


def exclude_holdout_rows(frame: pd.DataFrame, *, holdout_keys: set[str]) -> pd.DataFrame:
    """Remove every evaluation key from the training table."""
    values = frame.loc[~frame["key"].astype(str).isin(holdout_keys)]
    return values.reset_index(drop=True)


def evaluation_holdout_keys(
    keys,
    *,
    val_fraction: float = 0.05,
) -> set[str]:
    """Return the union of all evaluator validation keys."""
    holdout: set[str] = set()
    for seed in EVAL_SEEDS:
        _train, validation = split_keys(keys, seed=seed, val_fraction=val_fraction)
        holdout.update(map(str, validation))
    return holdout


def morgan_fingerprints(
    smiles_values,
    *,
    radius: int = FP_RADIUS,
    fp_bits: int = FP_BITS,
) -> np.ndarray:
    """Build a dense binary fingerprint matrix aligned with input SMILES."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius,
        fpSize=fp_bits,
    )
    output = np.zeros((len(smiles_values), fp_bits), dtype=np.uint8)
    for row, smiles in enumerate(smiles_values):
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            continue
        fingerprint = generator.GetFingerprint(molecule)
        DataStructs.ConvertToNumpyArray(fingerprint, output[row])
    return output


def _validation_metrics(
    model: FingerprintPredictor,
    embeddings: np.ndarray,
    targets: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
    pos_weight: float,
) -> dict:
    model.eval()
    losses = []
    similarities = []
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, device=device)
    )
    with torch.inference_mode():
        for start in range(0, len(embeddings), batch_size):
            stop = start + batch_size
            batch_x = torch.as_tensor(
                embeddings[start:stop],
                dtype=torch.float32,
                device=device,
            )
            batch_y = torch.as_tensor(
                targets[start:stop],
                dtype=torch.float32,
                device=device,
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = model(batch_x)
            logits = logits.float()
            losses.append(float(criterion(logits, batch_y)))
            similarities.extend(
                soft_tanimoto(torch.sigmoid(logits), batch_y).tolist()
            )
    model.train()
    return {
        "loss": float(np.mean(losses)),
        "tanimoto": float(np.mean(similarities)),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--embeddings", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--instrument", default="timsTOF")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hidden-dim", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--pos-weight", type=float, default=5.0)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--vram-limit-gib", type=float, default=4.0)
    parser.add_argument("--log-every", type=int, default=50)
    return parser.parse_args()


def train(args: argparse.Namespace) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training run")
    if not 0.0 < args.val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if args.vram_limit_gib <= 0:
        raise ValueError("vram_limit_gib must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    fraction = configure_cuda_memory_limit(args.vram_limit_gib)
    print(
        f"[fp-train] vram_cap={args.vram_limit_gib:.2f}GiB "
        f"fraction={fraction:.4f}",
        flush=True,
    )

    frame = pd.read_parquet(
        args.train,
        columns=["key", "smiles", "neutral_mass", "instrument"],
    )
    embeddings = np.load(args.embeddings, mmap_mode="r")
    molecules = build_molecule_table(
        frame,
        embeddings,
        instrument=args.instrument,
    )
    if not len(molecules):
        raise ValueError("no molecules for the requested instrument")
    holdout = evaluation_holdout_keys(
        molecules["key"],
        val_fraction=0.05,
    )
    training_pool = exclude_holdout_rows(molecules, holdout_keys=holdout)
    train_keys, val_keys = split_keys(
        training_pool["key"],
        seed=args.seed,
        val_fraction=args.val_fraction,
    )
    train_keys = set(map(str, train_keys))
    val_keys = set(map(str, val_keys))
    train_frame = training_pool.loc[
        training_pool["key"].astype(str).isin(train_keys)
    ].reset_index(drop=True)
    val_frame = training_pool.loc[
        training_pool["key"].astype(str).isin(val_keys)
    ].reset_index(drop=True)
    if set(train_frame["key"]) & set(val_frame["key"]):
        raise AssertionError("fingerprint train/validation keys overlap")
    if (set(train_frame["key"]) | set(val_frame["key"])) & holdout:
        raise AssertionError("evaluation holdout leaked into training")

    train_x = np.stack(train_frame["embedding"].tolist()).astype(np.float32)
    val_x = np.stack(val_frame["embedding"].tolist()).astype(np.float32)
    train_y = morgan_fingerprints(train_frame["smiles"].astype(str))
    val_y = morgan_fingerprints(val_frame["smiles"].astype(str))
    print(
        f"[fp-train] molecules={len(molecules):,} holdout={len(holdout):,} "
        f"train={len(train_frame):,} val={len(val_frame):,} "
        f"embedding_dim={train_x.shape[1]} fp_bits={FP_BITS}",
        flush=True,
    )

    model = FingerprintPredictor(
        embedding_dim=train_x.shape[1],
        hidden_dim=args.hidden_dim,
        fp_bits=FP_BITS,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(args.pos_weight, device=device)
    )
    config = {
        "train": str(args.train),
        "embeddings": str(args.embeddings),
        "instrument": args.instrument,
        "embedding_dim": int(train_x.shape[1]),
        "fp_bits": FP_BITS,
        "fp_radius": FP_RADIUS,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "pos_weight": args.pos_weight,
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "vram_limit_gib": args.vram_limit_gib,
        "eval_seeds": list(EVAL_SEEDS),
        "holdout_total": len(holdout),
        "train_rows": len(train_frame),
        "val_rows": len(val_frame),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(
        json.dumps(config, indent=1) + "\n",
        encoding="utf-8",
    )

    rng = np.random.default_rng(args.seed)
    metrics = []
    best_tanimoto = -math.inf
    start_time = time.time()
    for epoch in range(args.epochs):
        order = rng.permutation(len(train_frame))
        running = 0.0
        batches = 0
        model.train()
        for start in range(0, len(order), args.batch_size):
            rows = order[start : start + args.batch_size]
            batch_x = torch.as_tensor(
                train_x[rows],
                dtype=torch.float32,
                device=device,
            )
            batch_y = torch.as_tensor(
                train_y[rows],
                dtype=torch.float32,
                device=device,
            )
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            ):
                logits = model(batch_x)
            loss = criterion(logits.float(), batch_y)
            if not math.isfinite(float(loss)):
                raise FloatingPointError("non-finite fingerprint loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss)
            batches += 1
            if args.log_every and batches % args.log_every == 0:
                print(
                    f"[fp-train] epoch={epoch + 1} batch={batches} "
                    f"loss={running / batches:.5f} "
                    f"elapsed={time.time() - start_time:.0f}s "
                    f"vram={torch.cuda.max_memory_allocated() / 1024**3:.2f}GiB",
                    flush=True,
                )

        validation = _validation_metrics(
            model,
            val_x,
            val_y,
            batch_size=args.batch_size,
            device=device,
            pos_weight=args.pos_weight,
        )
        record = {
            "epoch": epoch + 1,
            "train_loss": running / max(batches, 1),
            "val_loss": validation["loss"],
            "val_tanimoto": validation["tanimoto"],
            "seconds": round(time.time() - start_time, 1),
            "vram_gib": round(
                torch.cuda.max_memory_allocated() / 1024**3,
                3,
            ),
        }
        metrics.append(record)
        print(f"[fp-train] {json.dumps(record)}", flush=True)
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config,
            "metrics": metrics,
            "epoch": epoch + 1,
        }
        torch.save(checkpoint, args.out / "last.pt")
        if validation["tanimoto"] > best_tanimoto:
            best_tanimoto = validation["tanimoto"]
            torch.save(checkpoint, args.out / "best.pt")
        (args.out / "metrics.json").write_text(
            json.dumps(metrics, indent=1) + "\n",
            encoding="utf-8",
        )

    return {
        "config": config,
        "metrics": metrics,
        "best_val_tanimoto": best_tanimoto,
        "seconds": round(time.time() - start_time, 1),
        "output": str(args.out),
    }


def main() -> None:
    report = train(_parse_args())
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
