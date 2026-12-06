"""Train a spectrum-to-Morgan-fingerprint model for Class-3 candidate ranking."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

try:
    from .prepare_gen_train import (
        collision_energy_mean,
        normalize_adduct,
        normalize_instrument,
    )
    from .train_fp_predictor import (
        evaluation_holdout_keys,
        morgan_fingerprints,
        soft_tanimoto,
    )
    from .train_gen_bf16 import (
        ADDUCTS,
        INSTRUMENTS,
        configure_cuda_memory_limit,
        split_keys,
    )
except ImportError:
    from prepare_gen_train import (
        collision_energy_mean,
        normalize_adduct,
        normalize_instrument,
    )
    from train_fp_predictor import (
        evaluation_holdout_keys,
        morgan_fingerprints,
        soft_tanimoto,
    )
    from train_gen_bf16 import (
        ADDUCTS,
        INSTRUMENTS,
        configure_cuda_memory_limit,
        split_keys,
    )


FP_BITS = 2048
FP_RADIUS = 2
METADATA_DIM = 6


def holdout_keys_from_queries(paths: list[Path]) -> set[str]:
    """Collect metric and source keys that must stay out of training."""
    output: set[str] = set()
    for path in paths:
        available = set(pq.ParquetFile(path).schema_arrow.names)
        columns = [
            column
            for column in ("key14", "source_key14", "key")
            if column in available
        ]
        if not columns:
            raise ValueError(
                f"{path} has none of key14, source_key14, key"
            )
        frame = pd.read_parquet(path, columns=columns)
        for column in columns:
            output.update(frame[column].dropna().astype(str))
    return output


def _as_float_array(values) -> np.ndarray:
    return np.asarray(values if values is not None else [], dtype=np.float64).ravel()


def build_peak_block(
    frame: pd.DataFrame,
    *,
    max_peaks: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert variable-length peak lists into a padded CNN input."""
    if max_peaks < 1:
        raise ValueError("max_peaks must be positive")
    required = {"mz", "intensity", "precursor_mz"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    peaks = np.zeros((len(frame), 3, max_peaks), dtype=np.float32)
    mask = np.zeros((len(frame), max_peaks), dtype=bool)
    for row, record in enumerate(frame.itertuples(index=False)):
        mz = _as_float_array(getattr(record, "mz", []))
        intensity = _as_float_array(getattr(record, "intensity", []))
        n = min(len(mz), len(intensity))
        mz, intensity = mz[:n], intensity[:n]
        valid = np.isfinite(mz) & np.isfinite(intensity)
        valid &= (mz > 0) & (intensity > 0)
        mz, intensity = mz[valid], intensity[valid]
        if not len(mz):
            continue
        if len(mz) > max_peaks:
            keep = np.argsort(-intensity, kind="stable")[:max_peaks]
            keep = keep[np.argsort(mz[keep], kind="stable")]
            mz, intensity = mz[keep], intensity[keep]
        precursor = float(getattr(record, "precursor_mz", 0.0) or 0.0)
        if not np.isfinite(precursor) or precursor <= 0:
            precursor = float(mz.max())
        max_intensity = float(intensity.max())
        peaks[row, 0, : len(mz)] = mz / max(precursor, 1.0)
        peaks[row, 1, : len(mz)] = intensity / max(max_intensity, 1e-12)
        peaks[row, 2, : len(mz)] = mz / 1000.0
        mask[row, : len(mz)] = True
    return peaks, mask


def build_metadata_block(frame: pd.DataFrame) -> np.ndarray:
    """Build compact inference-time metadata aligned with peak rows."""
    output = np.zeros((len(frame), METADATA_DIM), dtype=np.float32)
    for row, record in enumerate(frame.itertuples(index=False)):
        precursor = float(getattr(record, "precursor_mz", 0.0) or 0.0)
        neutral = float(getattr(record, "neutral_mass", 0.0) or 0.0)
        ce = collision_energy_mean(getattr(record, "collision_energy_ev", 0.0))
        adduct = normalize_adduct(getattr(record, "adduct", ""))
        instrument = normalize_instrument(getattr(record, "instrument", ""))
        n_peaks = len(_as_float_array(getattr(record, "mz", [])))
        output[row] = np.asarray(
            [
                neutral / 1000.0,
                precursor / 1000.0,
                min(max(ce, 0.0), 500.0) / 100.0,
                ADDUCTS.index(adduct) / max(len(ADDUCTS) - 1, 1)
                if adduct in ADDUCTS
                else 0.0,
                INSTRUMENTS.index(instrument) / max(len(INSTRUMENTS) - 1, 1)
                if instrument in INSTRUMENTS
                else 0.0,
                math.log1p(n_peaks) / math.log1p(128.0),
            ],
            dtype=np.float32,
        )
    return output


def select_embedding_rows(
    embeddings: np.ndarray,
    frame: pd.DataFrame,
) -> np.ndarray:
    """Select row-aligned embeddings using the original parquet row index."""
    if "_source_index" not in frame.columns:
        raise ValueError("frame must contain _source_index")
    indices = frame["_source_index"].to_numpy(dtype=np.int64)
    if len(indices) and (indices.min() < 0 or indices.max() >= len(embeddings)):
        raise IndexError("embedding source index is out of range")
    return np.asarray(embeddings[indices], dtype=np.float32)


def split_training_frame(
    frame: pd.DataFrame,
    *,
    holdout_keys: set[str],
    seed: int,
    val_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove evaluation keys, then split by molecule key."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    if "key" not in frame.columns:
        raise ValueError("missing columns: ['key']")
    filtered = frame.loc[
        ~frame["key"].astype(str).isin({str(key) for key in holdout_keys})
    ].reset_index(drop=True)
    keys = filtered["key"].astype(str).unique().tolist()
    if len(keys) < 2:
        raise ValueError("need at least two keys after holdout exclusion")
    train_keys, validation_keys = split_keys(
        keys,
        seed=seed,
        val_fraction=val_fraction,
    )
    train = filtered.loc[filtered["key"].astype(str).isin(set(train_keys))]
    validation = filtered.loc[
        filtered["key"].astype(str).isin(set(validation_keys))
    ]
    train = train.reset_index(drop=True)
    validation = validation.reset_index(drop=True)
    if set(train["key"]) & set(validation["key"]):
        raise AssertionError("training and validation keys overlap")
    if (set(train["key"]) | set(validation["key"])) & set(holdout_keys):
        raise AssertionError("evaluation holdout leaked into training")
    if not len(train) or not len(validation):
        raise ValueError("empty training or validation split")
    return train, validation


class SpectrumFingerprintModel(nn.Module):
    """Predict Morgan bits from peak tokens, metadata and optional embeddings."""

    def __init__(
        self,
        *,
        embedding_dim: int = 0,
        fp_bits: int = FP_BITS,
        hidden_dim: int = 512,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.peak_encoder = nn.Sequential(
            nn.Conv1d(3, 64, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(64, 128, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(128, 192, 3, padding=1),
            nn.GELU(),
        )
        self.metadata_encoder = nn.Sequential(
            nn.Linear(METADATA_DIM, 64),
            nn.GELU(),
            nn.LayerNorm(64),
        )
        fusion_dim = 192 * 2 + 64 + self.embedding_dim
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, fp_bits),
        )

    def forward(
        self,
        peaks: torch.Tensor,
        mask: torch.Tensor,
        metadata: torch.Tensor,
        embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        encoded = self.peak_encoder(peaks)
        mask_channel = mask.unsqueeze(1)
        valid = mask_channel.to(dtype=encoded.dtype)
        count = valid.sum(dim=2).clamp_min(1.0)
        mean = (encoded * valid).sum(dim=2) / count
        masked = encoded.masked_fill(~mask_channel, -1e4)
        high = masked.max(dim=2).values
        pieces = [mean, high, self.metadata_encoder(metadata)]
        if self.embedding_dim:
            if embeddings is None:
                raise ValueError("embeddings are required by this model")
            pieces.append(F.normalize(embeddings, dim=-1))
        return self.head(torch.cat(pieces, dim=-1))


def fingerprint_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    pos_weight: float,
) -> torch.Tensor:
    """Combine bit-wise BCE with a differentiable Tanimoto objective."""
    binary_loss = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        pos_weight=torch.full(
            (1,),
            float(pos_weight),
            dtype=logits.dtype,
            device=logits.device,
        ),
    )
    tanimoto = soft_tanimoto(torch.sigmoid(logits), targets).mean()
    return binary_loss + (1.0 - tanimoto)


def _validation_metrics(
    model: nn.Module,
    peaks: np.ndarray,
    mask: np.ndarray,
    metadata: np.ndarray,
    targets: np.ndarray,
    embeddings: np.ndarray | None,
    *,
    batch_size: int,
    device: torch.device,
    pos_weight: float,
) -> dict:
    model.eval()
    losses = []
    similarities = []
    with torch.inference_mode():
        for start in range(0, len(peaks), batch_size):
            stop = start + batch_size
            batch_peaks = torch.as_tensor(
                peaks[start:stop], dtype=torch.float32, device=device
            )
            batch_mask = torch.as_tensor(
                mask[start:stop], dtype=torch.bool, device=device
            )
            batch_metadata = torch.as_tensor(
                metadata[start:stop], dtype=torch.float32, device=device
            )
            batch_targets = torch.as_tensor(
                targets[start:stop], dtype=torch.float32, device=device
            )
            batch_embeddings = (
                torch.as_tensor(
                    embeddings[start:stop],
                    dtype=torch.float32,
                    device=device,
                )
                if embeddings is not None
                else None
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = model(
                    batch_peaks,
                    batch_mask,
                    batch_metadata,
                    batch_embeddings,
                )
            logits = logits.float()
            losses.append(
                float(
                    fingerprint_loss(
                        logits,
                        batch_targets,
                        pos_weight=pos_weight,
                    )
                )
            )
            similarities.extend(
                soft_tanimoto(torch.sigmoid(logits), batch_targets).tolist()
            )
    return {
        "loss": float(np.mean(losses)),
        "tanimoto": float(np.mean(similarities)),
    }


def _load_frame(
    path: Path,
    *,
    instrument: str,
    max_rows: int,
    seed: int,
) -> pd.DataFrame:
    columns = [
        "key",
        "smiles",
        "precursor_mz",
        "neutral_mass",
        "adduct",
        "collision_energy_ev",
        "instrument",
        "mz",
        "intensity",
    ]
    available = set(pq.ParquetFile(path).schema_arrow.names)
    columns = [name for name in columns if name in available]
    frame = pd.read_parquet(path, columns=columns)
    frame = frame.reset_index(drop=True)
    frame["_source_index"] = np.arange(len(frame), dtype=np.int64)
    if instrument:
        frame = frame.loc[
            frame["instrument"]
            .astype(str)
            .str.contains(instrument, case=False, na=False)
        ]
    frame = frame.loc[frame["mz"].map(len).gt(0)]
    frame = frame.reset_index(drop=True)
    if max_rows and len(frame) > max_rows:
        frame = frame.sample(n=max_rows, random_state=seed).reset_index(drop=True)
    return frame


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--instrument", default="timsTOF")
    parser.add_argument("--max-rows", type=int, default=50_000)
    parser.add_argument(
        "--holdout-query",
        action="append",
        type=Path,
        default=[],
        help="parquet query table whose metric/source keys must be excluded",
    )
    parser.add_argument("--max-peaks", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--pos-weight", type=float, default=5.0)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--init-encoder", type=Path, default=None,
        help="warm start peak/metadata encoders from a CLIP probe checkpoint")
    parser.add_argument("--vram-limit-gib", type=float, default=7.0)
    parser.add_argument("--log-every", type=int, default=100)
    return parser.parse_args()


def train(args: argparse.Namespace) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training run")
    if args.epochs < 1 or args.batch_size < 1 or args.max_rows < 2:
        raise ValueError("epochs, batch_size and max_rows must be positive")
    if args.max_peaks < 1 or args.vram_limit_gib <= 0:
        raise ValueError("max_peaks and vram_limit_gib must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    fraction = configure_cuda_memory_limit(args.vram_limit_gib)
    print(
        f"[spectrum-fp] vram_cap={args.vram_limit_gib:.2f}GiB "
        f"fraction={fraction:.4f} device={torch.cuda.get_device_name(0)}",
        flush=True,
    )

    frame = _load_frame(
        args.train,
        instrument=args.instrument,
        max_rows=args.max_rows,
        seed=args.seed,
    )
    if not len(frame):
        raise ValueError("no rows for the requested instrument")
    embedding_matrix = None
    if args.embeddings is not None:
        embedding_matrix = np.load(args.embeddings, mmap_mode="r")
        if embedding_matrix.ndim != 2:
            raise ValueError("embeddings must be a 2-D array")
    holdout = set(
        evaluation_holdout_keys(
            frame["key"].astype(str).unique(),
            val_fraction=args.val_fraction,
        )
    )
    holdout.update(holdout_keys_from_queries(args.holdout_query))
    train_frame, val_frame = split_training_frame(
        frame,
        holdout_keys=holdout,
        seed=args.seed,
        val_fraction=args.val_fraction,
    )
    train_peaks, train_mask = build_peak_block(
        train_frame,
        max_peaks=args.max_peaks,
    )
    val_peaks, val_mask = build_peak_block(val_frame, max_peaks=args.max_peaks)
    train_metadata = build_metadata_block(train_frame)
    val_metadata = build_metadata_block(val_frame)
    train_embeddings = (
        select_embedding_rows(embedding_matrix, train_frame)
        if embedding_matrix is not None
        else None
    )
    val_embeddings = (
        select_embedding_rows(embedding_matrix, val_frame)
        if embedding_matrix is not None
        else None
    )
    train_targets = morgan_fingerprints(
        train_frame["smiles"].astype(str),
        radius=FP_RADIUS,
        fp_bits=FP_BITS,
    )
    val_targets = morgan_fingerprints(
        val_frame["smiles"].astype(str),
        radius=FP_RADIUS,
        fp_bits=FP_BITS,
    )
    print(
        f"[spectrum-fp] rows={len(frame):,} holdout={len(holdout):,} "
        f"train={len(train_frame):,} val={len(val_frame):,} "
        f"peaks={args.max_peaks} fp_bits={FP_BITS}",
        flush=True,
    )

    model = SpectrumFingerprintModel(
        embedding_dim=(
            int(embedding_matrix.shape[1])
            if embedding_matrix is not None
            else 0
        ),
        fp_bits=FP_BITS,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    if args.init_encoder is not None:
        source = torch.load(args.init_encoder, map_location=device, weights_only=True)
        wanted = {
            name: value
            for name, value in source.items()
            if name.startswith("peak_encoder.") or name.startswith("metadata_encoder.")
        }
        missing, unexpected = model.load_state_dict(wanted, strict=False)
        loaded = len(wanted)
        print(
            f"[spectrum-fp] warm start: loaded {loaded} tensors from {args.init_encoder} "
            f"({len(missing)} missing, {len(unexpected)} unexpected)",
            flush=True,
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    config = {
        "train": str(args.train),
        "embeddings": str(args.embeddings) if args.embeddings else None,
        "embedding_dim": (
            int(embedding_matrix.shape[1])
            if embedding_matrix is not None
            else 0
        ),
        "instrument": args.instrument,
        "max_rows": args.max_rows,
        "max_peaks": args.max_peaks,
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
        "holdout_queries": [str(path) for path in args.holdout_query],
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
            batch_peaks = torch.as_tensor(
                train_peaks[rows], dtype=torch.float32, device=device
            )
            batch_mask = torch.as_tensor(
                train_mask[rows], dtype=torch.bool, device=device
            )
            batch_metadata = torch.as_tensor(
                train_metadata[rows], dtype=torch.float32, device=device
            )
            batch_targets = torch.as_tensor(
                train_targets[rows], dtype=torch.float32, device=device
            )
            batch_embeddings = (
                torch.as_tensor(
                    train_embeddings[rows],
                    dtype=torch.float32,
                    device=device,
                )
                if train_embeddings is not None
                else None
            )
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=True,
            ):
                logits = model(
                    batch_peaks,
                    batch_mask,
                    batch_metadata,
                    batch_embeddings,
                )
            loss = fingerprint_loss(
                logits.float(),
                batch_targets,
                pos_weight=args.pos_weight,
            )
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
                    f"[spectrum-fp] epoch={epoch + 1} batch={batches} "
                    f"loss={running / batches:.5f} "
                    f"elapsed={time.time() - start_time:.0f}s "
                    f"vram={torch.cuda.max_memory_allocated() / 1024**3:.2f}GiB",
                    flush=True,
                )

        validation = _validation_metrics(
            model,
            val_peaks,
            val_mask,
            val_metadata,
            val_targets,
            val_embeddings,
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
        print(f"[spectrum-fp] {json.dumps(record)}", flush=True)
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
