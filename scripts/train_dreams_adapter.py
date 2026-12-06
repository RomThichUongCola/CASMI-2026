"""Train a structure-supervised adapter for DreaMS retrieval embeddings."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import time
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

try:
    from .train_fp_predictor import morgan_fingerprints
    from .train_gen_bf16 import configure_cuda_memory_limit, split_keys
except ImportError:
    from train_fp_predictor import morgan_fingerprints
    from train_gen_bf16 import configure_cuda_memory_limit, split_keys


class DreaMSRetrievalAdapter(nn.Module):
    """Residual adapter initialized as normalized identity."""

    def __init__(
        self,
        *,
        embedding_dim: int,
        hidden_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        if embedding_dim <= 0 or hidden_dim <= 0:
            raise ValueError("embedding_dim and hidden_dim must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.embedding_dim = int(embedding_dim)
        self.input_norm = nn.LayerNorm(embedding_dim)
        self.residual = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.residual_scale = nn.Parameter(torch.zeros(()))

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        if embeddings.ndim != 2:
            raise ValueError("embeddings must be 2-D")
        normalized = F.normalize(embeddings, dim=-1)
        update = self.residual(self.input_norm(normalized))
        return F.normalize(normalized + self.residual_scale * update, dim=-1)


def pairwise_tanimoto(fingerprints: torch.Tensor) -> torch.Tensor:
    """Return pairwise Tanimoto similarity for binary fingerprint rows."""
    if fingerprints.ndim != 2:
        raise ValueError("fingerprints must be 2-D")
    values = fingerprints.to(dtype=torch.float32)
    intersection = values @ values.T
    totals = values.sum(dim=1)
    union = totals[:, None] + totals[None, :] - intersection
    return intersection / union.clamp_min(1e-8)


def structural_alignment_loss(
    predicted_embeddings: torch.Tensor,
    fingerprints: torch.Tensor,
    *,
    hard_positive_weight: float = 4.0,
) -> torch.Tensor:
    """Align cosine geometry with pairwise Morgan Tanimoto geometry."""
    if predicted_embeddings.ndim != 2:
        raise ValueError("predicted_embeddings must be 2-D")
    if len(predicted_embeddings) < 2:
        return predicted_embeddings.sum() * 0.0
    if len(predicted_embeddings) != len(fingerprints):
        raise ValueError("embedding and fingerprint rows differ")
    if hard_positive_weight < 0:
        raise ValueError("hard_positive_weight must be non-negative")

    normalized = F.normalize(predicted_embeddings.float(), dim=-1)
    predicted_similarity = normalized @ normalized.T
    target_similarity = pairwise_tanimoto(fingerprints).to(
        device=predicted_embeddings.device
    )
    off_diagonal = ~torch.eye(
        len(predicted_embeddings),
        dtype=torch.bool,
        device=predicted_embeddings.device,
    )
    weights = 1.0 + float(hard_positive_weight) * target_similarity.square()
    difference = F.smooth_l1_loss(
        predicted_similarity,
        target_similarity,
        reduction="none",
        beta=0.1,
    )
    denominator = (weights * off_diagonal).sum().clamp_min(1e-8)
    return (difference * weights * off_diagonal).sum() / denominator


def select_one_row_per_key(
    frame: pd.DataFrame,
    *,
    seed: int,
) -> pd.DataFrame:
    """Select exactly one deterministic spectrum row for each molecule key."""
    if "key" not in frame.columns:
        raise ValueError("missing columns: ['key']")
    output = frame.copy()
    output["key"] = output["key"].astype(str)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(output))
    selected = (
        output.iloc[order]
        .drop_duplicates("key", keep="first")
        .sort_values("key", kind="stable")
        .reset_index(drop=True)
    )
    if selected["key"].duplicated().any():
        raise AssertionError("one-row-per-key selection produced duplicates")
    return selected


def load_query_keys(paths: Iterable[str | Path]) -> set[str]:
    """Load evaluation query keys from JSON or parquet artifacts."""
    keys: set[str] = set()
    for raw_path in paths:
        path = Path(raw_path)
        if path.suffix.lower() == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"{path} must contain a JSON object")
            values = data.get("query_keys")
            if values is None:
                raise ValueError(f"{path} has no query_keys field")
            keys.update(str(value) for value in values)
            continue
        if path.suffix.lower() in {".parquet", ".pq"}:
            frame = pd.read_parquet(path)
            for column in ("key14", "key"):
                if column in frame.columns:
                    keys.update(frame[column].dropna().astype(str))
                    break
            else:
                raise ValueError(f"{path} has no key14 or key column")
            continue
        raise ValueError(f"unsupported query-key artifact: {path}")
    return keys


def prepare_training_tables(
    frame: pd.DataFrame,
    *,
    excluded_keys: set[str],
    seed: int,
    val_fraction: float,
    max_train_keys: int = 0,
    max_val_keys: int = 0,
    max_gallery_keys: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build key-disjoint train/validation/gallery tables without excluded keys."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    if "key" not in frame.columns:
        raise ValueError("missing columns: ['key']")
    if any(value < 0 for value in (max_train_keys, max_val_keys, max_gallery_keys)):
        raise ValueError("maximum key counts must be non-negative")

    filtered = frame.copy().reset_index(drop=True)
    filtered["_source_index"] = np.arange(len(filtered), dtype=np.int64)
    filtered["key"] = filtered["key"].astype(str)
    excluded = {str(key) for key in excluded_keys}
    filtered = filtered.loc[~filtered["key"].isin(excluded)].reset_index(drop=True)
    if not len(filtered):
        raise ValueError("no rows remain after query-key exclusion")

    unique_keys = filtered["key"].drop_duplicates().tolist()
    train_keys, validation_keys = split_keys(
        unique_keys,
        seed=seed,
        val_fraction=val_fraction,
    )
    train_set = set(map(str, train_keys))
    validation_set = set(map(str, validation_keys))
    if train_set & validation_set:
        raise AssertionError("training and validation keys overlap")
    if (train_set | validation_set) & excluded:
        raise AssertionError("excluded query key leaked into training tables")

    selected = select_one_row_per_key(filtered, seed=seed)
    rng = np.random.default_rng(seed)
    train = selected.loc[selected["key"].isin(train_set)].reset_index(drop=True)
    validation = selected.loc[
        selected["key"].isin(validation_set)
    ].reset_index(drop=True)
    if max_train_keys and len(train) > max_train_keys:
        rows = np.sort(rng.choice(len(train), size=max_train_keys, replace=False))
        train = train.iloc[rows].reset_index(drop=True)
    if max_val_keys and len(validation) > max_val_keys:
        rows = np.sort(rng.choice(len(validation), size=max_val_keys, replace=False))
        validation = validation.iloc[rows].reset_index(drop=True)

    gallery_keys = set(train["key"].astype(str))
    if max_gallery_keys and len(gallery_keys) > max_gallery_keys:
        ordered = sorted(gallery_keys)
        rows = np.sort(
            rng.choice(len(ordered), size=max_gallery_keys, replace=False)
        )
        gallery_keys = {ordered[row] for row in rows}
    gallery = selected.loc[selected["key"].isin(gallery_keys)].reset_index(drop=True)

    if set(train["key"]) & set(validation["key"]):
        raise AssertionError("training and validation rows overlap")
    if set(gallery["key"]) & set(validation["key"]):
        raise AssertionError("validation key leaked into retrieval gallery")
    if not len(train) or not len(validation) or not len(gallery):
        raise ValueError("training, validation and gallery must be non-empty")
    return train, validation, gallery


def fit_adapter_arrays(
    train_embeddings: np.ndarray,
    train_fingerprints: np.ndarray,
    validation_embeddings: np.ndarray,
    validation_fingerprints: np.ndarray,
    validation_keys: list[str],
    gallery_embeddings: np.ndarray,
    gallery_fingerprints: np.ndarray,
    gallery_keys: list[str],
    *,
    output_dir: str | Path,
    epochs: int,
    batch_size: int,
    hidden_dim: int = 512,
    dropout: float = 0.1,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    seed: int = 2026,
    device: torch.device,
    vram_limit_gib: float = 0.0,
    log_every: int = 100,
) -> dict:
    """Train the adapter and select checkpoints by validation structural retrieval."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if lr <= 0 or weight_decay < 0:
        raise ValueError("lr must be positive and weight_decay non-negative")
    if vram_limit_gib < 0:
        raise ValueError("vram_limit_gib must be non-negative")
    train_embeddings = np.asarray(train_embeddings)
    validation_embeddings = np.asarray(validation_embeddings)
    gallery_embeddings = np.asarray(gallery_embeddings)
    train_fingerprints = np.asarray(train_fingerprints)
    validation_fingerprints = np.asarray(validation_fingerprints)
    gallery_fingerprints = np.asarray(gallery_fingerprints)
    if train_embeddings.ndim != 2 or validation_embeddings.ndim != 2:
        raise ValueError("embedding arrays must be 2-D")
    if train_embeddings.shape[1] != validation_embeddings.shape[1]:
        raise ValueError("train and validation embedding dimensions differ")
    if train_embeddings.shape[1] != gallery_embeddings.shape[1]:
        raise ValueError("train and gallery embedding dimensions differ")
    if len(train_embeddings) != len(train_fingerprints):
        raise ValueError("training embeddings and fingerprints differ")
    if len(validation_embeddings) != len(validation_fingerprints):
        raise ValueError("validation embeddings and fingerprints differ")
    if len(validation_embeddings) != len(validation_keys):
        raise ValueError("validation keys do not align")
    if len(gallery_embeddings) != len(gallery_fingerprints):
        raise ValueError("gallery embeddings and fingerprints differ")
    if len(gallery_embeddings) != len(gallery_keys):
        raise ValueError("gallery keys do not align")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        if vram_limit_gib:
            configure_cuda_memory_limit(vram_limit_gib)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "embedding_dim": int(train_embeddings.shape[1]),
        "hidden_dim": int(hidden_dim),
        "dropout": float(dropout),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "seed": int(seed),
        "vram_limit_gib": float(vram_limit_gib),
        "train_rows": int(len(train_embeddings)),
        "validation_rows": int(len(validation_embeddings)),
        "gallery_rows": int(len(gallery_embeddings)),
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=1) + "\n",
        encoding="utf-8",
    )

    model = DreaMSRetrievalAdapter(
        embedding_dim=train_embeddings.shape[1],
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(device)
    initial_state = copy.deepcopy(model.state_dict())
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    baseline = retrieval_fingerprint_metrics(
        validation_embeddings,
        gallery_embeddings,
        validation_fingerprints,
        gallery_fingerprints,
        query_keys=validation_keys,
        gallery_keys=gallery_keys,
        k=min(20, len(gallery_embeddings)),
    )

    best_metrics = dict(baseline)
    best_epoch = 0
    history: list[dict] = []
    start_time = time.time()
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        order = rng.permutation(len(train_embeddings))
        model.train()
        running = 0.0
        batches = 0
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            batch_embeddings = torch.as_tensor(
                train_embeddings[rows],
                dtype=torch.float32,
                device=device,
            )
            batch_fingerprints = torch.as_tensor(
                train_fingerprints[rows],
                dtype=torch.float32,
                device=device,
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                predicted = model(batch_embeddings)
            loss = structural_alignment_loss(
                predicted.float(),
                batch_fingerprints,
            )
            if not math.isfinite(float(loss.detach())):
                raise FloatingPointError("non-finite adapter loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss.detach())
            batches += 1
            if log_every and batches % log_every == 0:
                vram = (
                    torch.cuda.max_memory_allocated() / 1024**3
                    if device.type == "cuda"
                    else 0.0
                )
                print(
                    f"[dreams-adapter] epoch={epoch + 1} batch={batches} "
                    f"loss={running / batches:.6f} "
                    f"elapsed={time.time() - start_time:.0f}s "
                    f"vram={vram:.3f}GiB",
                    flush=True,
                )

        adapted_validation = apply_adapter(
            model,
            validation_embeddings,
            batch_size=batch_size,
            device=device,
        )
        adapted_gallery = apply_adapter(
            model,
            gallery_embeddings,
            batch_size=batch_size,
            device=device,
        )
        validation = retrieval_fingerprint_metrics(
            adapted_validation,
            adapted_gallery,
            validation_fingerprints,
            gallery_fingerprints,
            query_keys=validation_keys,
            gallery_keys=gallery_keys,
            k=min(20, len(gallery_embeddings)),
        )
        vram = (
            torch.cuda.max_memory_allocated() / 1024**3
            if device.type == "cuda"
            else 0.0
        )
        record = {
            "epoch": epoch + 1,
            "train_loss": running / max(batches, 1),
            "validation": validation,
            "topk_delta_vs_raw": (
                validation["topk_mean_tanimoto"]
                - baseline["topk_mean_tanimoto"]
            ),
            "seconds": round(time.time() - start_time, 1),
            "vram_gib": round(vram, 3),
        }
        history.append(record)
        print(f"[dreams-adapter] {json.dumps(record)}", flush=True)
        if (
            validation["topk_mean_tanimoto"]
            > best_metrics["topk_mean_tanimoto"]
        ):
            best_metrics = dict(validation)
            best_epoch = epoch + 1

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config,
            "baseline": baseline,
            "history": history,
            "epoch": epoch + 1,
            "best_epoch": best_epoch,
        }
        torch.save(checkpoint, output_dir / "last.pt")
        if best_epoch == epoch + 1:
            torch.save(checkpoint, output_dir / "best.pt")
        (output_dir / "metrics.json").write_text(
            json.dumps(history, indent=1) + "\n",
            encoding="utf-8",
        )

    if not (output_dir / "best.pt").exists():
        torch.save(
            {
                "model": initial_state,
                "config": config,
                "baseline": baseline,
                "history": history,
                "epoch": 0,
                "best_epoch": 0,
                "note": "no epoch beat raw retrieval; best is the initialized identity",
            },
            output_dir / "best.pt",
        )
    report = {
        "config": config,
        "baseline": baseline,
        "epochs": history,
        "best": {
            "epoch": best_epoch,
            "metrics": best_metrics,
            "improved": best_epoch > 0,
            "topk_delta_vs_raw": (
                best_metrics["topk_mean_tanimoto"]
                - baseline["topk_mean_tanimoto"]
            ),
        },
        "seconds": round(time.time() - start_time, 1),
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=1) + "\n",
        encoding="utf-8",
    )
    return report


def _normalized_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("embeddings must be 2-D")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.clip(norms, 1e-12, None)


def retrieval_fingerprint_metrics(
    query_embeddings: np.ndarray,
    gallery_embeddings: np.ndarray,
    query_fingerprints: np.ndarray,
    gallery_fingerprints: np.ndarray,
    *,
    query_keys: list[str],
    gallery_keys: list[str],
    k: int = 20,
    chunk_size: int = 2048,
) -> dict:
    """Measure structural Tanimoto of embedding-retrieved distinct keys."""
    queries = _normalized_rows(query_embeddings)
    gallery = _normalized_rows(gallery_embeddings)
    query_fps = np.asarray(query_fingerprints, dtype=np.float32)
    gallery_fps = np.asarray(gallery_fingerprints, dtype=np.float32)
    query_keys = [str(key) for key in query_keys]
    gallery_keys = [str(key) for key in gallery_keys]
    if len(queries) != len(query_fps) or len(queries) != len(query_keys):
        raise ValueError("query embeddings, fingerprints and keys differ")
    if len(gallery) != len(gallery_fps) or len(gallery) != len(gallery_keys):
        raise ValueError("gallery embeddings, fingerprints and keys differ")
    if queries.shape[1] != gallery.shape[1]:
        raise ValueError("query and gallery embedding dimensions differ")
    if query_fps.shape[1] != gallery_fps.shape[1]:
        raise ValueError("query and gallery fingerprint dimensions differ")
    if k <= 0 or chunk_size <= 0:
        raise ValueError("k and chunk_size must be positive")
    if not len(queries) or not len(gallery):
        raise ValueError("query and gallery must be non-empty")

    same_key_mask = np.asarray(
        [
            [query_key == gallery_key for gallery_key in gallery_keys]
            for query_key in query_keys
        ],
        dtype=bool,
    )
    top1 = []
    topk = []
    for start in range(0, len(queries), chunk_size):
        stop = min(start + chunk_size, len(queries))
        scores = queries[start:stop] @ gallery.T
        scores[same_key_mask[start:stop]] = -np.inf
        effective_k = min(k, max(len(gallery) - 1, 1))
        selected = np.argpartition(
            -scores,
            effective_k - 1,
            axis=1,
        )[:, :effective_k]
        selected_scores = np.take_along_axis(scores, selected, axis=1)
        order = np.argsort(-selected_scores, axis=1, kind="stable")
        selected = np.take_along_axis(selected, order, axis=1)

        for local_row, gallery_rows in enumerate(selected):
            query_fp = query_fps[start + local_row]
            candidates = gallery_fps[gallery_rows]
            intersection = (candidates * query_fp).sum(axis=1)
            union = candidates.sum(axis=1) + query_fp.sum() - intersection
            similarities = intersection / np.clip(union, 1e-8, None)
            if not len(similarities) or not np.isfinite(similarities[0]):
                continue
            top1.append(float(similarities[0]))
            topk.append(float(np.mean(similarities)))

    return {
        "n_queries": len(top1),
        "k": int(k),
        "top1_mean_tanimoto": float(np.mean(top1)) if top1 else 0.0,
        "top1_median_tanimoto": float(np.median(top1)) if top1 else 0.0,
        "topk_mean_tanimoto": float(np.mean(topk)) if topk else 0.0,
        "topk_hit_ge_0_5": float(np.mean(np.asarray(topk) >= 0.5))
        if topk
        else 0.0,
    }


def apply_adapter(
    model: nn.Module,
    embeddings: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Apply an adapter without modifying the source matrix."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    values = np.asarray(embeddings)
    if values.ndim != 2:
        raise ValueError("embeddings must be 2-D")
    output = np.empty(values.shape, dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            stop = min(start + batch_size, len(values))
            batch = torch.as_tensor(
                np.array(values[start:stop], dtype=np.float32, copy=True),
                dtype=torch.float32,
                device=device,
            )
            output[start:stop] = model(batch).cpu().numpy()
    return output


def export_adapted_embeddings(
    model: nn.Module,
    embeddings: np.ndarray,
    output_path: str | Path,
    *,
    batch_size: int,
    device: torch.device,
) -> Path:
    """Write chunked adapter output as a row-aligned float16 ``.npy`` file."""
    values = np.asarray(embeddings)
    if values.ndim != 2:
        raise ValueError("embeddings must be 2-D")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    target = np.lib.format.open_memmap(
        path,
        mode="w+",
        dtype=np.float16,
        shape=values.shape,
    )
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            stop = min(start + batch_size, len(values))
            batch = torch.as_tensor(
                np.array(values[start:stop], dtype=np.float32, copy=True),
                dtype=torch.float32,
                device=device,
            )
            target[start:stop] = model(batch).cpu().numpy()
    target.flush()
    del target
    return path


def _load_adapter_checkpoint(
    path: str | Path,
    *,
    device: torch.device,
) -> tuple[DreaMSRetrievalAdapter, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = checkpoint["config"]
    model = DreaMSRetrievalAdapter(
        embedding_dim=int(config["embedding_dim"]),
        hidden_dim=int(config["hidden_dim"]),
        dropout=float(config["dropout"]),
    )
    model.load_state_dict(checkpoint["model"])
    return model.to(device), config


def train_from_artifacts(
    *,
    train_path: str | Path,
    embeddings_path: str | Path,
    output_dir: str | Path,
    exclude_query_paths: Iterable[str | Path] = (),
    epochs: int = 10,
    batch_size: int = 512,
    hidden_dim: int = 512,
    dropout: float = 0.1,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    seed: int = 2026,
    val_fraction: float = 0.05,
    max_train_keys: int = 120_000,
    max_val_keys: int = 2_000,
    max_gallery_keys: int = 30_000,
    vram_limit_gib: float = 7.0,
    log_every: int = 100,
    device: torch.device | None = None,
    export_source_path: str | Path | None = None,
    apply_inputs: Iterable[tuple[str | Path, str | Path]] = (),
) -> dict:
    """Load aligned artifacts, train the adapter and optionally transform embeddings."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but unavailable")
    train_path = Path(train_path)
    embeddings_path = Path(embeddings_path)
    output_dir = Path(output_dir)
    available = set(pq.ParquetFile(train_path).schema_arrow.names)
    columns = [
        column
        for column in ("key", "smiles", "instrument", "source")
        if column in available
    ]
    frame = pd.read_parquet(train_path, columns=columns)
    embeddings = np.load(embeddings_path, mmap_mode="r")
    if embeddings.ndim != 2:
        raise ValueError("embeddings must be 2-D")
    if len(frame) != len(embeddings):
        raise ValueError("embedding and parquet rows differ")
    if "key" not in frame.columns or "smiles" not in frame.columns:
        raise ValueError("training table needs key and smiles columns")

    excluded = load_query_keys(exclude_query_paths)
    train, validation, gallery = prepare_training_tables(
        frame,
        excluded_keys=excluded,
        seed=seed,
        val_fraction=val_fraction,
        max_train_keys=max_train_keys,
        max_val_keys=max_val_keys,
        max_gallery_keys=max_gallery_keys,
    )
    train_indices = train["_source_index"].to_numpy(dtype=np.int64)
    validation_indices = validation["_source_index"].to_numpy(dtype=np.int64)
    gallery_indices = gallery["_source_index"].to_numpy(dtype=np.int64)
    train_x = np.asarray(embeddings[train_indices], dtype=np.float32)
    validation_x = np.asarray(embeddings[validation_indices], dtype=np.float32)
    gallery_x = np.asarray(embeddings[gallery_indices], dtype=np.float32)
    train_fps = morgan_fingerprints(train["smiles"].astype(str))
    validation_fps = morgan_fingerprints(validation["smiles"].astype(str))
    gallery_fps = morgan_fingerprints(gallery["smiles"].astype(str))
    print(
        "[dreams-adapter] "
        f"rows={len(frame):,} excluded={len(excluded):,} "
        f"train={len(train):,} validation={len(validation):,} "
        f"gallery={len(gallery):,}",
        flush=True,
    )

    report = fit_adapter_arrays(
        train_x,
        train_fps,
        validation_x,
        validation_fps,
        validation["key"].astype(str).tolist(),
        gallery_x,
        gallery_fps,
        gallery["key"].astype(str).tolist(),
        output_dir=output_dir,
        epochs=epochs,
        batch_size=batch_size,
        hidden_dim=hidden_dim,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        seed=seed,
        device=device,
        vram_limit_gib=vram_limit_gib,
        log_every=log_every,
    )
    model, _ = _load_adapter_checkpoint(output_dir / "best.pt", device=device)
    artifacts: dict[str, str] = {}
    if export_source_path is not None:
        source_output = export_adapted_embeddings(
            model,
            embeddings,
            export_source_path,
            batch_size=batch_size,
            device=device,
        )
        artifacts["source_embeddings"] = str(source_output)
    for index, (input_path, output_path) in enumerate(apply_inputs, start=1):
        values = np.load(input_path, mmap_mode="r")
        adapted_path = export_adapted_embeddings(
            model,
            values,
            output_path,
            batch_size=batch_size,
            device=device,
        )
        artifacts[f"applied_{index}"] = str(adapted_path)
    report.update(
        {
            "train_path": str(train_path),
            "embeddings_path": str(embeddings_path),
            "excluded_query_keys": len(excluded),
            "artifacts": artifacts,
            "checkpoint": str(output_dir / "best.pt"),
        }
    )
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=1) + "\n",
        encoding="utf-8",
    )
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--embeddings", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--exclude-query-json", action="append", type=Path, default=[])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--max-train-keys", type=int, default=120_000)
    parser.add_argument("--max-val-keys", type=int, default=2_000)
    parser.add_argument("--max-gallery-keys", type=int, default=30_000)
    parser.add_argument("--vram-limit-gib", type=float, default=7.0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--export-source", type=Path)
    parser.add_argument(
        "--apply",
        action="append",
        nargs=2,
        metavar=("INPUT_NPY", "OUTPUT_NPY"),
        type=Path,
        default=[],
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = train_from_artifacts(
        train_path=args.train,
        embeddings_path=args.embeddings,
        output_dir=args.out,
        exclude_query_paths=args.exclude_query_json,
        epochs=args.epochs,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        val_fraction=args.val_fraction,
        max_train_keys=args.max_train_keys,
        max_val_keys=args.max_val_keys,
        max_gallery_keys=args.max_gallery_keys,
        vram_limit_gib=args.vram_limit_gib,
        log_every=args.log_every,
        device=torch.device(args.device),
        export_source_path=args.export_source,
        apply_inputs=args.apply,
    )
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()

