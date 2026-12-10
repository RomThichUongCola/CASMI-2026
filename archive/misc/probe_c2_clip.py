"""One-epoch CLIP probe: can a spectrum encoder be pulled onto a structure table?

This is the cheap gate before any paid contrastive run. It mirrors
``struct_contrast_loss`` in ``scripts/train_gen_bf16.py``: the spectrum side is a
normalized projection of the pooled peak memory plus metadata and (optionally)
DreaMS embeddings; the structure side is a free learnable ``nn.Embedding`` with
one row per InChIKey14. The loss is in-batch InfoNCE against ``log(batch)``.

Why a free table and not another head: the 2026-11-15 finding is that every
objective whose structure side is a function of the model itself has encoder
collapse as a stationary point. A per-structure table has no such fixed point.

The check that matters is the loss relative to ``log(batch_size)`` — chance is
``log(batch)``, so a loss that never leaves that value means the two towers are
not talking to each other, whatever the absolute number looks like.

Batches contain one spectrum per structure so in-batch negatives are true
negatives; several spectra of the same molecule in one batch would make the
labels wrong.

Usage:
    python3 probe_c2_clip.py --train fp_train_timstof_300k.parquet \
        --embeddings train300k_dreams.npy --epochs 1 --batch-size 128 \
        --dim 256 --out clip_probe.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_spectrum_fp_predictor import (  # noqa: E402
    build_metadata_block,
    build_peak_block,
)


class ClipProbe(nn.Module):
    def __init__(
        self,
        *,
        n_structures: int,
        embedding_dim: int = 0,
        dim: int = 256,
        hidden_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.peak_encoder = nn.Sequential(
            nn.Conv1d(3, 64, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(64, 128, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(128, 192, 3, padding=1),
            nn.GELU(),
        )
        self.metadata_encoder = nn.Sequential(
            nn.Linear(6, 64), nn.GELU(), nn.LayerNorm(64)
        )
        self.embedding_dim = embedding_dim
        self.embedding_encoder = (
            nn.Sequential(nn.Linear(embedding_dim, 256), nn.GELU(), nn.LayerNorm(256))
            if embedding_dim
            else None
        )
        fusion = 192 * 2 + 64 + (256 if embedding_dim else 0)
        self.head = nn.Sequential(
            nn.Linear(fusion, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )
        self.struct_emb = nn.Embedding(n_structures, dim)
        nn.init.normal_(self.struct_emb.weight, std=0.02)

    def encode(
        self,
        peaks: torch.Tensor,
        mask: torch.Tensor,
        metadata: torch.Tensor,
        embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        encoded = self.peak_encoder(peaks)
        valid = mask.unsqueeze(1).to(dtype=encoded.dtype)
        count = valid.sum(dim=2).clamp_min(1.0)
        mean = (encoded * valid).sum(dim=2) / count
        masked = encoded.masked_fill(~mask.unsqueeze(1), -1e4)
        high = masked.max(dim=2).values
        pieces = [mean, high, self.metadata_encoder(metadata)]
        if self.embedding_encoder is not None:
            if embeddings is None:
                raise ValueError("embeddings are required")
            pieces.append(self.embedding_encoder(F.normalize(embeddings, dim=-1)))
        return self.head(torch.cat(pieces, dim=-1))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--table-lr", type=float, default=3e-3)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=Path("clip_probe.json"))
    parser.add_argument("--save-encoder", type=Path)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    frame = pq.read_table(args.train).to_pandas()
    frame = frame.dropna(subset=["precursor_mz", "neutral_mass"]).reset_index(drop=True)
    keys = frame["key"].astype(str).to_numpy()
    uniq, indices = np.unique(keys, return_inverse=True)

    print(
        f"[clip] rows {len(frame):,} structures {len(uniq):,} device {device}",
        flush=True,
    )
    peaks, mask = build_peak_block(frame, max_peaks=128)
    metadata = build_metadata_block(frame)
    embeddings = None
    embedding_dim = 0
    if args.embeddings is not None:
        embeddings = np.load(args.embeddings, mmap_mode="r")
        if len(embeddings) != len(frame):
            raise ValueError(
                f"embeddings rows {len(embeddings)} != frame rows {len(frame)}"
            )
        embedding_dim = embeddings.shape[1]

    model = ClipProbe(
        n_structures=len(uniq), embedding_dim=embedding_dim, dim=args.dim
    ).to(device)
    parameters = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if not n.startswith("struct_emb.")
            ]
        },
        {"params": [model.struct_emb.weight], "lr": args.table_lr, "weight_decay": 0.0},
    ]
    optimiser = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-4)

    grouped: dict[int, list[int]] = {}
    for row, sid in enumerate(indices):
        grouped.setdefault(int(sid), []).append(row)
    all_sids = np.array(sorted(grouped))

    chance = math.log(args.batch_size)
    history = []
    for epoch in range(args.epochs):
        order = np.random.permutation(all_sids)
        batches = [
            order[i : i + args.batch_size]
            for i in range(0, len(order), args.batch_size)
        ]
        batches = [b for b in batches if len(b) == args.batch_size]
        if args.max_batches:
            batches = batches[: args.max_batches]
        for step, sids in enumerate(batches, start=1):
            rows = np.array(
                [grouped[int(s)][np.random.randint(len(grouped[int(s)]))] for s in sids]
            )
            peak_batch = torch.from_numpy(peaks[rows]).to(device)
            mask_batch = torch.from_numpy(mask[rows]).to(device)
            meta_batch = torch.from_numpy(metadata[rows]).to(device)
            embed_batch = (
                torch.as_tensor(
                    np.asarray(embeddings[rows], dtype=np.float32), device=device
                )
                if embeddings is not None
                else None
            )
            z = F.normalize(
                model.encode(peak_batch, mask_batch, meta_batch, embed_batch), dim=-1
            )
            g = F.normalize(
                model.struct_emb(torch.as_tensor(sids, device=device)), dim=-1
            )
            logits = z @ g.t() / args.temperature
            labels = torch.arange(len(sids), device=device)
            loss = F.cross_entropy(logits, labels)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            if step % args.log_every == 0 or step == 1:
                accuracy = float((logits.argmax(dim=1) == labels).float().mean())
                entry = {
                    "epoch": epoch + 1,
                    "step": step,
                    "loss": float(loss),
                    "chance": chance,
                    "gap": float(loss) - chance,
                    "retrieval_acc": accuracy,
                }
                history.append(entry)
                print(
                    f"[clip] epoch {epoch + 1} step {step} loss {float(loss):.4f} "
                    f"chance {chance:.4f} gap {float(loss) - chance:+.4f} "
                    f"acc {accuracy:.3f}",
                    flush=True,
                )

    if args.save_encoder is not None:
        torch.save(
            {
                name: value
                for name, value in model.state_dict().items()
                if not name.startswith("struct_emb.")
            },
            args.save_encoder,
        )
        print(f"[clip] encoder saved to {args.save_encoder}", flush=True)

    report = {
        "rows": int(len(frame)),
        "structures": int(len(uniq)),
        "batch_size": args.batch_size,
        "chance_log_batch": chance,
        "epochs": args.epochs,
        "embeddings": embedding_dim,
        "history": history,
        "first_loss": history[0]["loss"] if history else None,
        "last_loss": history[-1]["loss"] if history else None,
        "best_loss": min((h["loss"] for h in history), default=None),
        "best_retrieval_acc": max((h["retrieval_acc"] for h in history), default=None),
    }
    args.out.write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "chance_log_batch",
                    "first_loss",
                    "last_loss",
                    "best_loss",
                    "best_retrieval_acc",
                )
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
