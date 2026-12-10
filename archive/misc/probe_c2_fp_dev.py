"""Predict Morgan fingerprints for query spectra with a trained model.

Used as the leak-free scoring feature for the timsTOF Class-2 development set:
the checkpoint must have been trained with every dev key excluded.

Prints the checks that a constant-output model would fail, so a dead head is
visible in the log instead of being read as "no effect":

* mean predicted positive fraction (a dead head collapses to the base rate);
* number of distinct predicted fingerprints across queries;
* mean pairwise Hamming distance between predicted fingerprints.

Usage:
    python3 probe_c2_fp_dev.py --checkpoint out/best.pt \
        --query dev_query_spectra.parquet --out pred_probs.npy
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_spectrum_fp_predictor import (  # noqa: E402
    SpectrumFingerprintModel,
    build_metadata_block,
    build_peak_block,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--query", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--max-peaks", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = checkpoint["config"]
    model = SpectrumFingerprintModel(
        embedding_dim=int(config.get("embedding_dim", 0) or 0),
        fp_bits=int(config.get("fp_bits", 2048)),
        hidden_dim=int(config.get("hidden_dim", 512)),
        dropout=float(config.get("dropout", 0.15)),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    frame = pd.read_parquet(args.query).reset_index(drop=True)
    peaks, mask = build_peak_block(frame, max_peaks=args.max_peaks)
    metadata = build_metadata_block(frame)
    embedding_dim = int(config.get("embedding_dim", 0) or 0)
    embeddings = None
    if embedding_dim:
        if args.embeddings is None:
            raise ValueError("checkpoint needs --embeddings")
        embeddings = np.load(args.embeddings, mmap_mode="r")
        if len(embeddings) != len(frame):
            raise ValueError(
                f"embeddings rows {len(embeddings)} != query rows {len(frame)}"
            )

    probabilities = []
    with torch.no_grad():
        for start in range(0, len(frame), args.batch_size):
            stop = min(start + args.batch_size, len(frame))
            logits = model(
                torch.from_numpy(peaks[start:stop]).to(device),
                torch.from_numpy(mask[start:stop]).to(device),
                torch.from_numpy(metadata[start:stop]).to(device),
                None
                if embeddings is None
                else torch.as_tensor(
                    np.asarray(embeddings[start:stop], dtype=np.float32), device=device
                ),
            )
            probabilities.append(torch.sigmoid(logits).float().cpu().numpy())
    prob = np.concatenate(probabilities, axis=0).astype(np.float32)
    binary = (prob >= 0.5).astype(np.uint8)

    distinct = len({row.tobytes() for row in binary})
    if distinct > 1:
        sample = binary[:: max(1, len(binary) // 64)]
        pairwise = (sample[:, None, :] != sample[None, :, :]).mean(axis=2)
        hamming = float(pairwise[np.triu_indices(len(sample), k=1)].mean())
    else:
        hamming = 0.0

    np.save(args.out, prob)
    report = {
        "rows": int(len(frame)),
        "mean_predicted_positive_fraction": float(binary.mean()),
        "distinct_fingerprints": int(distinct),
        "mean_pairwise_hamming": hamming,
        "prob_mean": float(prob.mean()),
        "prob_std": float(prob.std()),
        "probe_passed": bool(distinct > 1 and hamming > 0.0),
    }
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
