"""Evaluate a trained spectrum fingerprint model on query spectra."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

try:
    from .train_spectrum_fp_predictor import (
        SpectrumFingerprintModel,
        build_metadata_block,
        build_peak_block,
    )
except ImportError:
    from train_spectrum_fp_predictor import (
        SpectrumFingerprintModel,
        build_metadata_block,
        build_peak_block,
    )


def fingerprint_quality(
    probabilities: np.ndarray,
    targets: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict:
    """Summarize soft and thresholded Morgan-fingerprint similarity."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if probabilities.shape != targets.shape:
        raise ValueError("probabilities and targets must have the same shape")
    if probabilities.ndim != 2:
        raise ValueError("fingerprint arrays must be 2-D")
    binary = (probabilities >= float(threshold)).astype(np.float64)
    soft_intersection = (probabilities * targets).sum(axis=1)
    soft_union = probabilities.sum(axis=1) + targets.sum(axis=1) - soft_intersection
    binary_intersection = (binary * targets).sum(axis=1)
    binary_union = binary.sum(axis=1) + targets.sum(axis=1) - binary_intersection
    soft = soft_intersection / np.clip(soft_union, 1e-12, None)
    binary_tanimoto = binary_intersection / np.clip(
        binary_union, 1e-12, None
    )
    return {
        "valid_rows": int(len(probabilities)),
        "soft_tanimoto_mean": float(soft.mean()),
        "soft_tanimoto_median": float(np.median(soft)),
        "binary_tanimoto_mean": float(binary_tanimoto.mean()),
        "binary_tanimoto_median": float(np.median(binary_tanimoto)),
        "predicted_positive_fraction_mean": float(binary.mean()),
        "target_positive_fraction_mean": float(targets.mean()),
    }


def _target_fingerprints(smiles_values, *, fp_bits: int) -> np.ndarray:
    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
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


def evaluate(
    checkpoint_path: Path,
    query_path: Path,
    embeddings_path: Path,
) -> dict:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    config = checkpoint["config"]
    query = pd.read_parquet(query_path).reset_index(drop=True)
    query = query.rename(
        columns={
            "ms2_mzs": "mz",
            "ms2_it": "intensity",
        }
    )
    if "collision_energy_ev" not in query:
        query["collision_energy_ev"] = 0.0
    embeddings = np.load(embeddings_path).astype(np.float32)
    if len(query) != len(embeddings):
        raise ValueError(
            f"query rows {len(query)} != embedding rows {len(embeddings)}"
        )
    peaks, mask = build_peak_block(
        query,
        max_peaks=int(config["max_peaks"]),
    )
    metadata = build_metadata_block(query)
    model = SpectrumFingerprintModel(
        embedding_dim=int(config["embedding_dim"]),
        fp_bits=int(config["fp_bits"]),
        hidden_dim=int(config["hidden_dim"]),
        dropout=float(config["dropout"]),
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()
    with torch.inference_mode():
        logits = model(
            torch.from_numpy(peaks),
            torch.from_numpy(mask),
            torch.from_numpy(metadata),
            torch.from_numpy(embeddings),
        )
        probabilities = torch.sigmoid(logits).numpy()
    targets = _target_fingerprints(
        query["smiles"],
        fp_bits=int(config["fp_bits"]),
    )
    quality = fingerprint_quality(probabilities, targets)
    quality.update(
        {
            "checkpoint": str(checkpoint_path),
            "query": str(query_path),
            "embeddings": str(embeddings_path),
            "rows": int(len(query)),
        }
    )
    return quality


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--query", required=True, type=Path)
    parser.add_argument("--embeddings", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = evaluate(args.checkpoint, args.query, args.embeddings)
    print(json.dumps(result, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(result, indent=1) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
