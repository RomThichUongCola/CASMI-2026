"""Build one test query per molecule with DreaMS base and adapted embeddings."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import resource
import sys

import numpy as np
import pandas as pd
import torch

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from .dreams_embed import load_embedding_model, preprocess_spectrum
    from .train_dreams_adapter import (
        _load_adapter_checkpoint,
        apply_adapter,
    )
except ImportError:
    from dreams_embed import load_embedding_model, preprocess_spectrum
    from train_dreams_adapter import _load_adapter_checkpoint, apply_adapter

from src.casmi.chem import neutral_mass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.clip(norms, 1e-12, None)


def aggregate_test_queries(
    frame: pd.DataFrame,
    embeddings: np.ndarray,
) -> tuple[pd.DataFrame, dict]:
    """Collapse spectrum rows to molecule rows without using any hidden labels."""
    required = {
        "molecule_id",
        "precursor_mz",
        "adduct",
        "ms2_mzs",
        "ms2_normalized_intensities",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"test table is missing columns: {missing}")
    values = np.asarray(embeddings, dtype=np.float32)
    if values.ndim != 2 or len(values) != len(frame):
        raise ValueError("embeddings must align with the test table")
    if not len(frame):
        raise ValueError("test table is empty")

    work = frame.reset_index(drop=True).copy()
    work["molecule_id"] = work["molecule_id"].astype(str)
    work["_embedding"] = list(values)
    masses = []
    for row in work.itertuples(index=False):
        value = neutral_mass(
            float(getattr(row, "precursor_mz")),
            str(getattr(row, "adduct")),
        )
        masses.append(value)
    work["_neutral_mass"] = masses
    work = work[
        work["_neutral_mass"].notna()
        & np.isfinite(work["_neutral_mass"].astype(float))
        & work["_neutral_mass"].astype(float).gt(0)
    ].copy()
    if not len(work):
        raise ValueError("no test spectra have a supported precursor/adduct")

    records = []
    mass_spreads = []
    for molecule_id, group in work.groupby("molecule_id", sort=True):
        masses = group["_neutral_mass"].to_numpy(dtype=np.float64)
        median_mass = float(np.median(masses))
        spread = float(masses.max() - masses.min())
        mass_spreads.append(spread)
        representative_index = max(
            group.index,
            key=lambda index: (
                len(getattr(work.loc[index], "ms2_mzs")),
                float(
                    getattr(work.loc[index], "ms2_normalized_intensities")[
                        np.argmax(
                            np.asarray(
                                getattr(
                                    work.loc[index],
                                    "ms2_normalized_intensities",
                                ),
                                dtype=np.float64,
                            )
                        )
                    ]
                ),
                str(index),
            ),
        )
        representative = work.loc[representative_index]
        records.append(
            {
                "molecule_id": molecule_id,
                "smiles": "",
                "neutral_mass": median_mass,
                "n_spectra": int(len(group)),
                "neutral_mass_spread_da": spread,
                "ms2_mzs": np.asarray(
                    representative["ms2_mzs"],
                    dtype=np.float32,
                ).copy(),
                "ms2_it": np.asarray(
                    representative["ms2_normalized_intensities"],
                    dtype=np.float32,
                ).copy(),
                "embedding": group["_embedding"].iloc[0],
            }
        )
    return pd.DataFrame(records), {
        "spectra": int(len(frame)),
        "supported_spectra": int(len(work)),
        "molecules": int(len(records)),
        "max_neutral_mass_spread_da": float(max(mass_spreads)),
        "median_neutral_mass_spread_da": float(np.median(mass_spreads)),
        "mass_spread_gt_0_02": int(sum(spread > 0.02 for spread in mass_spreads)),
    }


def _mean_embeddings_by_molecule(
    frame: pd.DataFrame,
    values: np.ndarray,
    molecule_ids: list[str],
) -> np.ndarray:
    work = frame.reset_index(drop=True)
    work["molecule_id"] = work["molecule_id"].astype(str)
    grouped_vectors = []
    for molecule_id in molecule_ids:
        selected = work["molecule_id"].eq(str(molecule_id)).to_numpy()
        matrix = np.asarray(values[selected], dtype=np.float32)
        mean = _normalize_rows(matrix).mean(axis=0)
        norm = float(np.linalg.norm(mean))
        if not math.isfinite(norm) or norm <= 1e-12:
            raise ValueError(f"zero mean embedding for {molecule_id}")
        grouped_vectors.append(mean / norm)
    return np.stack(grouped_vectors)


def build_test_queries(
    test_path: Path,
    *,
    model_path: Path,
    adapter_path: Path,
    output_dir: Path,
    device: str = "cpu",
    batch_size: int = 32,
    n_peaks: int = 100,
    max_molecules: int = 0,
) -> dict:
    frame = pd.read_parquet(
        test_path,
        columns=[
            "molecule_id",
            "precursor_mz",
            "adduct",
            "ms2_mzs",
            "ms2_normalized_intensities",
        ],
    )
    if max_molecules:
        keep = frame["molecule_id"].drop_duplicates().head(max_molecules)
        frame = frame[frame["molecule_id"].isin(keep)].reset_index(drop=True)
    if not len(frame):
        raise ValueError("test table is empty")
    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    model = load_embedding_model(model_path, device=device)
    if torch_device.type == "cuda":
        for module in model.modules():
            if hasattr(module, "_device"):
                module._device = torch_device

    base_rows = []
    with torch.inference_mode():
        for start in range(0, len(frame), batch_size):
            batch = frame.iloc[start : start + batch_size]
            arrays = [
                preprocess_spectrum(
                    row.ms2_mzs,
                    row.ms2_normalized_intensities,
                    float(row.precursor_mz),
                    n_peaks=n_peaks,
                )
                for row in batch.itertuples(index=False)
            ]
            tensor = torch.as_tensor(
                np.stack(arrays),
                dtype=torch.float32,
                device=torch_device,
            )
            base_rows.append(
                model(tensor).cpu().numpy().astype(np.float32)
            )
    base_spectrum = np.concatenate(base_rows, axis=0)
    adapter, _config = _load_adapter_checkpoint(
        adapter_path,
        device=torch_device,
    )
    adapted_spectrum = apply_adapter(
        adapter,
        base_spectrum,
        batch_size=batch_size,
        device=torch_device,
    )
    query_frame, audit = aggregate_test_queries(frame, base_spectrum)
    molecule_ids = query_frame["molecule_id"].astype(str).tolist()
    base_molecule = _mean_embeddings_by_molecule(
        frame,
        base_spectrum,
        molecule_ids,
    )
    adapted_molecule = _mean_embeddings_by_molecule(
        frame,
        adapted_spectrum,
        molecule_ids,
    )
    if not len(query_frame) == len(base_molecule) == len(adapted_molecule):
        raise AssertionError("base/adapted molecule orders differ")

    output_dir.mkdir(parents=True, exist_ok=True)
    query_path = output_dir / "queries.parquet"
    base_path = output_dir / "base_embeddings.npy"
    adapted_path = output_dir / "adapted_embeddings.npy"
    query_frame.drop(
        columns=["neutral_mass_spread_da"],
        errors="ignore",
    ).to_parquet(query_path, index=False)
    np.save(base_path, base_molecule.astype(np.float32))
    np.save(adapted_path, adapted_molecule.astype(np.float32))
    report = {
        "test": str(test_path),
        "model": str(model_path),
        "adapter": str(adapter_path),
        "device": device,
        "batch_size": int(batch_size),
        "n_peaks": int(n_peaks),
        "max_molecules": int(max_molecules),
        **audit,
        "files": {
            "queries": {
                "path": str(query_path),
                "sha256": _sha256(query_path),
            },
            "base_embeddings": {
                "path": str(base_path),
                "sha256": _sha256(base_path),
            },
            "adapted_embeddings": {
                "path": str(adapted_path),
                "sha256": _sha256(adapted_path),
            },
            "model": {
                "path": str(model_path),
                "sha256": _sha256(model_path),
            },
            "adapter": {
                "path": str(adapter_path),
                "sha256": _sha256(adapter_path),
            },
        },
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "peak_cuda_allocated_gib": (
            float(torch.cuda.max_memory_allocated() / 1024**3)
            if torch_device.type == "cuda"
            else 0.0
        ),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-peaks", type=int, default=100)
    parser.add_argument("--max-molecules", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_test_queries(
        args.test,
        model_path=args.model,
        adapter_path=args.adapter,
        output_dir=args.out,
        device=args.device,
        batch_size=args.batch_size,
        n_peaks=args.n_peaks,
        max_molecules=args.max_molecules,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
