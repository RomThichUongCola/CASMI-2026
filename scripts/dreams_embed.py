"""Compute DreaMS embeddings for spectra stored in a Parquet table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

N_HIGHEST_PEAKS = 100
PRECURSOR_INTENSITY = 1.1


def preprocess_spectrum(
    mzs,
    intensities,
    precursor_mz: float,
    n_peaks: int = N_HIGHEST_PEAKS,
) -> np.ndarray:
    """Match DreaMS' high-form preprocessing: top peaks, normalize, add precursor."""
    mz = np.asarray(mzs, dtype=np.float64)
    intensity = np.asarray(intensities, dtype=np.float64)
    if mz.shape != intensity.shape:
        raise ValueError("m/z and intensity lengths differ")
    valid = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
    mz, intensity = mz[valid], intensity[valid]
    if len(mz):
        keep = np.argsort(-intensity, kind="stable")[:n_peaks]
        mz, intensity = mz[keep], intensity[keep]
        order = np.argsort(mz, kind="stable")
        mz, intensity = mz[order], intensity[order]
        intensity = intensity / intensity.max()
    out = np.zeros((n_peaks + 1, 2), dtype=np.float32)
    out[0] = (float(precursor_mz), PRECURSOR_INTENSITY)
    if len(mz):
        out[1 : len(mz) + 1, 0] = mz
        out[1 : len(mz) + 1, 1] = intensity
    return out


def align_backbone_state_dict(
    source: dict,
    target: dict,
) -> tuple[dict, list[str], list[str]]:
    """Strip checkpoint wrappers and keep tensors whose names exist in the target."""
    aligned = {}
    unexpected = []
    shape_mismatch = []
    target_keys = set(target)
    for raw_key, value in source.items():
        key = str(raw_key)
        for prefix in ("model.backbone.", "backbone."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
                break
        if key not in target_keys:
            unexpected.append(str(raw_key))
            continue
        if tuple(value.shape) != tuple(target[key].shape):
            shape_mismatch.append(str(raw_key))
            continue
        aligned[key] = value
    missing = sorted(target_keys - set(aligned))
    return aligned, missing, unexpected + shape_mismatch


def load_embedding_model(
    model_path: Path,
    *,
    device: str,
    backbone_checkpoint: Path | None = None,
):
    """Load the TorchScript encoder, optionally replacing its backbone weights."""
    import torch

    model = torch.jit.load(str(model_path), map_location=device).eval()
    if backbone_checkpoint is None:
        return model
    checkpoint = torch.load(
        backbone_checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    source = checkpoint.get("state_dict", checkpoint)
    target = model.backbone.state_dict()
    aligned, missing, unexpected = align_backbone_state_dict(source, target)
    if not aligned:
        raise ValueError("fine-tuned checkpoint has no matching backbone tensors")
    model.backbone.load_state_dict(aligned, strict=False)
    print(
        f"[dreams] loaded fine-tuned backbone tensors={len(aligned)} "
        f"missing={len(missing)} unexpected={len(unexpected)}",
        flush=True,
    )
    return model


def embed_table(
    model_path: Path,
    parquet_path: Path,
    out_path: Path,
    batch_size: int = 64,
    n_peaks: int = N_HIGHEST_PEAKS,
    device: str | None = None,
    dtype: str = "float32",
    id_column: str | None = None,
    backbone_checkpoint: Path | None = None,
) -> dict:
    import pandas as pd
    import torch

    frame = pd.read_parquet(parquet_path)
    mz_column = "ms2_mzs" if "ms2_mzs" in frame else "mz"
    intensity_column = "ms2_it" if "ms2_it" in frame else "intensity"
    required = {mz_column, intensity_column, "precursor_mz"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if dtype not in {"float16", "float32"}:
        raise ValueError(f"unsupported dtype: {dtype}")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_embedding_model(
        model_path,
        device=device,
        backbone_checkpoint=backbone_checkpoint,
    )
    if device != "cpu":
        # The exported DreaMS submodules keep normalization tensors on the
        # original CPU device unless their device attributes are moved too.
        for module in model.modules():
            if hasattr(module, "_device"):
                module._device = torch.device(device)
    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(frame), batch_size):
            batch = frame.iloc[start : start + batch_size]
            arrays = [
                preprocess_spectrum(
                    getattr(row, mz_column),
                    getattr(row, intensity_column),
                    float(row.precursor_mz),
                    n_peaks=n_peaks,
                )
                for row in batch.itertuples(index=False)
            ]
            tensor = torch.as_tensor(
                np.stack(arrays), dtype=torch.float32, device=device
            )
            if backbone_checkpoint is None:
                output = model(tensor)
            else:
                output = model.backbone(tensor)[:, 0, :]
            embeddings.append(output.cpu().numpy().astype(dtype))
            batch_index = start // batch_size
            if batch_index == 0 or batch_index % 50 == 0:
                print(
                    f"[dreams] {min(start + batch_size, len(frame)):,}/{len(frame):,}",
                    flush=True,
                )
    matrix = np.concatenate(embeddings, axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, matrix)
    id_col = id_column or (
        "accession" if "accession" in frame else "key14" if "key14" in frame else None
    )
    ids = (
        frame[id_col].astype(str).tolist()
        if id_col
        else list(map(str, range(len(frame))))
    )
    out_path.with_suffix(".ids.json").write_text(
        json.dumps(ids, indent=1) + "\n",
        encoding="utf-8",
    )
    return {
        "rows": len(frame),
        "dim": int(matrix.shape[1]),
        "dtype": str(matrix.dtype),
        "device": device,
        "out": str(out_path),
        "backbone_checkpoint": (
            str(backbone_checkpoint) if backbone_checkpoint is not None else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-peaks", type=int, default=N_HIGHEST_PEAKS)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float32")
    parser.add_argument("--id-column")
    parser.add_argument("--backbone-checkpoint", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            embed_table(
                args.model,
                args.parquet,
                args.out,
                batch_size=args.batch_size,
                n_peaks=args.n_peaks,
                device=args.device,
                dtype=args.dtype,
                id_column=args.id_column,
                backbone_checkpoint=args.backbone_checkpoint,
            ),
            indent=1,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
