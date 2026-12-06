"""Run FIDDLE-timsTOF formula inference on a JSON spectrum file.

Each input record needs id, mz_array, intensity_array, precursor_mz, and adduct.
Truth formulas are optional and are used only to summarize ranks afterward.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

SUPPORTED_TIMSTOF_ADDUCTS = {
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[2M+H]+",
    "[2M-H]-",
    "[M+H-H2O]+",
    "[M-H2O+H]+",
    "[M-H-H2O]-",
    "[M-H2O-H]-",
    "[M+CH2O2-H]-",
}
PREDICTION_ERRORS = (KeyError, OSError, RuntimeError, ValueError)


def canonical_formula(value: object) -> str:
    return str(value or "").replace(" ", "").strip()


def spectrum_is_encodable(record: dict[str, Any]) -> bool:
    if str(record.get("adduct") or "") not in SUPPORTED_TIMSTOF_ADDUCTS:
        return False
    try:
        mz = np.asarray(record.get("mz_array"), dtype=float)
        intensity = np.asarray(record.get("intensity_array"), dtype=float)
    except (TypeError, ValueError):
        return False
    if mz.ndim != 1 or intensity.ndim != 1 or len(mz) != len(intensity):
        return False
    valid = (
        np.isfinite(mz)
        & np.isfinite(intensity)
        & (mz >= 50)
        & (mz <= 1500)
        & (intensity > 0)
    )
    return int(valid.sum()) >= 5


def summarize_formula_results(
    *,
    records: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    top_k: int = 25,
) -> dict[str, Any]:
    truth = {
        str(record["id"]): canonical_formula(record.get("truth_formula"))
        for record in records
    }
    observed = {
        str(prediction["id"]): prediction.get("candidates") or []
        for prediction in predictions
    }
    ranks: dict[str, int | None] = {}
    for spectrum_id, target in truth.items():
        rank = None
        if target:
            for index, candidate in enumerate(observed.get(spectrum_id, []), start=1):
                if canonical_formula(candidate.get("formula")) == target:
                    rank = index
                    break
        ranks[spectrum_id] = rank

    finite = [rank for rank in ranks.values() if rank is not None]
    count = len(records)

    def at_k(k: int) -> float:
        return float(sum(rank <= k for rank in finite) / count) if count else 0.0

    return {
        "queries": count,
        "predicted": len(observed),
        "truth_formula_found": len(finite),
        "formula_coverage": float(len(finite) / count) if count else 0.0,
        "top1": at_k(1),
        "top3": at_k(3),
        "top5": at_k(5),
        f"top{top_k}": at_k(top_k),
        f"mrr@{top_k}": float(
            sum(1.0 / rank for rank in finite if rank <= top_k) / count
        )
        if count
        else 0.0,
    }


def predict_records(
    records: list[dict[str, Any]],
    *,
    config_path: Path,
    tcn_checkpoint: Path,
    rescore_checkpoint: Path,
    device: str,
    batch_size: int,
    top_k: int,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    from msfiddle.api import MsFiddlePredictor

    predictor = MsFiddlePredictor(
        instrument_type="timstof",
        device=device,
        no_cuda=device == "cpu",
        config_path=config_path,
        resume_path=tcn_checkpoint,
        rescore_resume_path=rescore_checkpoint,
        download_models=False,
        batch_size=batch_size,
        verbose=True,
    )
    predictions: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    encodable = []
    for record in records:
        if spectrum_is_encodable(record):
            encodable.append(record)
        else:
            errors.append(
                {
                    "id": str(record.get("id") or ""),
                    "error": "unsupported adduct or fewer than five valid peaks",
                }
            )
    for start in range(0, len(encodable), batch_size):
        batch = encodable[start : start + batch_size]
        try:
            predictions.extend(
                predictor.predict_batch(
                    batch,
                    top_k=top_k,
                    batch_size=batch_size,
                )
            )
        except PREDICTION_ERRORS:
            for record in batch:
                try:
                    result = predictor.predict_batch(
                        [record],
                        top_k=top_k,
                        batch_size=1,
                    )
                    predictions.extend(result)
                except PREDICTION_ERRORS as exc:
                    errors.append(
                        {
                            "id": str(record.get("id") or ""),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
    return predictions, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tcn-checkpoint", type=Path, required=True)
    parser.add_argument("--rescore-checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=25)
    args = parser.parse_args()

    records = json.loads(args.input.read_text(encoding="utf-8"))
    predictions, errors = predict_records(
        records,
        config_path=args.config,
        tcn_checkpoint=args.tcn_checkpoint,
        rescore_checkpoint=args.rescore_checkpoint,
        device=args.device,
        batch_size=max(int(args.batch_size), 1),
        top_k=max(int(args.top_k), 1),
    )
    summary = summarize_formula_results(
        records=records,
        predictions=predictions,
        top_k=args.top_k,
    )
    payload = {
        "input": str(args.input),
        "summary": summary,
        "errors": errors,
        "predictions": predictions,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
