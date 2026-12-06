"""Evaluate fingerprint reranking on MassBank Class-3 candidate lists."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .eval_c3_fingerprint_rerank import (
        _rank_metrics,
        candidate_fingerprints,
        predicted_query_fingerprints,
        query_fingerprints,
        rerank,
    )
except ImportError:
    from eval_c3_fingerprint_rerank import (
        _rank_metrics,
        candidate_fingerprints,
        predicted_query_fingerprints,
        query_fingerprints,
        rerank,
    )


def load_candidate_rows(path: str | Path) -> list[dict]:
    """Read the rows payload from an analog-editing report."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload.get("rows") if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path} has no candidate rows")
    return rows


def build_candidate_evidence(
    rows: list[dict],
    *,
    candidate_field: str = "generated_top25",
    max_candidates: int = 25,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Turn ranked candidate lists into frozen evidence and truth mappings."""
    if max_candidates < 1:
        raise ValueError("max_candidates must be positive")

    evidence: list[dict] = []
    truth: dict[str, str] = {}
    for row_index, row in enumerate(rows):
        molecule_id = f"mb{row_index:03d}"
        target = row.get("metric_key", row.get("key"))
        if target is None:
            raise ValueError(f"candidate row {row_index} has no target key")
        truth[molecule_id] = str(target)

        candidates = row.get(candidate_field, [])
        if candidates is None:
            candidates = []
        if not isinstance(candidates, list):
            raise ValueError(f"{candidate_field} must be a list")
        seen: set[str] = set()
        for candidate in candidates:
            if len(seen) >= max_candidates:
                break
            key = candidate.get("key")
            smiles = candidate.get("smiles")
            if key is None or smiles is None:
                continue
            key = str(key)
            if key in seen:
                continue
            seen.add(key)
            evidence.append(
                {
                    "molecule_id": molecule_id,
                    "candidate_key": key,
                    "smiles": str(smiles),
                    "baseline_rank": len(seen),
                    "source_score": candidate.get("score"),
                }
            )

    columns = [
        "molecule_id",
        "candidate_key",
        "smiles",
        "baseline_rank",
        "source_score",
    ]
    return pd.DataFrame(evidence, columns=columns), truth


def _molecule_query_bits(
    values: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    return {
        f"mb{index:03d}": np.asarray(bits)
        for index, bits in enumerate(values.values())
    }


def _validate_alignment(
    queries: pd.DataFrame,
    rows: list[dict],
) -> None:
    if len(queries) != len(rows):
        raise ValueError(
            f"query rows {len(queries)} != candidate rows {len(rows)}"
        )
    if "key14" not in queries:
        raise ValueError("queries must contain key14")
    query_keys = queries["key14"].astype(str).tolist()
    raw_keys = [str(row.get("key")) for row in rows]
    metric_keys = [
        str(row.get("metric_key", row.get("key")))
        for row in rows
    ]
    if query_keys not in (raw_keys, metric_keys):
        raise ValueError("query rows and candidate rows are not aligned")


def evaluate(
    candidates_path: str | Path,
    queries_path: str | Path,
    *,
    candidate_field: str = "generated_top25",
    mode: str = "oracle",
    checkpoint: str | Path | None = None,
    embeddings: str | Path | None = None,
    thresholds: tuple[float, ...] = (0.3, 0.4, 0.5),
    protect_leader: bool = False,
    fp_bits: int = 2048,
    device: str = "cpu",
) -> dict:
    """Measure baseline and fingerprint-reranked MassBank candidate order."""
    rows = load_candidate_rows(candidates_path)
    queries = pd.read_parquet(queries_path).reset_index(drop=True)
    _validate_alignment(queries, rows)
    evidence, truth = build_candidate_evidence(
        rows,
        candidate_field=candidate_field,
    )
    candidate_bits = candidate_fingerprints(evidence, fp_bits=fp_bits)

    if mode == "oracle":
        source_bits = query_fingerprints(queries, fp_bits=fp_bits)
        variants = {
            "oracle": rerank(
                evidence,
                _molecule_query_bits(source_bits),
                candidate_bits,
                protect_leader=protect_leader,
            )
        }
    elif mode == "predicted":
        if checkpoint is None or embeddings is None:
            raise ValueError(
                "predicted mode requires checkpoint and embeddings"
            )
        predicted = predicted_query_fingerprints(
            queries,
            embeddings,
            checkpoint,
            thresholds=list(thresholds),
            device=device,
        )
        variants = {}
        for threshold in thresholds:
            source_bits = {
                molecule_id: values[float(threshold)]
                for molecule_id, values in predicted.items()
            }
            variants[str(threshold)] = rerank(
                evidence,
                _molecule_query_bits(source_bits),
                candidate_bits,
                protect_leader=protect_leader,
            )
    else:
        raise ValueError(f"unknown mode: {mode!r}")

    baseline = evidence.copy()
    baseline["rerank_rank"] = baseline["baseline_rank"].astype(int)
    return {
        "candidates": str(candidates_path),
        "queries": str(queries_path),
        "candidate_field": candidate_field,
        "mode": mode,
        "fp_bits": int(fp_bits),
        "protect_leader": bool(protect_leader),
        "baseline": _rank_metrics(baseline, truth, "rerank_rank"),
        "variants": {
            name: _rank_metrics(frame, truth, "rerank_rank")
            for name, frame in variants.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--queries", required=True, type=Path)
    parser.add_argument(
        "--candidate-field",
        default="generated_top25",
    )
    parser.add_argument(
        "--mode",
        choices=["oracle", "predicted"],
        default="oracle",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[0.3, 0.4, 0.5],
    )
    parser.add_argument("--protect-leader", action="store_true")
    parser.add_argument("--fp-bits", type=int, default=2048)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    report = evaluate(
        args.candidates,
        args.queries,
        candidate_field=args.candidate_field,
        mode=args.mode,
        checkpoint=args.checkpoint,
        embeddings=args.embeddings,
        thresholds=tuple(args.thresholds),
        protect_leader=args.protect_leader,
        fp_bits=args.fp_bits,
        device=args.device,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=1) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["baseline"], indent=1))
    for name, metrics in report["variants"].items():
        print(
            json.dumps(
                {
                    "variant": name,
                    "coverage": metrics["coverage"],
                    "top1": metrics["top1"],
                    "mrr": metrics["mrr"],
                }
            )
        )


if __name__ == "__main__":
    main()
