"""Measure fingerprint-based reranking of frozen Class-3 candidate lists."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_truth(path: str | Path) -> dict[str, str]:
    """Read a molecule-id to InChIKey14 mapping."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {str(key): str(value) for key, value in payload.items()}


def query_fingerprints(
    queries: pd.DataFrame,
    *,
    fp_bits: int = 2048,
) -> dict[str, np.ndarray]:
    """Build oracle Morgan fingerprints from query SMILES."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        fpSize=int(fp_bits),
    )
    output: dict[str, np.ndarray] = {}
    for index, row in enumerate(queries.itertuples(index=False)):
        molecule = Chem.MolFromSmiles(str(row.smiles))
        if molecule is None:
            raise ValueError(f"invalid query SMILES at row {index}")
        output[f"c3p{index:03d}"] = np.asarray(
            generator.GetFingerprint(molecule),
            dtype=np.uint8,
        )
    return output


def candidate_fingerprints(
    evidence: pd.DataFrame,
    *,
    fp_bits: int = 2048,
) -> dict[str, np.ndarray]:
    """Build Morgan fingerprints for unique candidate SMILES."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        fpSize=int(fp_bits),
    )
    output: dict[str, np.ndarray] = {}
    for smiles in evidence["smiles"].astype(str).drop_duplicates():
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            continue
        output[smiles] = np.asarray(
            generator.GetFingerprint(molecule),
            dtype=np.uint8,
        )
    return output


def predicted_query_fingerprints(
    queries: pd.DataFrame,
    embeddings_path: str | Path,
    checkpoint_path: str | Path,
    *,
    thresholds: list[float],
    device: str = "cpu",
) -> dict[str, dict[float, np.ndarray]]:
    """Predict binary query fingerprints from paired spectra and embeddings."""
    import torch

    try:
        from .train_fp_cond_generator import (
            predict_spectrum_fingerprint_probabilities,
        )
        from .train_spectrum_fp_predictor import SpectrumFingerprintModel
    except ImportError:
        from train_fp_cond_generator import (
            predict_spectrum_fingerprint_probabilities,
        )
        from train_spectrum_fp_predictor import SpectrumFingerprintModel

    resolved_device = torch.device(device)
    checkpoint = torch.load(
        checkpoint_path,
        map_location=resolved_device,
        weights_only=False,
    )
    config = checkpoint["config"]
    model = SpectrumFingerprintModel(
        embedding_dim=int(config["embedding_dim"]),
        fp_bits=int(config["fp_bits"]),
        hidden_dim=int(config["hidden_dim"]),
        dropout=float(config["dropout"]),
    )
    model.load_state_dict(checkpoint["model"])
    model = model.to(resolved_device).eval()
    embeddings = np.load(embeddings_path, mmap_mode="r")
    if len(embeddings) != len(queries):
        raise ValueError("query and embedding rows differ")
    probabilities = predict_spectrum_fingerprint_probabilities(
        model,
        config,
        queries,
        embeddings,
        device=resolved_device,
    )
    output: dict[str, dict[float, np.ndarray]] = {}
    for index in range(len(queries)):
        row = probabilities[index]
        output[f"c3p{index:03d}"] = {
            float(threshold): row > float(threshold)
            for threshold in thresholds
        }
    return output


def _rank_metrics(
    frame: pd.DataFrame,
    truth: dict[str, str],
    rank_column: str,
) -> dict:
    ranks: list[int | None] = []
    per_query: list[dict] = []
    for molecule_id, target in truth.items():
        group = frame.loc[frame["molecule_id"].astype(str) == molecule_id]
        ordered = group.sort_values(
            [rank_column, "baseline_rank", "candidate_key", "smiles"],
            kind="stable",
            na_position="last",
        )
        rank = next(
            (
                index
                for index, row in enumerate(ordered.itertuples(index=False), 1)
                if str(row.candidate_key) == str(target)
            ),
            None,
        )
        ranks.append(rank)
        per_query.append(
            {
                "molecule_id": molecule_id,
                "target": target,
                "rank": rank,
                "rr": 1.0 / rank if rank and rank <= 25 else 0.0,
            }
        )
    return {
        "molecules": len(ranks),
        "covered": int(sum(rank is not None and rank <= 25 for rank in ranks)),
        "coverage": float(
            sum(rank is not None and rank <= 25 for rank in ranks)
            / max(len(ranks), 1)
        ),
        "top1": float(
            sum(rank == 1 for rank in ranks) / max(len(ranks), 1)
        ),
        "mrr": float(
            np.mean(
                [
                    1.0 / rank
                    if rank is not None and rank <= 25
                    else 0.0
                    for rank in ranks
                ]
            )
            if ranks
            else 0.0
        ),
        "per_query": per_query,
    }


def rerank(
    evidence: pd.DataFrame,
    query_bits: dict[str, np.ndarray],
    candidate_bits: dict[str, np.ndarray],
    *,
    protect_leader: bool,
) -> pd.DataFrame:
    """Sort candidates by Tanimoto to a binary query fingerprint."""
    result = evidence.copy()
    result["fingerprint_tanimoto"] = 0.0
    for molecule_id, group in result.groupby("molecule_id", sort=False):
        bits = np.asarray(query_bits[molecule_id], dtype=bool).ravel()
        for index, row in group.iterrows():
            candidate = candidate_bits.get(str(row.smiles))
            if candidate is None:
                continue
            other = np.asarray(candidate, dtype=bool).ravel()
            intersection = float(np.logical_and(bits, other).sum())
            union = float(np.logical_or(bits, other).sum())
            result.at[index, "fingerprint_tanimoto"] = (
                intersection / union if union else 0.0
            )
    result["rerank_rank"] = 0
    for _, group in result.groupby("molecule_id", sort=False):
        ordered = group.sort_values(
            ["fingerprint_tanimoto", "baseline_rank", "candidate_key", "smiles"],
            ascending=[False, True, True, True],
            kind="stable",
        )
        if protect_leader:
            leader = group.sort_values(
                ["baseline_rank", "candidate_key", "smiles"],
                kind="stable",
            ).index[0]
            indices = [leader] + [
                index for index in ordered.index if index != leader
            ]
        else:
            indices = ordered.index.tolist()
        for rank, index in enumerate(indices, 1):
            result.at[index, "rerank_rank"] = rank
    return result


def run(
    evidence_path: str | Path,
    queries_path: str | Path,
    truth_path: str | Path,
    *,
    mode: str = "oracle",
    checkpoint: str | Path | None = None,
    embeddings: str | Path | None = None,
    thresholds: list[float] = (0.3, 0.4, 0.5),
    protect_leader: bool = False,
    fp_bits: int = 2048,
    device: str = "cpu",
) -> dict:
    evidence = pd.read_parquet(evidence_path)
    queries = pd.read_parquet(queries_path).reset_index(drop=True)
    truth = load_truth(truth_path)
    evidence["molecule_id"] = evidence["molecule_id"].astype(str)
    evidence["candidate_key"] = evidence["candidate_key"].astype(str)
    evidence["candidate_key"] = evidence["candidate_key"].fillna(
        evidence["smiles"].astype(str)
    )
    if len(queries) != len(truth):
        raise ValueError("query and truth rows differ")

    candidate_bits = candidate_fingerprints(evidence, fp_bits=fp_bits)
    if mode == "oracle":
        query_bits = query_fingerprints(queries, fp_bits=fp_bits)
        variants = {
            "oracle": rerank(
                evidence,
                query_bits,
                candidate_bits,
                protect_leader=protect_leader,
            )
        }
    elif mode == "predicted":
        if checkpoint is None or embeddings is None:
            raise ValueError("predicted mode requires checkpoint and embeddings")
        predicted = predicted_query_fingerprints(
            queries,
            embeddings,
            checkpoint,
            thresholds=list(thresholds),
            device=device,
        )
        variants = {}
        for threshold in thresholds:
            variants[str(threshold)] = rerank(
                evidence,
                {
                    molecule_id: values[float(threshold)]
                    for molecule_id, values in predicted.items()
                },
                candidate_bits,
                protect_leader=protect_leader,
            )
    else:
        raise ValueError(f"unknown mode: {mode!r}")

    baseline = evidence.copy()
    baseline["rerank_rank"] = baseline["baseline_rank"].astype(int)
    report = {
        "evidence": str(evidence_path),
        "queries": str(queries_path),
        "truth": str(truth_path),
        "mode": mode,
        "fp_bits": int(fp_bits),
        "protect_leader": bool(protect_leader),
        "baseline": _rank_metrics(baseline, truth, "rerank_rank"),
        "variants": {},
    }
    for name, frame in variants.items():
        report["variants"][name] = _rank_metrics(
            frame,
            truth,
            "rerank_rank",
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("oracle", "predicted"), default="oracle")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--thresholds", type=float, nargs="+", default=(0.3, 0.4, 0.5))
    parser.add_argument("--protect-leader", action="store_true")
    parser.add_argument("--fp-bits", type=int, default=2048)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    report = run(
        args.evidence,
        args.queries,
        args.truth,
        mode=args.mode,
        checkpoint=args.checkpoint,
        embeddings=args.embeddings,
        thresholds=list(args.thresholds),
        protect_leader=args.protect_leader,
        fp_bits=args.fp_bits,
        device=args.device,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = {
        name: {
            key: value
            for key, value in result.items()
            if key != "per_query"
        }
        for name, result in [("baseline", report["baseline"]), *report["variants"].items()]
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
