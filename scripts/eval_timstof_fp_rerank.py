"""Evaluate fingerprint-model reranking on the key-disjoint timsTOF split."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import DataStructs

try:
    from .diagnose_dreams_retrieval import top_k_cosine
    from .eval_gen_candidate_coverage import (
        build_molecule_table,
        split_molecules_by_key,
    )
    from .eval_timstof_analog_editing import (
        _evaluate_query_with_parents,
        _fingerprint,
        summarize_analog_editing,
    )
    from .train_spectrum_fp_predictor import (
        SpectrumFingerprintModel,
        build_metadata_block,
        build_peak_block,
    )
    from src.casmi.analog import (
        binary_tanimoto,
        build_spectrum_lookup,
        rerank_parent_candidates,
    )
    from src.casmi.fragment_edit import FragmentVocabulary
    from src.casmi.validation import paired
    from src.casmi.metrics import reciprocal_rank
except ImportError:
    from diagnose_dreams_retrieval import top_k_cosine
    from eval_gen_candidate_coverage import (
        build_molecule_table,
        split_molecules_by_key,
    )
    from eval_timstof_analog_editing import (
        _evaluate_query_with_parents,
        _fingerprint,
        summarize_analog_editing,
    )
    from train_spectrum_fp_predictor import (
        SpectrumFingerprintModel,
        build_metadata_block,
        build_peak_block,
    )
    from casmi.analog import (
        binary_tanimoto,
        build_spectrum_lookup,
        rerank_parent_candidates,
    )
    from casmi.fragment_edit import FragmentVocabulary
    from casmi.validation import paired
    from casmi.metrics import reciprocal_rank


def _load_fingerprint_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[SpectrumFingerprintModel, dict]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    config = checkpoint["config"]
    model = SpectrumFingerprintModel(
        embedding_dim=int(config["embedding_dim"]),
        fp_bits=int(config["fp_bits"]),
        hidden_dim=int(config["hidden_dim"]),
        dropout=float(config["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, config


def _query_rows_for_model(
    frame: pd.DataFrame,
    query_keys: list[str],
    *,
    instrument: str,
) -> pd.DataFrame:
    """Pick one raw spectrum per query key for the model input."""
    required = {
        "key",
        "precursor_mz",
        "neutral_mass",
        "adduct",
        "collision_energy_ev",
        "instrument",
        "mz",
        "intensity",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns for fingerprint model: {sorted(missing)}")
    instrument_rows = frame.loc[
        frame["instrument"]
        .astype(str)
        .str.contains(str(instrument), case=False, na=False)
    ]
    by_key = (
        instrument_rows.drop_duplicates("key", keep="first")
        .set_index("key")
        .reindex([str(key) for key in query_keys])
    )
    if by_key.isna().any().any():
        missing_keys = by_key.index[by_key.isna().any(axis=1)].tolist()
        raise ValueError(f"missing query spectra: {missing_keys[:3]}")
    return by_key.reset_index()


def _predict_query_fingerprints(
    model: SpectrumFingerprintModel,
    config: dict,
    query_rows: pd.DataFrame,
    query_embeddings: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    peaks, mask = build_peak_block(
        query_rows,
        max_peaks=int(config["max_peaks"]),
    )
    metadata = build_metadata_block(query_rows)
    with torch.inference_mode():
        logits = model(
            torch.as_tensor(peaks, dtype=torch.float32, device=device),
            torch.as_tensor(mask, dtype=torch.bool, device=device),
            torch.as_tensor(metadata, dtype=torch.float32, device=device),
            torch.as_tensor(
                query_embeddings,
                dtype=torch.float32,
                device=device,
            ),
        )
        probabilities = torch.sigmoid(logits).cpu().numpy()
    return probabilities, (probabilities >= 0.5).astype(np.uint8)


def _rdkit_fp_array(smiles: str) -> np.ndarray | None:
    fingerprint = _fingerprint(smiles)
    if fingerprint is None:
        return None
    output = np.zeros(2048, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fingerprint, output)
    return output


def _parent_metric(
    query_smiles: str,
    parent_indices,
    gallery,
    fp_cache: dict[int, np.ndarray | None],
) -> float:
    query_fp = _rdkit_fp_array(query_smiles)
    if query_fp is None:
        return 0.0
    values = []
    for index in np.asarray(parent_indices, dtype=np.int64):
        index = int(index)
        if index not in fp_cache:
            fp_cache[index] = _rdkit_fp_array(str(gallery.iloc[index]["smiles"]))
        parent_fp = fp_cache[index]
        if parent_fp is not None:
            values.append(binary_tanimoto(query_fp, parent_fp))
    return max(values, default=0.0)


def _parse_weights(value: str) -> list[float]:
    weights = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        weight = float(item)
        if not 0.0 <= weight <= 1.0:
            raise ValueError(f"fingerprint weight out of range: {weight}")
        if weight not in weights:
            weights.append(weight)
    if not weights:
        raise ValueError("at least one fingerprint weight is required")
    return weights


def _paired_report(
    variant_rows: list[dict],
    baseline_rows: list[dict],
    *,
    n_boot: int,
    seed: int,
) -> dict:
    baseline = {str(row["key"]): row for row in baseline_rows}
    keys = [str(row["key"]) for row in variant_rows]
    missing = [key for key in keys if key not in baseline]
    if missing:
        raise ValueError(f"baseline misses {len(missing)} query keys")
    rr_variant = np.asarray(
        [reciprocal_rank(row.get("generated_rank")) for row in variant_rows],
        dtype=np.float64,
    )
    rr_base = np.asarray(
        [reciprocal_rank(baseline[key].get("generated_rank")) for key in keys],
        dtype=np.float64,
    )
    recall_variant = np.asarray(
        [
            row.get("generated_rank") is not None
            and row["generated_rank"] <= 25
            for row in variant_rows
        ],
        dtype=np.float64,
    )
    recall_base = np.asarray(
        [
            baseline[key].get("generated_rank") is not None
            and baseline[key]["generated_rank"] <= 25
            for key in keys
        ],
        dtype=np.float64,
    )
    return paired(
        {
            "n": len(keys),
            "rr": rr_variant,
            "cls": np.zeros(len(keys), dtype=np.int8),
        },
        {
            "n": len(keys),
            "rr": rr_base,
            "cls": np.zeros(len(keys), dtype=np.int8),
        },
        n_boot=n_boot,
        seed=seed,
    ) | {
        "recall25_delta": float(recall_variant.mean() - recall_base.mean()),
        "recall25_variant": float(recall_variant.mean()),
        "recall25_baseline": float(recall_base.mean()),
    }


def _build_variant_indices(
    query_position: int,
    query: pd.Series,
    parent_indices: np.ndarray,
    parent_scores: np.ndarray,
    fingerprint_scores: np.ndarray,
    gallery,
    gallery_keys: list[str],
    gallery_spectrum_lookup: dict,
    query_spectrum_lookup: dict,
    *,
    parents: int,
    spectral_weight: float,
    fingerprint_weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    return rerank_parent_candidates(
        parent_indices[query_position],
        np.clip(parent_scores[query_position], 0.0, 1.0),
        query_spectrum_lookup.get(str(query["key"]), ()),
        gallery_keys,
        gallery_spectrum_lookup,
        top_k=parents,
        spectral_weight=spectral_weight,
        fingerprint_scores=(
            fingerprint_scores[query_position]
            if fingerprint_weight > 0.0
            else None
        ),
        fingerprint_weight=fingerprint_weight,
    )


def run(args: argparse.Namespace) -> dict:
    if not 0.0 <= args.candidate_fingerprint_weight <= 1.0:
        raise ValueError("candidate_fingerprint_weight must be between 0 and 1")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_config = _load_fingerprint_model(args.checkpoint, device)
    frame = pd.read_parquet(
        args.train,
        columns=[
            "key",
            "smiles",
            "precursor_mz",
            "neutral_mass",
            "adduct",
            "collision_energy_ev",
            "instrument",
            "mz",
            "intensity",
        ],
    )
    frame = frame.reset_index(drop=True)
    frame["_source_index"] = np.arange(len(frame), dtype=np.int64)
    embeddings = np.load(args.embeddings, mmap_mode="r")
    if len(frame) != len(embeddings):
        raise ValueError(
            f"embedding rows {len(embeddings)} != parquet rows {len(frame)}"
        )
    molecules = build_molecule_table(
        frame,
        embeddings,
        instrument=args.instrument,
    )
    gallery, queries = split_molecules_by_key(
        molecules,
        seed=args.seed,
        val_fraction=args.val_fraction,
    )
    queries = queries.loc[
        pd.to_numeric(queries["neutral_mass"], errors="coerce").gt(0)
    ].reset_index(drop=True)
    if args.max_queries:
        queries = queries.head(args.max_queries).reset_index(drop=True)
    if not len(queries):
        raise ValueError("no queries after filtering")
    if set(gallery["key"].astype(str)) & set(queries["key"].astype(str)):
        raise AssertionError("query keys leaked into gallery")

    query_rows = _query_rows_for_model(
        frame,
        queries["key"].astype(str).tolist(),
        instrument=args.instrument,
    )
    query_embeddings = np.asarray(
        embeddings[query_rows["_source_index"].to_numpy(dtype=np.int64)],
        dtype=np.float32,
    )
    probabilities, binary = _predict_query_fingerprints(
        model,
        model_config,
        query_rows,
        query_embeddings,
        device,
    )
    gallery_rows = frame.loc[
        frame["instrument"]
        .astype(str)
        .str.contains(str(args.instrument), case=False, na=False)
    ]
    query_spectrum_lookup = build_spectrum_lookup(
        query_rows,
        key_column="key",
        mz_column="mz",
        intensity_column="intensity",
        max_spectra=args.spectral_max_spectra,
    )
    gallery_spectrum_lookup = build_spectrum_lookup(
        gallery_rows,
        key_column="key",
        mz_column="mz",
        intensity_column="intensity",
        max_spectra=args.spectral_max_spectra,
    )
    gallery_embeddings = np.stack(gallery["embedding"].tolist()).astype(
        np.float32
    )
    query_matrix = np.stack(queries["embedding"].tolist()).astype(np.float32)
    parent_scores, parent_indices = top_k_cosine(
        query_matrix,
        gallery_embeddings,
        k=min(args.parent_pool, len(gallery)),
        chunk_size=args.chunk_size,
    )
    gallery_keys = gallery["key"].astype(str).tolist()
    fingerprint_scores = np.zeros_like(parent_scores, dtype=np.float32)
    parent_fp_cache: dict[int, np.ndarray | None] = {}
    for position in range(len(queries)):
        for slot, parent_index in enumerate(parent_indices[position]):
            parent_index = int(parent_index)
            if parent_index not in parent_fp_cache:
                parent_fp_cache[parent_index] = _rdkit_fp_array(
                    str(gallery.iloc[parent_index]["smiles"])
                )
            parent_fp = parent_fp_cache[parent_index]
            if parent_fp is not None:
                fingerprint_scores[position, slot] = binary_tanimoto(
                    binary[position],
                    parent_fp,
                )

    weights = _parse_weights(args.weights)
    if args.mode == "parent":
        output = []
        for weight in weights:
            max_values = []
            for position, (_, query) in enumerate(queries.iterrows()):
                indices, _ = _build_variant_indices(
                    position,
                    query,
                    parent_indices,
                    parent_scores,
                    fingerprint_scores,
                    gallery,
                    gallery_keys,
                    gallery_spectrum_lookup,
                    query_spectrum_lookup,
                    parents=args.parents,
                    spectral_weight=args.spectral_weight,
                    fingerprint_weight=weight,
                )
                max_values.append(
                    _parent_metric(
                        str(query["smiles"]),
                        indices,
                        gallery,
                        parent_fp_cache,
                    )
                )
            output.append(
                {
                    "fingerprint_weight": weight,
                    "median_max_parent_tanimoto": float(np.median(max_values)),
                    "mean_max_parent_tanimoto": float(np.mean(max_values)),
                    "n_parent_tanimoto_ge_0_5": int(
                        np.sum(np.asarray(max_values) >= 0.5)
                    ),
                }
            )
        return {
            "mode": "parent",
            "n_queries": len(queries),
            "parent_pool": args.parent_pool,
            "spectral_weight": args.spectral_weight,
            "weights": output,
        }

    if args.mode != "edit":
        raise ValueError("mode must be parent or edit")
    baseline_path = args.baseline
    if baseline_path is None or not baseline_path.is_file():
        raise ValueError("--baseline is required in edit mode")
    baseline_json = json.loads(baseline_path.read_text(encoding="utf-8"))
    vocabulary = None
    if args.fragment_vocabulary is not None:
        vocabulary = FragmentVocabulary.from_dict(
            json.loads(args.fragment_vocabulary.read_text(encoding="utf-8"))
        )
    variants = {}
    for weight in weights:
        rows = []
        for position, (_, query) in enumerate(queries.iterrows()):
            indices, scores = _build_variant_indices(
                position,
                query,
                parent_indices,
                parent_scores,
                fingerprint_scores,
                gallery,
                gallery_keys,
                gallery_spectrum_lookup,
                query_spectrum_lookup,
                parents=args.parents,
                spectral_weight=args.spectral_weight,
                fingerprint_weight=weight,
            )
            rows.append(
                _evaluate_query_with_parents(
                    query,
                    gallery,
                    parent_indices=indices,
                    parent_scores=scores,
                    max_steps=args.max_steps,
                    max_per_parent=args.max_per_parent,
                    ppm=args.ppm,
                    target_formula=None,
                    fragment_vocabulary=vocabulary,
                    fragment_max_per_parent=args.fragment_max_per_parent,
                    query_fingerprint_model=binary[position],
                    candidate_fingerprint_weight=args.candidate_fingerprint_weight,
                )
            )
            if (position + 1) % 5 == 0:
                print(
                    f"[fp-rerank] weight={weight} "
                    f"{position + 1}/{len(queries)}",
                    flush=True,
                )
        summary = summarize_analog_editing(rows)
        variants[str(weight)] = {
            "summary": summary,
            "paired_vs_baseline": _paired_report(
                rows,
                baseline_json["rows"],
                n_boot=args.n_boot,
                seed=args.seed,
            ),
            "rows": rows,
        }
    return {
        "mode": "edit",
        "n_queries": len(queries),
        "n_gallery": len(gallery),
        "query_keys": queries["key"].astype(str).tolist(),
        "model": {
            "checkpoint": str(args.checkpoint),
            "embedding_dim": int(model_config["embedding_dim"]),
            "fp_bits": int(model_config["fp_bits"]),
        },
        "config": {
            "parents": args.parents,
            "parent_pool": args.parent_pool,
            "max_steps": args.max_steps,
            "max_per_parent": args.max_per_parent,
            "ppm": args.ppm,
            "spectral_weight": args.spectral_weight,
            "fragment_vocabulary": vocabulary is not None,
            "candidate_fingerprint_weight": args.candidate_fingerprint_weight,
        },
        "variants": variants,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--embeddings", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--instrument", default="timsTOF")
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-queries", type=int, default=192)
    parser.add_argument("--parents", type=int, default=8)
    parser.add_argument("--parent-pool", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=2)
    parser.add_argument("--max-per-parent", type=int, default=60)
    parser.add_argument("--ppm", type=float, default=10.0)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--spectral-weight", type=float, default=0.25)
    parser.add_argument("--spectral-max-spectra", type=int, default=8)
    parser.add_argument("--fragment-vocabulary", type=Path)
    parser.add_argument("--fragment-max-per-parent", type=int, default=100)
    parser.add_argument("--weights", default="0,0.03,0.05,0.1,0.2,0.3")
    parser.add_argument("--candidate-fingerprint-weight", type=float, default=0.0)
    parser.add_argument("--mode", choices=("parent", "edit"), default="parent")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--n-boot", type=int, default=4000)
    args = parser.parse_args()
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if result["mode"] == "parent":
        print(json.dumps(result, indent=1))
    else:
        print(
            json.dumps(
                {
                    weight: {
                        "summary": value["summary"],
                        "paired_vs_baseline": value["paired_vs_baseline"],
                    }
                    for weight, value in result["variants"].items()
                },
                indent=1,
            )
        )


if __name__ == "__main__":
    main()
