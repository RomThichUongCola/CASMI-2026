"""Measure candidate coverage for timsTOF molecule-level generation."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .diagnose_dreams_retrieval import top_k_cosine
    from .train_gen_bf16 import split_keys
except ImportError:
    from diagnose_dreams_retrieval import top_k_cosine
    from train_gen_bf16 import split_keys


def mean_normalized_embeddings(
    values: np.ndarray,
    group_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Average L2-normalized embeddings for each molecule group."""
    values = np.asarray(values, dtype=np.float32)
    group_ids = np.asarray(group_ids, dtype=np.int64)
    if values.ndim != 2:
        raise ValueError("values must be 2-D")
    if group_ids.shape != (len(values),):
        raise ValueError("group_ids must align with values")
    if not len(values):
        return np.empty((0, values.shape[1]), dtype=np.float32), np.empty(
            0, dtype=np.int64
        )

    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("cannot average a zero embedding")
    normalized = values / norms

    groups, inverse, counts = np.unique(
        group_ids,
        return_inverse=True,
        return_counts=True,
    )
    means = np.zeros((len(groups), values.shape[1]), dtype=np.float32)
    np.add.at(means, inverse, normalized)
    means /= counts[:, None]
    mean_norms = np.linalg.norm(means, axis=1, keepdims=True)
    if np.any(mean_norms <= 1e-12):
        raise ValueError("cannot normalize a zero group mean")
    means /= mean_norms
    return means, counts.astype(np.int64)


def ppm_within(
    target_mass: float,
    candidate_masses: np.ndarray,
    ppm: float,
) -> np.ndarray:
    """Return a mask for relative mass error in parts per million."""
    if not np.isfinite(target_mass) or target_mass <= 0:
        raise ValueError("target_mass must be finite and positive")
    if not np.isfinite(ppm) or ppm < 0:
        raise ValueError("ppm must be finite and non-negative")
    masses = np.asarray(candidate_masses, dtype=np.float64)
    error_ppm = np.abs(masses - float(target_mass)) / float(target_mass) * 1e6
    return error_ppm <= float(ppm) + 1e-9


def build_molecule_table(
    frame: pd.DataFrame,
    embeddings: np.ndarray,
    instrument: str | None = "timsTOF",
) -> pd.DataFrame:
    """Collapse row-level spectra into one row per molecule key."""
    required = {"key", "smiles", "neutral_mass", "instrument"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    frame = frame.reset_index(drop=True)
    if len(frame) != len(embeddings):
        raise ValueError("embeddings must align with frame rows")
    if instrument is None:
        mask = pd.Series(True, index=frame.index)
    else:
        mask = (
            frame["instrument"]
            .astype(str)
            .str.contains(str(instrument), case=False, na=False)
        )
    subset = frame.loc[mask].reset_index(drop=True)
    if not len(subset):
        return pd.DataFrame(
            columns=["key", "smiles", "neutral_mass", "n_spectra", "embedding"]
        )

    key_values = subset["key"].astype(str)
    keys = pd.unique(key_values).tolist()
    key_to_group = {key: index for index, key in enumerate(keys)}
    group_ids = np.asarray(
        [key_to_group[key] for key in key_values],
        dtype=np.int64,
    )
    means, counts = mean_normalized_embeddings(
        np.asarray(embeddings)[mask.to_numpy()],
        group_ids,
    )
    grouped = pd.DataFrame(
        {
            "group": group_ids,
            "smiles": subset["smiles"].to_numpy(),
            "neutral_mass": pd.to_numeric(
                subset["neutral_mass"],
                errors="coerce",
            ).to_numpy(),
        }
    )
    mass_medians = (
        grouped.groupby("group", sort=True)["neutral_mass"]
        .median()
        .reindex(range(len(keys)))
    )
    first_smiles = (
        grouped.loc[grouped["smiles"].notna()]
        .drop_duplicates("group")
        .set_index("group")["smiles"]
        .reindex(range(len(keys)))
    )
    if first_smiles.isna().any():
        missing = [
            key for key, smiles in zip(keys, first_smiles) if pd.isna(smiles)
        ]
        raise ValueError(f"missing smiles for keys: {missing[:3]}")
    return pd.DataFrame(
        {
            "key": keys,
            "smiles": first_smiles.tolist(),
            "neutral_mass": mass_medians.astype(float).tolist(),
            "n_spectra": counts.astype(int).tolist(),
            "embedding": [row.copy() for row in means],
        }
    )


def split_molecules_by_key(
    molecules: pd.DataFrame,
    *,
    seed: int,
    val_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split molecule rows into disjoint gallery and query key sets."""
    if "key" not in molecules.columns:
        raise ValueError("missing columns: ['key']")
    keys = molecules["key"].astype(str).tolist()
    train_keys, val_keys = split_keys(keys, seed=seed, val_fraction=val_fraction)
    train_set, val_set = set(train_keys), set(val_keys)
    if train_set & val_set:
        raise AssertionError("train and validation keys overlap")
    gallery = molecules.loc[molecules["key"].isin(train_set)].reset_index(drop=True)
    queries = molecules.loc[molecules["key"].isin(val_set)].reset_index(drop=True)
    if set(gallery["key"]) & set(queries["key"]):
        raise AssertionError("query keys leaked into gallery")
    if len(gallery) + len(queries) != len(molecules):
        raise AssertionError("split did not preserve every molecule")
    return gallery, queries


def coverage_summary(rows: list[dict]) -> dict:
    """Summarize formula, mass and structural analog coverage."""
    if not rows:
        return {
            "n_queries": 0,
            "formula_covered": 0,
            "mass_covered": 0,
            "analog_ge_0_5": 0,
            "analog_ge_0_7": 0,
            "median_n_formula": 0.0,
            "median_n_mass": 0.0,
            "median_max_analog_tanimoto": 0.0,
        }

    formula_counts = np.asarray([row["n_formula"] for row in rows], dtype=np.int64)
    mass_counts = np.asarray([row["n_mass"] for row in rows], dtype=np.int64)
    analog = np.asarray(
        [row["max_analog_tanimoto"] for row in rows],
        dtype=np.float32,
    )
    return {
        "n_queries": len(rows),
        "formula_covered": int((formula_counts > 0).sum()),
        "mass_covered": int((mass_counts > 0).sum()),
        "analog_ge_0_5": int((analog >= 0.5).sum()),
        "analog_ge_0_7": int((analog >= 0.7).sum()),
        "median_n_formula": float(np.median(formula_counts)),
        "median_n_mass": float(np.median(mass_counts)),
        "median_max_analog_tanimoto": float(np.median(analog)),
    }


def _formula(smiles: str) -> str | None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(str(smiles))
    return CalcMolFormula(mol) if mol is not None else None


def _fingerprint(smiles: str):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048
    ).GetFingerprint(mol)


def _tanimoto(left, right) -> float:
    from rdkit import DataStructs

    if left is None or right is None:
        return 0.0
    return float(DataStructs.TanimotoSimilarity(left, right))


def evaluate_candidate_coverage(
    frame: pd.DataFrame,
    embeddings: np.ndarray,
    *,
    instrument: str = "timsTOF",
    val_fraction: float = 0.05,
    max_queries: int = 192,
    k: int = 25,
    ppm: float = 10.0,
    chunk_size: int = 8192,
    seed: int = 0,
) -> dict:
    """Evaluate formula, mass and analog coverage on disjoint key splits."""
    molecules = build_molecule_table(frame, embeddings, instrument=instrument)
    if not len(molecules):
        raise ValueError("no molecules for the requested instrument")
    molecules["formula"] = molecules["smiles"].map(_formula)
    gallery, queries = split_molecules_by_key(
        molecules,
        seed=seed,
        val_fraction=val_fraction,
    )
    train_set = set(gallery["key"])
    queries = queries.loc[pd.to_numeric(queries["neutral_mass"], errors="coerce").gt(0)]
    queries = queries.reset_index(drop=True)
    if max_queries:
        queries = queries.head(max_queries)
    if not len(gallery) or not len(queries):
        raise ValueError("empty gallery or query set")
    if set(queries["key"]) & set(gallery["key"]):
        raise AssertionError("query keys leaked into gallery")

    query_embeddings = np.stack(queries["embedding"].tolist())
    gallery_embeddings = np.stack(gallery["embedding"].tolist())
    _, top_indices = top_k_cosine(
        query_embeddings,
        gallery_embeddings,
        k=min(k, len(gallery)),
        chunk_size=chunk_size,
    )
    formula_counts = Counter(
        formula for formula in gallery["formula"].tolist() if formula
    )
    gallery_masses = pd.to_numeric(
        gallery["neutral_mass"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    gallery_fps = [_fingerprint(smiles) for smiles in gallery["smiles"]]
    rows = []
    for query_index, query in queries.iterrows():
        target_mass = float(query["neutral_mass"])
        target_formula = query["formula"]
        n_formula = int(formula_counts.get(target_formula, 0)) if target_formula else 0
        n_mass = int(ppm_within(target_mass, gallery_masses, ppm).sum())
        query_fp = _fingerprint(str(query["smiles"]))
        neighbor_indices = top_indices[query_index - queries.index[0]]
        similarities = [
            _tanimoto(query_fp, gallery_fps[int(index)])
            for index in neighbor_indices
        ]
        rows.append(
            {
                "key": str(query["key"]),
                "formula": target_formula,
                "neutral_mass": target_mass,
                "n_formula": n_formula,
                "n_mass": n_mass,
                "max_analog_tanimoto": max(similarities, default=0.0),
            }
        )

    exact_hits = sum(row["key"] in train_set for row in rows)
    return {
        "instrument": instrument,
        "n_gallery": len(gallery),
        "n_queries": len(rows),
        "exact_hits": int(exact_hits),
        "gallery_keys": gallery["key"].astype(str).tolist(),
        "summary": coverage_summary(rows),
        "rows": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--embeddings", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--instrument", default="timsTOF")
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--max-queries", type=int, default=192)
    parser.add_argument("--k", type=int, default=25)
    parser.add_argument("--ppm", type=float, default=10.0)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = pd.read_parquet(
        args.train,
        columns=["key", "smiles", "neutral_mass", "instrument"],
    )
    embeddings = np.load(args.embeddings, mmap_mode="r")
    if len(frame) != len(embeddings):
        raise ValueError(
            f"embedding rows {len(embeddings)} != parquet rows {len(frame)}"
        )
    result = evaluate_candidate_coverage(
        frame,
        embeddings,
        instrument=args.instrument,
        val_fraction=args.val_fraction,
        max_queries=args.max_queries,
        k=args.k,
        ppm=args.ppm,
        chunk_size=args.chunk_size,
        seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in result.items()
                if key not in {"rows", "gallery_keys"}
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
