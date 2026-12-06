"""Train a formula-aware Morgan-fingerprint-to-SMILES decoder."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

try:
    from .train_fp_predictor import morgan_fingerprints
    from .train_gen_bf16 import (
        build_vocab,
        configure_cuda_memory_limit,
        encode_smiles,
        split_keys,
    )
except ImportError:
    from train_fp_predictor import morgan_fingerprints
    from train_gen_bf16 import (
        build_vocab,
        configure_cuda_memory_limit,
        encode_smiles,
        split_keys,
    )


FP_COND_ELEMENTS = (
    "C",
    "H",
    "N",
    "O",
    "P",
    "S",
    "F",
    "Cl",
    "Br",
    "I",
    "B",
    "Si",
    "Se",
    "As",
    "Na",
    "K",
    "Ca",
    "Mg",
)
ELEMENT_INDEX = {element: index for index, element in enumerate(FP_COND_ELEMENTS)}
FORMULA_PATTERN = re.compile(r"([A-Z][a-z]?)([0-9]*)")
HALOGENS = {"F", "Cl", "Br", "I"}
DENSITY_THRESHOLD_GRID = np.unique(
    np.concatenate(
        [
            np.asarray([0.0]),
            np.geomspace(1e-5, 0.01, 120),
            np.arange(0.01, 1.0, 0.001),
            np.asarray([1.0]),
        ]
    )
).astype(np.float32)


def formula_counts(formula: str) -> dict[str, int]:
    """Parse an uncharged or charged molecular formula into element counts."""
    text = re.sub(r"[+-]\d*$", "", str(formula).strip())
    counts: dict[str, int] = {}
    for element, raw_count in FORMULA_PATTERN.findall(text):
        counts[element] = counts.get(element, 0) + (
            int(raw_count) if raw_count else 1
        )
    return counts


def encode_formula(formula: str) -> np.ndarray:
    """Encode supported element counts on a compressed log scale."""
    counts = formula_counts(formula)
    output = np.zeros(len(FP_COND_ELEMENTS), dtype=np.float32)
    for element, count in counts.items():
        if element in ELEMENT_INDEX:
            output[ELEMENT_INDEX[element]] = math.log1p(count) / 5.0
    return output


def formula_descriptors(formula: str) -> np.ndarray:
    """Return four formula-derived descriptors available without a structure."""
    counts = formula_counts(formula)
    carbon = counts.get("C", 0)
    hydrogen = counts.get("H", 0)
    nitrogen = counts.get("N", 0)
    halogens = sum(counts.get(element, 0) for element in HALOGENS)
    total_atoms = sum(counts.values())
    hetero_atoms = total_atoms - carbon - hydrogen
    rdbE = carbon - (hydrogen + halogens) / 2.0 + nitrogen / 2.0 + 1.0
    return np.asarray(
        [
            math.log1p(total_atoms) / 6.0,
            math.log1p(hetero_atoms) / 4.0,
            len(counts) / 10.0,
            min(max(rdbE, 0.0), 20.0) / 10.0,
        ],
        dtype=np.float32,
    )


def _molecule_mass(smiles: str) -> float:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors

    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError(f"invalid SMILES: {smiles}")
    return float(Descriptors.ExactMolWt(molecule)) / 1000.0


class FingerprintFormulaGenerator(nn.Module):
    """Causal SMILES decoder cross-attending to fingerprint/formula/mass tokens."""

    def __init__(
        self,
        *,
        vocab_size: int,
        fp_bits: int = 2048,
        formula_dim: int = len(FP_COND_ELEMENTS),
        d_model: int = 256,
        layers: int = 4,
        heads: int = 8,
        maxlen: int = 160,
        dropout: float = 0.1,
    ):
        super().__init__()
        if min(vocab_size, fp_bits, formula_dim, d_model, layers, heads, maxlen) <= 0:
            raise ValueError("model dimensions must be positive")
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        self.maxlen = int(maxlen)
        self.d_model = int(d_model)
        self.fp_proj = nn.Sequential(
            nn.Linear(fp_bits, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.formula_proj = nn.Sequential(
            nn.Linear(formula_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.mass_proj = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(maxlen, d_model)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model,
            heads,
            4 * d_model,
            dropout,
            batch_first=True,
            norm_first=True,
        )
        self.dec = nn.TransformerDecoder(
            decoder_layer,
            layers,
            norm=nn.LayerNorm(d_model),
        )
        self.out = nn.Linear(d_model, vocab_size)

    def encode_condition(
        self,
        fingerprints: torch.Tensor,
        formula_vectors: torch.Tensor,
        masses: torch.Tensor,
    ) -> torch.Tensor:
        if fingerprints.ndim != 2 or formula_vectors.ndim != 2:
            raise ValueError("conditioning arrays must be 2-D")
        if masses.ndim == 1:
            masses = masses[:, None]
        if masses.ndim != 2 or masses.shape[1] != 1:
            raise ValueError("masses must have shape [batch, 1]")
        return torch.stack(
            [
                self.fp_proj(fingerprints.float()),
                self.formula_proj(formula_vectors.float()),
                self.mass_proj(masses.float()),
            ],
            dim=1,
        )

    def decode_logits(
        self,
        memory: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        if targets.ndim != 2:
            raise ValueError("targets must be 2-D")
        if targets.shape[1] > self.maxlen:
            raise ValueError("target sequence exceeds maxlen")
        positions = torch.arange(targets.shape[1], device=targets.device)
        hidden = self.tok(targets) + self.pos(positions)[None]
        causal_mask = torch.triu(
            torch.ones(
                targets.shape[1],
                targets.shape[1],
                dtype=torch.bool,
                device=targets.device,
            ),
            diagonal=1,
        )
        decoded = self.dec(hidden, memory, tgt_mask=causal_mask)
        return self.out(decoded)

    def forward(
        self,
        fingerprints: torch.Tensor,
        formula_vectors: torch.Tensor,
        masses: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        memory = self.encode_condition(fingerprints, formula_vectors, masses)
        return self.decode_logits(memory, targets)


def make_targets(
    sequences: list[list[int]],
    pad_id: int,
    device: torch.device,
) -> torch.Tensor:
    max_len = max(len(sequence) for sequence in sequences)
    targets = torch.full(
        (len(sequences), max_len),
        pad_id,
        dtype=torch.long,
        device=device,
    )
    for row, sequence in enumerate(sequences):
        targets[row, : len(sequence)] = torch.tensor(
            sequence,
            dtype=torch.long,
            device=device,
        )
    return targets


def prepare_structure_tables(
    frame: pd.DataFrame,
    *,
    excluded_keys: set[str],
    seed: int,
    val_fraction: float,
    max_train_keys: int = 0,
    max_validation_keys: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter evaluation keys and create deterministic key-disjoint tables."""
    if "key14" not in frame.columns:
        raise ValueError("missing columns: ['key14']")
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    values = frame.copy().reset_index(drop=True)
    values["key14"] = values["key14"].astype(str)
    excluded = {str(key) for key in excluded_keys}
    values = values.loc[~values["key14"].isin(excluded)].reset_index(drop=True)
    values = values.drop_duplicates("key14", keep="first")
    keys = values["key14"].tolist()
    train_keys, validation_keys = split_keys(
        keys,
        seed=seed,
        val_fraction=val_fraction,
    )
    train_set = set(map(str, train_keys))
    validation_set = set(map(str, validation_keys))
    if train_set & validation_set:
        raise AssertionError("structure train/validation keys overlap")
    if (train_set | validation_set) & excluded:
        raise AssertionError("excluded query key leaked into structure splits")
    train = values.loc[values["key14"].isin(train_set)].reset_index(drop=True)
    validation = values.loc[
        values["key14"].isin(validation_set)
    ].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    if max_train_keys and len(train) > max_train_keys:
        rows = np.sort(rng.choice(len(train), size=max_train_keys, replace=False))
        train = train.iloc[rows].reset_index(drop=True)
    if max_validation_keys and len(validation) > max_validation_keys:
        rows = np.sort(
            rng.choice(
                len(validation),
                size=max_validation_keys,
                replace=False,
            )
        )
        validation = validation.iloc[rows].reset_index(drop=True)
    if not len(train) or not len(validation):
        raise ValueError("empty structure train or validation split")
    return train, validation


def build_structure_dataset(
    frame: pd.DataFrame,
    *,
    stoi: dict[str, int],
    fp_bits: int,
    maxlen: int,
) -> dict:
    """Build aligned fingerprint, formula, mass and token arrays."""
    required = {"key14", "smiles", "formula"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    values = frame.reset_index(drop=True)
    fingerprints = morgan_fingerprints(
        values["smiles"].astype(str),
        radius=2,
        fp_bits=fp_bits,
    ).astype(np.float32)
    formula_vectors = np.stack(
        [encode_formula(formula) for formula in values["formula"]]
    ).astype(np.float32)
    masses = np.asarray(
        [[_molecule_mass(smiles)] for smiles in values["smiles"]],
        dtype=np.float32,
    )
    sequences = [
        encode_smiles(str(smiles), stoi, maxlen)
        for smiles in values["smiles"]
    ]
    return {
        "fingerprints": fingerprints,
        "formula_vectors": formula_vectors,
        "masses": masses,
        "sequences": sequences,
        "keys": values["key14"].astype(str).tolist(),
        "smiles": values["smiles"].astype(str).tolist(),
        "formulas": values["formula"].astype(str).tolist(),
    }


def _fingerprint_tanimoto(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=bool).ravel()
    b = np.asarray(right, dtype=bool).ravel()
    if a.shape != b.shape:
        raise ValueError("fingerprints must have the same size")
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def calibrate_fingerprint_threshold_band(
    posterior: np.ndarray,
    truth: np.ndarray,
    *,
    density_ratio_band: tuple[float, float] = (0.85, 1.25),
    max_rows: int = 4096,
) -> dict:
    """Calibrate thresholds whose active-bit density brackets the target density."""
    probabilities = np.asarray(posterior, dtype=np.float32)
    targets = np.asarray(truth, dtype=np.float32)
    if probabilities.ndim != 2 or probabilities.shape != targets.shape:
        raise ValueError("posterior and truth must be equally shaped 2-D arrays")
    if not len(probabilities) or not probabilities.shape[1]:
        raise ValueError("posterior and truth must be non-empty")
    low_ratio, high_ratio = map(float, density_ratio_band)
    if not 0.0 < low_ratio <= high_ratio:
        raise ValueError("density ratios must satisfy 0 < low <= high")
    if max_rows < 1:
        raise ValueError("max_rows must be positive")
    if len(probabilities) > max_rows:
        rows = np.linspace(
            0,
            len(probabilities) - 1,
            num=max_rows,
            dtype=np.int64,
        )
        probabilities = probabilities[rows]
        targets = targets[rows]
    order = np.argsort(probabilities, axis=1)
    sorted_probabilities = np.take_along_axis(
        probabilities,
        order,
        axis=1,
    )
    below = np.stack(
        [
            np.searchsorted(row, DENSITY_THRESHOLD_GRID, side="right")
            for row in sorted_probabilities
        ]
    )
    active = (
        probabilities.shape[1] - below
    ).sum(axis=0, dtype=np.float64) / len(probabilities)
    true_density = float(targets.sum(axis=1, dtype=np.float64).mean())
    by_ratio = {
        ratio: float(
            np.interp(
                ratio * true_density,
                active[::-1],
                DENSITY_THRESHOLD_GRID[::-1],
            )
        )
        for ratio in (low_ratio, 1.0, high_ratio)
    }
    return {
        "calibration_rows": int(len(probabilities)),
        "true_density": true_density,
        "density_ratio_band": [low_ratio, high_ratio],
        "threshold_low": by_ratio[high_ratio],
        "density_match_threshold": by_ratio[1.0],
        "threshold_high": by_ratio[low_ratio],
        "threshold_by_ratio": {
            str(ratio): value for ratio, value in by_ratio.items()
        },
    }


def density_query_band(
    posterior: np.ndarray,
    *,
    threshold_low: float,
    threshold_high: float,
    num_queries: int,
) -> np.ndarray:
    """Build a threshold sweep through a spectrum fingerprint posterior."""
    values = np.asarray(posterior, dtype=np.float32).ravel()
    if not 0.0 <= threshold_low <= threshold_high <= 1.0:
        raise ValueError("thresholds must satisfy 0 <= low <= high <= 1")
    if num_queries < 1:
        raise ValueError("num_queries must be positive")
    thresholds = np.linspace(
        threshold_low,
        threshold_high,
        num=num_queries,
        dtype=np.float32,
    )
    return values[None, :] > thresholds[:, None]


def binarize_posterior_rows(
    posterior: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    """Threshold each posterior row independently into a binary fingerprint."""
    probabilities = np.asarray(posterior, dtype=np.float32)
    values = np.asarray(thresholds, dtype=np.float32)
    if probabilities.ndim != 2:
        raise ValueError("posterior must be 2-D")
    if values.shape != (len(probabilities),):
        raise ValueError("thresholds must align with posterior rows")
    return (probabilities > values[:, None]).astype(np.float32)


def _tautomer_key(molecule) -> str | None:
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    try:
        Chem.RemoveStereochemistry(molecule)
        molecule = rdMolStandardize.TautomerEnumerator().Canonicalize(molecule)
        key = Chem.MolToInchiKey(molecule)
    except Exception:
        return None
    return key[:14] if key else None


def filter_formula_candidates(
    candidates: Iterable[tuple[str, float]],
    *,
    target_formula: str,
    query_fingerprint: np.ndarray | None = None,
    max_candidates: int = 25,
) -> list[dict]:
    """Keep valid exact-formula structures, deduplicate and rank them."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    if max_candidates <= 0:
        raise ValueError("max_candidates must be positive")
    target = formula_counts(target_formula)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    selected: dict[str, dict] = {}
    for smiles, logprob in candidates:
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            continue
        if formula_counts(CalcMolFormula(molecule)) != target:
            continue
        key = _tautomer_key(molecule)
        if key is None:
            continue
        canonical = Chem.MolToSmiles(molecule, canonical=True)
        tanimoto = 0.0
        if query_fingerprint is not None:
            query = np.asarray(query_fingerprint, dtype=np.uint8).ravel()
            if query.size == 2048:
                candidate_fp = generator.GetFingerprint(molecule)
                candidate_array = np.zeros(2048, dtype=np.uint8)
                DataStructs.ConvertToNumpyArray(candidate_fp, candidate_array)
                tanimoto = _fingerprint_tanimoto(query, candidate_array)
        score = float(logprob) + float(tanimoto)
        previous = selected.get(key)
        if previous is None or score > previous["score"]:
            selected[key] = {
                "key": key,
                "smiles": canonical,
                "formula": CalcMolFormula(molecule),
                "logprob": float(logprob),
                "fingerprint_tanimoto": float(tanimoto),
                "score": score,
            }
    ordered = sorted(
        selected.values(),
        key=lambda value: (-value["score"], value["smiles"]),
    )
    return ordered[:max_candidates]


def rank_consensus_candidates(
    candidate_lists: Iterable[Iterable[tuple[str, float]]],
    *,
    target_formula: str,
    reference_fingerprints: np.ndarray | None,
    max_candidates: int = 25,
) -> list[dict]:
    """Rank exact-formula structures by frequency and posterior similarity."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    if max_candidates < 1:
        raise ValueError("max_candidates must be positive")
    target = formula_counts(target_formula)
    references = (
        np.asarray(reference_fingerprints, dtype=np.uint8)
        if reference_fingerprints is not None
        else np.empty((0, 2048), dtype=np.uint8)
    )
    if references.ndim != 2:
        raise ValueError("reference_fingerprints must be 2-D")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    selected: dict[str, dict] = {}
    for candidates in candidate_lists:
        for smiles, logprob in candidates:
            molecule = Chem.MolFromSmiles(str(smiles))
            if molecule is None:
                continue
            formula = CalcMolFormula(molecule)
            if formula_counts(formula) != target:
                continue
            key = _tautomer_key(molecule)
            if key is None:
                continue
            similarity = 0.0
            if len(references):
                candidate_fp = np.zeros(2048, dtype=np.uint8)
                DataStructs.ConvertToNumpyArray(
                    generator.GetFingerprint(molecule),
                    candidate_fp,
                )
                similarity = max(
                    _fingerprint_tanimoto(reference, candidate_fp)
                    for reference in references
                )
            if key not in selected:
                selected[key] = {
                    "key": key,
                    "smiles": Chem.MolToSmiles(molecule, canonical=True),
                    "formula": formula,
                    "frequency": 0,
                    "similarities": [],
                    "best_logprob": -math.inf,
                }
            group = selected[key]
            group["frequency"] += 1
            group["similarities"].append(float(similarity))
            group["best_logprob"] = max(
                float(group["best_logprob"]),
                float(logprob),
            )
    values = []
    for group in selected.values():
        group["posterior_similarity"] = float(
            np.mean(group.pop("similarities"))
        )
        values.append(group)
    values.sort(
        key=lambda value: (
            -value["frequency"],
            -value["posterior_similarity"],
            -value["best_logprob"],
            value["smiles"],
        )
    )
    return values[:max_candidates]


def _validation_loss(
    model: FingerprintFormulaGenerator,
    fingerprints: np.ndarray,
    formulas: np.ndarray,
    masses: np.ndarray,
    sequences: list[list[int]],
    *,
    pad_id: int,
    batch_size: int,
    device: torch.device,
) -> float:
    model.eval()
    losses = []
    with torch.inference_mode():
        for start in range(0, len(fingerprints), batch_size):
            stop = start + batch_size
            targets = make_targets(sequences[start:stop], pad_id, device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = model(
                    torch.as_tensor(
                        fingerprints[start:stop],
                        dtype=torch.float32,
                        device=device,
                    ),
                    torch.as_tensor(
                        formulas[start:stop],
                        dtype=torch.float32,
                        device=device,
                    ),
                    torch.as_tensor(
                        masses[start:stop],
                        dtype=torch.float32,
                        device=device,
                    ),
                    targets[:, :-1],
                )
            losses.append(
                float(
                    F.cross_entropy(
                        logits.float().reshape(-1, logits.shape[-1]),
                        targets[:, 1:].reshape(-1),
                        ignore_index=pad_id,
                    )
                )
            )
    model.train()
    return float(np.mean(losses)) if losses else float("nan")


def fit_generator_arrays(
    train_fingerprints: np.ndarray,
    train_formulas: np.ndarray,
    train_masses: np.ndarray,
    train_sequences: list[list[int]],
    validation_fingerprints: np.ndarray,
    validation_formulas: np.ndarray,
    validation_masses: np.ndarray,
    validation_sequences: list[list[int]],
    *,
    stoi: dict[str, int],
    output_dir: str | Path,
    epochs: int,
    batch_size: int,
    fp_bits: int,
    d_model: int = 256,
    layers: int = 4,
    heads: int = 8,
    maxlen: int = 160,
    dropout: float = 0.1,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    seed: int = 2026,
    device: torch.device,
    vram_limit_gib: float = 0.0,
    log_every: int = 100,
    initial_checkpoint: str | Path | None = None,
    train_posteriors: np.ndarray | None = None,
    validation_posteriors: np.ndarray | None = None,
    posterior_threshold_low: float = 0.0,
    posterior_threshold_high: float = 1.0,
    oracle_probability: float = 0.25,
) -> dict:
    """Train a fixed schedule and save every epoch without loss-based selection."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if len(train_fingerprints) != len(train_sequences):
        raise ValueError("training arrays do not align")
    if len(validation_fingerprints) != len(validation_sequences):
        raise ValueError("validation arrays do not align")
    if not 0.0 <= posterior_threshold_low <= posterior_threshold_high <= 1.0:
        raise ValueError("posterior thresholds must satisfy 0 <= low <= high <= 1")
    if not 0.0 <= oracle_probability <= 1.0:
        raise ValueError("oracle_probability must be between 0 and 1")
    if (train_posteriors is None) != (validation_posteriors is None):
        raise ValueError("train and validation posteriors must be supplied together")
    if train_posteriors is not None:
        train_posteriors = np.asarray(train_posteriors)
        validation_posteriors = np.asarray(validation_posteriors)
        if train_posteriors.shape != train_fingerprints.shape:
            raise ValueError("training posteriors do not align")
        if validation_posteriors.shape != validation_fingerprints.shape:
            raise ValueError("validation posteriors do not align")
    if vram_limit_gib < 0:
        raise ValueError("vram_limit_gib must be non-negative")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        if vram_limit_gib:
            configure_cuda_memory_limit(vram_limit_gib)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "vocab_size": len(stoi),
        "fp_bits": int(fp_bits),
        "formula_dim": int(train_formulas.shape[1]),
        "d_model": int(d_model),
        "layers": int(layers),
        "heads": int(heads),
        "maxlen": int(maxlen),
        "dropout": float(dropout),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "seed": int(seed),
        "vram_limit_gib": float(vram_limit_gib),
        "train_rows": int(len(train_sequences)),
        "validation_rows": int(len(validation_sequences)),
        "initial_checkpoint": (
            str(initial_checkpoint) if initial_checkpoint is not None else None
        ),
        "adaptation": (
            {
                "posterior_threshold_low": float(posterior_threshold_low),
                "posterior_threshold_high": float(posterior_threshold_high),
                "oracle_probability": float(oracle_probability),
            }
            if train_posteriors is not None
            else None
        ),
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=1) + "\n",
        encoding="utf-8",
    )
    (output_dir / "vocab.json").write_text(
        json.dumps(stoi, indent=1) + "\n",
        encoding="utf-8",
    )
    model = FingerprintFormulaGenerator(
        vocab_size=len(stoi),
        fp_bits=fp_bits,
        formula_dim=train_formulas.shape[1],
        d_model=d_model,
        layers=layers,
        heads=heads,
        maxlen=maxlen,
        dropout=dropout,
    ).to(device)
    if initial_checkpoint is not None:
        initial = torch.load(
            initial_checkpoint,
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(initial["model"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    pad_id = stoi["<pad>"]
    rng = np.random.default_rng(seed)
    history: list[dict] = []
    start_time = time.time()
    for epoch in range(epochs):
        order = rng.permutation(len(train_sequences))
        model.train()
        running = 0.0
        batches = 0
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            batch_fingerprints = np.array(
                train_fingerprints[rows],
                dtype=np.float32,
                copy=True,
            )
            if train_posteriors is not None:
                thresholds = rng.uniform(
                    posterior_threshold_low,
                    posterior_threshold_high,
                    size=len(rows),
                ).astype(np.float32)
                noisy = binarize_posterior_rows(
                    train_posteriors[rows],
                    thresholds,
                )
                if oracle_probability:
                    use_oracle = rng.random(len(rows)) < oracle_probability
                    noisy[use_oracle] = batch_fingerprints[use_oracle]
                batch_fingerprints = noisy
            targets = make_targets(
                [train_sequences[int(row)] for row in rows],
                pad_id,
                device,
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = model(
                    torch.as_tensor(
                        batch_fingerprints,
                        dtype=torch.float32,
                        device=device,
                    ),
                    torch.as_tensor(
                        train_formulas[rows],
                        dtype=torch.float32,
                        device=device,
                    ),
                    torch.as_tensor(
                        train_masses[rows],
                        dtype=torch.float32,
                        device=device,
                    ),
                    targets[:, :-1],
                )
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                targets[:, 1:].reshape(-1),
                ignore_index=pad_id,
            )
            if not math.isfinite(float(loss.detach())):
                raise FloatingPointError("non-finite fingerprint decoder loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss.detach())
            batches += 1
            if log_every and batches % log_every == 0:
                vram = (
                    torch.cuda.max_memory_allocated() / 1024**3
                    if device.type == "cuda"
                    else 0.0
                )
                print(
                    f"[fp-decoder] epoch={epoch + 1} batch={batches} "
                    f"loss={running / batches:.5f} "
                    f"elapsed={time.time() - start_time:.0f}s "
                    f"vram={vram:.3f}GiB",
                    flush=True,
                )
        validation_loss = _validation_loss(
            model,
            (
                binarize_posterior_rows(
                    validation_posteriors,
                    np.full(
                        len(validation_posteriors),
                        (posterior_threshold_low + posterior_threshold_high) / 2.0,
                        dtype=np.float32,
                    ),
                )
                if validation_posteriors is not None
                else validation_fingerprints
            ),
            validation_formulas,
            validation_masses,
            validation_sequences,
            pad_id=pad_id,
            batch_size=batch_size,
            device=device,
        )
        record = {
            "epoch": epoch + 1,
            "train_loss": running / max(batches, 1),
            "validation_loss_diagnostic": validation_loss,
            "seconds": round(time.time() - start_time, 1),
            "vram_gib": round(
                torch.cuda.max_memory_allocated() / 1024**3
                if device.type == "cuda"
                else 0.0,
                3,
            ),
        }
        history.append(record)
        print(f"[fp-decoder] {json.dumps(record)}", flush=True)
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": config,
                "stoi": stoi,
                "history": history,
                "epoch": epoch + 1,
            },
            output_dir / "last.pt",
        )
        (output_dir / "metrics.json").write_text(
            json.dumps(history, indent=1) + "\n",
            encoding="utf-8",
        )
    report = {
        "config": config,
        "epochs": history,
        "seconds": round(time.time() - start_time, 1),
        "checkpoint": str(output_dir / "last.pt"),
        "note": "Fixed training schedule; validation loss is diagnostic only.",
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=1) + "\n",
        encoding="utf-8",
    )
    return report


def load_checkpoint(
    path: str | Path,
    *,
    stoi: dict[str, int],
    device: torch.device,
) -> tuple[FingerprintFormulaGenerator, dict[str, int], dict]:
    """Load a generator checkpoint and its token vocabulary."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = checkpoint["config"]
    model = FingerprintFormulaGenerator(
        vocab_size=len(stoi),
        fp_bits=int(config["fp_bits"]),
        formula_dim=int(config["formula_dim"]),
        d_model=int(config["d_model"]),
        layers=int(config["layers"]),
        heads=int(config["heads"]),
        maxlen=int(config["maxlen"]),
        dropout=float(config["dropout"]),
    )
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), dict(stoi), config


@torch.inference_mode()
def beam_search_decode(
    model: FingerprintFormulaGenerator,
    fingerprint: np.ndarray,
    formula_vector: np.ndarray,
    mass: np.ndarray | float,
    *,
    stoi: dict[str, int],
    beam_width: int = 25,
    maxlen: int | None = None,
    device: torch.device,
) -> list[tuple[list[int], float]]:
    """Decode one fingerprint/formula query with a causal beam search."""
    if beam_width < 1:
        raise ValueError("beam_width must be positive")
    fingerprint = np.asarray(fingerprint, dtype=np.float32).ravel()
    formula_vector = np.asarray(formula_vector, dtype=np.float32).ravel()
    mass_values = np.asarray(mass, dtype=np.float32).ravel()
    if mass_values.size != 1:
        raise ValueError("mass must contain one value")
    if fingerprint.shape != (model.fp_proj[0].in_features,):
        raise ValueError("fingerprint size does not match checkpoint")
    if formula_vector.shape != (model.formula_proj[0].in_features,):
        raise ValueError("formula vector size does not match checkpoint")
    length_limit = int(maxlen or model.maxlen)
    if length_limit < 2 or length_limit > model.maxlen:
        raise ValueError("maxlen must be between 2 and model.maxlen")
    bos = stoi["<bos>"]
    eos = stoi["<eos>"]
    memory = model.encode_condition(
        torch.as_tensor(fingerprint[None], device=device),
        torch.as_tensor(formula_vector[None], device=device),
        torch.as_tensor(mass_values[None], device=device),
    )

    active: list[tuple[list[int], float]] = [([bos], 0.0)]
    finished: list[tuple[list[int], float]] = []
    for _ in range(length_limit - 1):
        if not active:
            break
        targets = torch.as_tensor(
            [sequence for sequence, _ in active],
            dtype=torch.long,
            device=device,
        )
        candidate_memory = memory.expand(len(active), -1, -1)
        logits = model.decode_logits(candidate_memory, targets)[:, -1]
        log_probs = F.log_softmax(logits.float(), dim=-1)
        log_probs[:, [stoi["<pad>"], bos]] = -math.inf
        top_k = min(beam_width * 2, log_probs.shape[-1])
        values, token_ids = torch.topk(log_probs, top_k, dim=-1)
        values = values.cpu().tolist()
        token_ids = token_ids.cpu().tolist()
        expanded: list[tuple[list[int], float]] = []
        for row, (sequence, score) in enumerate(active):
            for value, token in zip(values[row], token_ids[row], strict=True):
                new_sequence = sequence + [int(token)]
                new_score = float(score + value)
                if int(token) == eos:
                    finished.append((new_sequence, new_score))
                else:
                    expanded.append((new_sequence, new_score))
        expanded.sort(key=lambda item: item[1], reverse=True)
        active = expanded[:beam_width]

    finished.extend(active)
    unique: dict[tuple[int, ...], float] = {}
    for sequence, score in finished:
        key = tuple(sequence)
        unique[key] = max(unique.get(key, -math.inf), float(score))
    ordered = sorted(unique.items(), key=lambda item: item[1], reverse=True)
    return [(list(sequence), float(score)) for sequence, score in ordered[:beam_width]]


def decode_sequence(ids: Iterable[int], itos: dict[int, str]) -> str:
    """Decode token ids into SMILES, dropping boundaries and stopping at EOS."""
    output: list[str] = []
    for token_id in ids:
        token = itos.get(int(token_id), "")
        if token == "<eos>":
            break
        if not token or token.startswith("<"):
            continue
        output.append(token)
    return "".join(output)


def generate_posterior_band_candidates(
    model: FingerprintFormulaGenerator,
    posterior: np.ndarray,
    formula_vector: np.ndarray,
    mass: np.ndarray | float,
    *,
    stoi: dict[str, int],
    threshold_low: float,
    threshold_high: float,
    num_queries: int,
    beam_width: int,
    maxlen: int,
    device: torch.device,
) -> list[list[tuple[str, float]]]:
    """Generate candidates from each thresholded query in a posterior band."""
    queries = density_query_band(
        posterior,
        threshold_low=threshold_low,
        threshold_high=threshold_high,
        num_queries=num_queries,
    )
    itos = {index: token for token, index in stoi.items()}
    output: list[list[tuple[str, float]]] = []
    for query in queries:
        beams = beam_search_decode(
            model,
            query.astype(np.float32),
            formula_vector,
            mass,
            stoi=stoi,
            beam_width=beam_width,
            maxlen=maxlen,
            device=device,
        )
        candidates: list[tuple[str, float]] = []
        seen: set[str] = set()
        for sequence, score in beams:
            smiles = decode_sequence(sequence, itos)
            if not smiles or smiles in seen:
                continue
            seen.add(smiles)
            candidates.append((smiles, float(score)))
        output.append(candidates)
    return output


def evaluate_generated_candidates(
    queries: pd.DataFrame,
    generated_by_query: dict[str, Iterable[tuple[str, float]]],
    *,
    fingerprints_by_query: dict[str, np.ndarray] | None = None,
    max_candidates: int = 25,
) -> dict:
    """Filter generated SMILES and report exact InChIKey14 retrieval metrics."""
    required = {"key14", "formula"}
    missing = required - set(queries.columns)
    if missing:
        raise ValueError(f"missing query columns: {sorted(missing)}")
    if queries["key14"].astype(str).duplicated().any():
        raise ValueError("query keys must be unique")
    if max_candidates < 1:
        raise ValueError("max_candidates must be positive")
    rows: list[dict] = []
    for query in queries.itertuples(index=False):
        truth = str(query.key14)
        fingerprint = None
        if fingerprints_by_query is not None:
            fingerprint = fingerprints_by_query.get(truth)
        candidates = filter_formula_candidates(
            generated_by_query.get(truth, ()),
            target_formula=str(query.formula),
            query_fingerprint=fingerprint,
            max_candidates=max_candidates,
        )
        keys = [str(candidate["key"]) for candidate in candidates]
        rank = keys.index(truth) + 1 if truth in keys else None
        rows.append(
            {
                "key14": truth,
                "rank": rank,
                "n_valid": len(candidates),
                "keys": keys,
                "smiles": [candidate["smiles"] for candidate in candidates],
            }
        )
    ranks = [row["rank"] for row in rows if row["rank"] is not None]
    denominator = max(len(rows), 1)
    return {
        "n": len(rows),
        "generated_ok": sum(row["n_valid"] > 0 for row in rows),
        "recall25": len(ranks) / denominator,
        "top1": sum(rank == 1 for rank in ranks) / denominator,
        "mrr": sum(1.0 / rank for rank in ranks) / denominator,
        "rows": rows,
    }


def evaluate_posterior_decoder(
    model: FingerprintFormulaGenerator,
    queries: pd.DataFrame,
    posteriors: np.ndarray,
    *,
    stoi: dict[str, int],
    threshold_low: float,
    threshold_high: float,
    num_queries: int,
    beam_width: int,
    maxlen: int,
    device: torch.device,
    max_candidates: int = 25,
) -> dict:
    """Evaluate formula-oracle generation from spectrum fingerprint posteriors."""
    required = {"key14", "formula", "neutral_mass"}
    missing = required - set(queries.columns)
    if missing:
        raise ValueError(f"missing query columns: {sorted(missing)}")
    probabilities = np.asarray(posteriors, dtype=np.float32)
    if probabilities.ndim != 2 or len(probabilities) != len(queries):
        raise ValueError("posteriors must align with query rows")
    rows: list[dict] = []
    for row_index, query in enumerate(queries.itertuples(index=False)):
        reference_queries = density_query_band(
            probabilities[row_index],
            threshold_low=threshold_low,
            threshold_high=threshold_high,
            num_queries=num_queries,
        )
        candidate_lists = generate_posterior_band_candidates(
            model,
            probabilities[row_index],
            encode_formula(str(query.formula)),
            float(query.neutral_mass),
            stoi=stoi,
            threshold_low=threshold_low,
            threshold_high=threshold_high,
            num_queries=num_queries,
            beam_width=beam_width,
            maxlen=maxlen,
            device=device,
        )
        ranked = rank_consensus_candidates(
            candidate_lists,
            target_formula=str(query.formula),
            reference_fingerprints=reference_queries,
            max_candidates=max_candidates,
        )
        keys = [str(candidate["key"]) for candidate in ranked]
        truth = str(query.key14)
        rank = keys.index(truth) + 1 if truth in keys else None
        rows.append(
            {
                "key14": truth,
                "rank": rank,
                "n_valid": len(ranked),
                "candidates": ranked,
            }
        )
    denominator = max(len(rows), 1)
    ranks = [row["rank"] for row in rows if row["rank"] is not None]
    return {
        "n": len(rows),
        "generated_ok": sum(row["n_valid"] > 0 for row in rows),
        "recall25": len(ranks) / denominator,
        "top1": sum(rank == 1 for rank in ranks) / denominator,
        "mrr": sum(1.0 / rank for rank in ranks) / denominator,
        "rows": rows,
    }


@torch.inference_mode()
def predict_spectrum_fingerprint_probabilities(
    model,
    config: dict,
    query: pd.DataFrame,
    embeddings: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 2048,
) -> np.ndarray:
    """Run the spectrum fingerprint encoder on row-aligned query inputs."""
    try:
        from .train_spectrum_fp_predictor import (
            build_metadata_block,
            build_peak_block,
        )
    except ImportError:
        from train_spectrum_fp_predictor import (
            build_metadata_block,
            build_peak_block,
        )

    values = query.copy()
    values = values.rename(
        columns={
            "ms2_mzs": "mz",
            "ms2_it": "intensity",
        }
    )
    for column, default in (
        ("collision_energy_ev", 0.0),
        ("adduct", ""),
        ("instrument", "Other"),
    ):
        if column not in values:
            values[column] = default
    missing = {"mz", "intensity", "precursor_mz"} - set(values.columns)
    if missing:
        raise ValueError(f"missing spectrum columns: {sorted(missing)}")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    embedding_values = np.asarray(embeddings, dtype=np.float32)
    if embedding_values.ndim != 2 or len(embedding_values) != len(values):
        raise ValueError("embeddings must be 2-D and align with query rows")
    model.eval()
    batches = []
    for start in range(0, len(values), batch_size):
        stop = start + batch_size
        batch_values = values.iloc[start:stop].reset_index(drop=True)
        peaks, mask = build_peak_block(
            batch_values,
            max_peaks=int(config["max_peaks"]),
        )
        metadata = build_metadata_block(batch_values)
        logits = model(
            torch.as_tensor(peaks, dtype=torch.float32, device=device),
            torch.as_tensor(mask, dtype=torch.bool, device=device),
            torch.as_tensor(metadata, dtype=torch.float32, device=device),
            torch.tensor(
                embedding_values[start:stop],
                dtype=torch.float32,
                device=device,
            ),
        )
        batches.append(torch.sigmoid(logits.float()).cpu().numpy())
    if not batches:
        return np.empty((0, int(config["fp_bits"])), dtype=np.float32)
    return np.concatenate(batches, axis=0)


def generate_oracle_fingerprint_candidates(
    model: FingerprintFormulaGenerator,
    queries: pd.DataFrame,
    *,
    stoi: dict[str, int],
    beam_width: int,
    maxlen: int,
    fp_bits: int,
    device: torch.device,
    limit: int = 0,
) -> dict[str, list[tuple[str, float]]]:
    """Generate candidates using oracle Morgan fingerprints and formulas."""
    required = {"key14", "smiles", "formula"}
    missing = required - set(queries.columns)
    if missing:
        raise ValueError(f"missing query columns: {sorted(missing)}")
    values = queries.reset_index(drop=True)
    if limit:
        values = values.iloc[:limit].reset_index(drop=True)
    fingerprints = morgan_fingerprints(
        values["smiles"].astype(str),
        radius=2,
        fp_bits=fp_bits,
    )
    itos = {index: token for token, index in stoi.items()}
    generated: dict[str, list[tuple[str, float]]] = {}
    for row_index, query in enumerate(values.itertuples(index=False)):
        mass = float(
            getattr(
                query,
                "neutral_mass",
                _molecule_mass(str(query.smiles)),
            )
        )
        beams = beam_search_decode(
            model,
            fingerprints[row_index],
            encode_formula(str(query.formula)),
            mass,
            stoi=stoi,
            beam_width=beam_width,
            maxlen=maxlen,
            device=device,
        )
        decoded: list[tuple[str, float]] = []
        seen: set[str] = set()
        for sequence, score in beams:
            smiles = decode_sequence(sequence, itos)
            if not smiles or smiles in seen:
                continue
            seen.add(smiles)
            decoded.append((smiles, float(score)))
        generated[str(query.key14)] = decoded
    return generated


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the reproducible training/evaluation command interface."""
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("train")
    train.add_argument("--structures", required=True, type=Path)
    train.add_argument("--out", required=True, type=Path)
    train.add_argument("--exclude-query", action="append", default=[], type=Path)
    train.add_argument("--epochs", type=int, default=8)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--fp-bits", type=int, default=2048)
    train.add_argument("--d-model", type=int, default=256)
    train.add_argument("--layers", type=int, default=4)
    train.add_argument("--heads", type=int, default=8)
    train.add_argument("--maxlen", type=int, default=160)
    train.add_argument("--dropout", type=float, default=0.1)
    train.add_argument("--lr", type=float, default=3e-4)
    train.add_argument("--weight-decay", type=float, default=1e-4)
    train.add_argument("--seed", type=int, default=2026)
    train.add_argument("--val-fraction", type=float, default=0.05)
    train.add_argument("--max-train-keys", type=int, default=80_000)
    train.add_argument("--max-validation-keys", type=int, default=2_000)
    train.add_argument("--vram-limit-gib", type=float, default=7.0)
    train.add_argument("--log-every", type=int, default=50)
    train.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    oracle = subparsers.add_parser("eval-oracle")
    oracle.add_argument("--checkpoint", required=True, type=Path)
    oracle.add_argument("--queries", required=True, type=Path)
    oracle.add_argument("--out", required=True, type=Path)
    oracle.add_argument("--vocab", type=Path)
    oracle.add_argument("--beam-width", type=int, default=100)
    oracle.add_argument("--maxlen", type=int, default=0)
    oracle.add_argument("--fp-bits", type=int, default=2048)
    oracle.add_argument("--limit", type=int, default=0)
    oracle.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    spectrum = subparsers.add_parser("eval-spectrum")
    spectrum.add_argument("--decoder-checkpoint", required=True, type=Path)
    spectrum.add_argument("--spectrum-checkpoint", required=True, type=Path)
    spectrum.add_argument("--query", required=True, type=Path)
    spectrum.add_argument("--embeddings", required=True, type=Path)
    spectrum.add_argument("--out", required=True, type=Path)
    spectrum.add_argument("--vocab", type=Path)
    spectrum.add_argument("--threshold-low", type=float, default=0.2)
    spectrum.add_argument("--threshold-high", type=float, default=0.8)
    spectrum.add_argument("--num-queries", type=int, default=20)
    spectrum.add_argument("--beam-width", type=int, default=8)
    spectrum.add_argument("--maxlen", type=int, default=0)
    spectrum.add_argument("--fp-bits", type=int, default=2048)
    spectrum.add_argument("--limit", type=int, default=0)
    spectrum.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    calibration = subparsers.add_parser("calibrate-spectrum-fp")
    calibration.add_argument("--spectrum-checkpoint", required=True, type=Path)
    calibration.add_argument("--query", required=True, type=Path)
    calibration.add_argument("--embeddings", required=True, type=Path)
    calibration.add_argument("--out", required=True, type=Path)
    calibration.add_argument("--exclude-query", action="append", default=[], type=Path)
    calibration.add_argument("--instrument", default="timsTOF")
    calibration.add_argument("--max-rows", type=int, default=4096)
    calibration.add_argument("--seed", type=int, default=2026)
    calibration.add_argument("--fp-bits", type=int, default=2048)
    calibration.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser


def run_oracle_evaluation(
    *,
    checkpoint_path: str | Path,
    queries_path: str | Path,
    output_path: str | Path,
    beam_width: int,
    maxlen: int,
    fp_bits: int,
    limit: int,
    device: torch.device,
    vocab_path: str | Path | None = None,
) -> dict:
    """Evaluate a decoder with oracle formula and oracle Morgan fingerprints."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    stoi = checkpoint.get("stoi")
    if stoi is None:
        resolved_vocab = (
            Path(vocab_path)
            if vocab_path is not None
            else checkpoint_path.parent / "vocab.json"
        )
        stoi = json.loads(resolved_vocab.read_text(encoding="utf-8"))
    config = checkpoint["config"]
    if int(fp_bits) != int(config["fp_bits"]):
        raise ValueError(
            f"requested fp_bits={fp_bits} does not match checkpoint "
            f"fp_bits={config['fp_bits']}"
        )
    model, stoi, _ = load_checkpoint(
        checkpoint_path,
        stoi={str(token): int(index) for token, index in stoi.items()},
        device=device,
    )
    queries = pd.read_parquet(queries_path).reset_index(drop=True)
    generated = generate_oracle_fingerprint_candidates(
        model,
        queries,
        stoi=stoi,
        beam_width=beam_width,
        maxlen=maxlen or int(config["maxlen"]),
        fp_bits=fp_bits,
        device=device,
        limit=limit,
    )
    selected = queries.iloc[:limit] if limit else queries
    fingerprint_matrix = morgan_fingerprints(
        selected["smiles"].astype(str),
        radius=2,
        fp_bits=fp_bits,
    )
    fingerprints_by_query = {
        str(key): fingerprint_matrix[index]
        for index, key in enumerate(selected["key14"].astype(str))
    }
    result = evaluate_generated_candidates(
        selected.reset_index(drop=True),
        generated,
        fingerprints_by_query=fingerprints_by_query,
        max_candidates=25,
    )
    result.update(
        {
            "checkpoint": str(checkpoint_path),
            "queries": str(queries_path),
            "beam_width": int(beam_width),
            "maxlen": int(maxlen or int(config["maxlen"])),
            "formula_source": "oracle",
            "fingerprint_source": "oracle_morgan_r2",
            "oracle_formula": True,
            "oracle_fingerprint": True,
            "end_to_end": False,
        }
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=1) + "\n",
        encoding="utf-8",
    )
    return result


def run_spectrum_evaluation(
    *,
    decoder_checkpoint_path: str | Path,
    spectrum_checkpoint_path: str | Path,
    query_path: str | Path,
    embeddings_path: str | Path,
    output_path: str | Path,
    threshold_low: float,
    threshold_high: float,
    num_queries: int,
    beam_width: int,
    maxlen: int,
    fp_bits: int,
    limit: int,
    device: torch.device,
    vocab_path: str | Path | None = None,
) -> dict:
    """Evaluate formula-oracle decoding from predicted spectrum fingerprints."""
    try:
        from .train_spectrum_fp_predictor import SpectrumFingerprintModel
    except ImportError:
        from train_spectrum_fp_predictor import SpectrumFingerprintModel

    decoder_checkpoint_path = Path(decoder_checkpoint_path)
    decoder_checkpoint = torch.load(
        decoder_checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    stoi = decoder_checkpoint.get("stoi")
    if stoi is None:
        resolved_vocab = (
            Path(vocab_path)
            if vocab_path is not None
            else decoder_checkpoint_path.parent / "vocab.json"
        )
        stoi = json.loads(resolved_vocab.read_text(encoding="utf-8"))
    decoder, stoi, decoder_config = load_checkpoint(
        decoder_checkpoint_path,
        stoi={str(token): int(index) for token, index in stoi.items()},
        device=device,
    )
    if int(fp_bits) != int(decoder_config["fp_bits"]):
        raise ValueError("fp_bits does not match decoder checkpoint")

    spectrum_checkpoint = torch.load(
        spectrum_checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    spectrum_config = spectrum_checkpoint["config"]
    if int(fp_bits) != int(spectrum_config["fp_bits"]):
        raise ValueError("fp_bits does not match spectrum checkpoint")
    spectrum_model = SpectrumFingerprintModel(
        embedding_dim=int(spectrum_config["embedding_dim"]),
        fp_bits=int(spectrum_config["fp_bits"]),
        hidden_dim=int(spectrum_config["hidden_dim"]),
        dropout=float(spectrum_config["dropout"]),
    )
    spectrum_model.load_state_dict(spectrum_checkpoint["model"])
    spectrum_model = spectrum_model.to(device).eval()

    query = pd.read_parquet(query_path).reset_index(drop=True)
    embeddings = np.load(embeddings_path, mmap_mode="r")
    if len(query) != len(embeddings):
        raise ValueError("query and embedding rows differ")
    if limit:
        query = query.iloc[:limit].reset_index(drop=True)
        embeddings = embeddings[:limit]
    posterior = predict_spectrum_fingerprint_probabilities(
        spectrum_model,
        spectrum_config,
        query,
        embeddings,
        device=device,
    )
    result = evaluate_posterior_decoder(
        decoder,
        query,
        posterior,
        stoi=stoi,
        threshold_low=threshold_low,
        threshold_high=threshold_high,
        num_queries=num_queries,
        beam_width=beam_width,
        maxlen=maxlen or int(decoder_config["maxlen"]),
        device=device,
    )
    result.update(
        {
            "decoder_checkpoint": str(decoder_checkpoint_path),
            "spectrum_checkpoint": str(spectrum_checkpoint_path),
            "queries": str(query_path),
            "embeddings": str(embeddings_path),
            "threshold_low": float(threshold_low),
            "threshold_high": float(threshold_high),
            "num_queries": int(num_queries),
            "beam_width": int(beam_width),
            "maxlen": int(maxlen or int(decoder_config["maxlen"])),
            "formula_source": "oracle",
            "fingerprint_source": "spectrum_posterior",
            "oracle_formula": True,
            "oracle_fingerprint": False,
            "end_to_end": False,
        }
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=1) + "\n",
        encoding="utf-8",
    )
    return result


def run_spectrum_fp_calibration(
    *,
    spectrum_checkpoint_path: str | Path,
    query_path: str | Path,
    embeddings_path: str | Path,
    output_path: str | Path,
    excluded_keys: set[str],
    instrument: str,
    max_rows: int,
    seed: int,
    fp_bits: int,
    device: torch.device,
) -> dict:
    """Calibrate fingerprint query thresholds on non-evaluation spectra."""
    try:
        from .train_spectrum_fp_predictor import SpectrumFingerprintModel
    except ImportError:
        from train_spectrum_fp_predictor import SpectrumFingerprintModel

    if max_rows < 1:
        raise ValueError("max_rows must be positive")
    spectrum_checkpoint = torch.load(
        spectrum_checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    config = spectrum_checkpoint["config"]
    if int(fp_bits) != int(config["fp_bits"]):
        raise ValueError("fp_bits does not match spectrum checkpoint")
    model = SpectrumFingerprintModel(
        embedding_dim=int(config["embedding_dim"]),
        fp_bits=int(config["fp_bits"]),
        hidden_dim=int(config["hidden_dim"]),
        dropout=float(config["dropout"]),
    )
    model.load_state_dict(spectrum_checkpoint["model"])
    model = model.to(device).eval()

    parquet = pq.ParquetFile(query_path)
    available = set(parquet.schema_arrow.names)
    key_column = "key14" if "key14" in available else "key"
    mz_column = "ms2_mzs" if "ms2_mzs" in available else "mz"
    intensity_column = "ms2_it" if "ms2_it" in available else "intensity"
    columns = [
        column
        for column in (
            key_column,
            "smiles",
            "instrument",
            mz_column,
            intensity_column,
            "precursor_mz",
            "neutral_mass",
            "adduct",
            "collision_energy_ev",
        )
        if column in available
    ]
    missing = {
        key_column,
        "smiles",
        "instrument",
        mz_column,
        intensity_column,
        "precursor_mz",
    } - set(columns)
    if missing:
        raise ValueError(f"missing calibration columns: {sorted(missing)}")
    if parquet.metadata.num_rows != len(np.load(embeddings_path, mmap_mode="r")):
        raise ValueError("embedding rows do not align with calibration table")
    frame = pd.read_parquet(query_path, columns=columns).reset_index(drop=True)
    frame["_source_index"] = np.arange(len(frame), dtype=np.int64)
    frame = frame.loc[
        frame["instrument"]
        .astype(str)
        .str.contains(str(instrument), case=False, na=False)
    ]
    frame = frame.loc[
        ~frame[key_column].astype(str).isin(
            {str(key) for key in excluded_keys}
        )
    ].reset_index(drop=True)
    if len(frame) > max_rows:
        frame = frame.sample(n=max_rows, random_state=seed).reset_index(drop=True)
    if not len(frame):
        raise ValueError("no calibration spectra after filtering")
    frame = frame.rename(
        columns={
            mz_column: "mz",
            intensity_column: "intensity",
        }
    )
    full_embeddings = np.load(embeddings_path, mmap_mode="r")
    indices = frame["_source_index"].to_numpy(dtype=np.int64)
    embeddings = np.asarray(full_embeddings[indices], dtype=np.float32)
    posterior = predict_spectrum_fingerprint_probabilities(
        model,
        config,
        frame,
        embeddings,
        device=device,
    )
    targets = morgan_fingerprints(
        frame["smiles"].astype(str),
        radius=2,
        fp_bits=fp_bits,
    )
    result = calibrate_fingerprint_threshold_band(
        posterior,
        targets,
        density_ratio_band=(0.85, 1.25),
    )
    result.update(
        {
            "spectrum_checkpoint": str(spectrum_checkpoint_path),
            "query": str(query_path),
            "embeddings": str(embeddings_path),
            "instrument": str(instrument),
            "excluded_keys": len(excluded_keys),
            "source_rows": int(len(frame)),
        }
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=1) + "\n",
        encoding="utf-8",
    )
    return result


def _load_ordered_keys(path: str | Path) -> list[str]:
    """Load a decoder split file and reject ambiguous duplicate keys."""
    frame = pd.read_parquet(path)
    key_column = "key14" if "key14" in frame.columns else "key"
    if key_column not in frame.columns:
        raise ValueError(f"split file has no key column: {path}")
    keys = frame[key_column].astype(str).tolist()
    if len(keys) != len(set(keys)):
        raise ValueError(f"split file contains duplicate keys: {path}")
    if not keys:
        raise ValueError(f"split file is empty: {path}")
    return keys


def run_posterior_adaptation(
    *,
    structures_path: str | Path,
    train_keys_path: str | Path,
    validation_keys_path: str | Path,
    spectrum_table_path: str | Path,
    spectrum_embeddings_path: str | Path,
    spectrum_checkpoint_path: str | Path,
    decoder_checkpoint_path: str | Path,
    output_dir: str | Path,
    threshold_low: float,
    threshold_high: float,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    oracle_probability: float,
    seed: int,
    vram_limit_gib: float,
    log_every: int,
    device: torch.device,
) -> dict:
    """Adapt a decoder to the binary fingerprints predicted from paired spectra."""
    try:
        from .train_spectrum_fp_predictor import SpectrumFingerprintModel
    except ImportError:
        from train_spectrum_fp_predictor import SpectrumFingerprintModel

    if not 0.0 <= threshold_low <= threshold_high <= 1.0:
        raise ValueError("thresholds must satisfy 0 <= low <= high <= 1")
    if not 0.0 <= oracle_probability <= 1.0:
        raise ValueError("oracle_probability must be between 0 and 1")

    decoder_checkpoint_path = Path(decoder_checkpoint_path)
    decoder_checkpoint = torch.load(
        decoder_checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    decoder_config = decoder_checkpoint["config"]
    stoi = decoder_checkpoint.get("stoi")
    if stoi is None:
        stoi = json.loads(
            (decoder_checkpoint_path.parent / "vocab.json").read_text(
                encoding="utf-8"
            )
        )
    stoi = {str(token): int(index) for token, index in stoi.items()}

    train_keys = _load_ordered_keys(train_keys_path)
    validation_keys = _load_ordered_keys(validation_keys_path)
    if set(train_keys) & set(validation_keys):
        raise ValueError("train and validation keys overlap")
    ordered_keys = train_keys + validation_keys

    structures = pd.read_parquet(
        structures_path,
        columns=["key14", "smiles", "formula"],
    )
    structures["key14"] = structures["key14"].astype(str)
    if structures["key14"].duplicated().any():
        raise ValueError("structures table contains duplicate key14 values")
    structures = structures.set_index("key14")
    missing_structure_keys = set(ordered_keys) - set(structures.index)
    if missing_structure_keys:
        raise ValueError(
            "structures table is missing split keys: "
            f"{sorted(missing_structure_keys)[:5]}"
        )
    train_frame = structures.loc[train_keys].reset_index()
    validation_frame = structures.loc[validation_keys].reset_index()

    fp_bits = int(decoder_config["fp_bits"])
    maxlen = int(decoder_config["maxlen"])
    train_dataset = build_structure_dataset(
        train_frame,
        stoi=stoi,
        fp_bits=fp_bits,
        maxlen=maxlen,
    )
    validation_dataset = build_structure_dataset(
        validation_frame,
        stoi=stoi,
        fp_bits=fp_bits,
        maxlen=maxlen,
    )

    parquet = pq.ParquetFile(spectrum_table_path)
    available = set(parquet.schema_arrow.names)
    key_column = "key14" if "key14" in available else "key"
    mz_column = "ms2_mzs" if "ms2_mzs" in available else "mz"
    intensity_column = "ms2_it" if "ms2_it" in available else "intensity"
    required = {key_column, mz_column, intensity_column, "precursor_mz"}
    missing_columns = required - available
    if missing_columns:
        raise ValueError(
            f"spectrum table missing columns: {sorted(missing_columns)}"
        )
    columns = [
        column
        for column in (
            key_column,
            mz_column,
            intensity_column,
            "precursor_mz",
            "neutral_mass",
            "adduct",
            "collision_energy_ev",
            "instrument",
        )
        if column in available
    ]
    spectra = pd.read_parquet(spectrum_table_path, columns=columns)
    embeddings = np.load(spectrum_embeddings_path, mmap_mode="r")
    if len(spectra) != len(embeddings):
        raise ValueError("spectrum and embedding rows differ")
    spectra = spectra.rename(
        columns={
            mz_column: "mz",
            intensity_column: "intensity",
        }
    )
    spectra["_source_index"] = np.arange(len(spectra), dtype=np.int64)
    spectra[key_column] = spectra[key_column].astype(str)
    if "neutral_mass" not in spectra.columns:
        masses = np.concatenate(
            [train_dataset["masses"], validation_dataset["masses"]]
        ).ravel()
        spectra["neutral_mass"] = spectra[key_column].map(
            dict(zip(ordered_keys, masses, strict=True))
        )
    first_row_by_key = (
        spectra.drop_duplicates(key_column, keep="first")
        .set_index(key_column)["_source_index"]
        .to_dict()
    )
    missing_spectrum_keys = set(ordered_keys) - set(first_row_by_key)
    if missing_spectrum_keys:
        raise ValueError(
            "spectrum table is missing split keys: "
            f"{sorted(missing_spectrum_keys)[:5]}"
        )
    source_indices = np.asarray(
        [first_row_by_key[key] for key in ordered_keys],
        dtype=np.int64,
    )
    selected_spectra = spectra.iloc[source_indices].reset_index(drop=True)
    selected_embeddings = np.asarray(
        embeddings[source_indices],
        dtype=np.float32,
    )

    spectrum_checkpoint = torch.load(
        spectrum_checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    spectrum_config = spectrum_checkpoint["config"]
    if int(spectrum_config["fp_bits"]) != fp_bits:
        raise ValueError("spectrum and decoder fingerprint sizes differ")
    spectrum_model = SpectrumFingerprintModel(
        embedding_dim=int(spectrum_config["embedding_dim"]),
        fp_bits=int(spectrum_config["fp_bits"]),
        hidden_dim=int(spectrum_config["hidden_dim"]),
        dropout=float(spectrum_config["dropout"]),
    )
    spectrum_model.load_state_dict(spectrum_checkpoint["model"])
    spectrum_model = spectrum_model.to(device).eval()
    posterior = predict_spectrum_fingerprint_probabilities(
        spectrum_model,
        spectrum_config,
        selected_spectra,
        selected_embeddings,
        device=device,
    )
    train_rows = len(train_keys)
    train_posteriors = posterior[:train_rows]
    validation_posteriors = posterior[train_rows:]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = fit_generator_arrays(
        train_dataset["fingerprints"],
        train_dataset["formula_vectors"],
        train_dataset["masses"],
        train_dataset["sequences"],
        validation_dataset["fingerprints"],
        validation_dataset["formula_vectors"],
        validation_dataset["masses"],
        validation_dataset["sequences"],
        stoi=stoi,
        output_dir=output_dir,
        epochs=epochs,
        batch_size=batch_size,
        fp_bits=fp_bits,
        d_model=int(decoder_config["d_model"]),
        layers=int(decoder_config["layers"]),
        heads=int(decoder_config["heads"]),
        maxlen=maxlen,
        dropout=float(decoder_config["dropout"]),
        lr=lr,
        weight_decay=weight_decay,
        seed=seed,
        device=device,
        vram_limit_gib=vram_limit_gib,
        log_every=log_every,
        initial_checkpoint=decoder_checkpoint_path,
        train_posteriors=train_posteriors,
        validation_posteriors=validation_posteriors,
        posterior_threshold_low=threshold_low,
        posterior_threshold_high=threshold_high,
        oracle_probability=oracle_probability,
    )
    report.update(
        {
            "structures_path": str(structures_path),
            "spectrum_table_path": str(spectrum_table_path),
            "spectrum_embeddings_path": str(spectrum_embeddings_path),
            "spectrum_checkpoint_path": str(spectrum_checkpoint_path),
            "decoder_checkpoint_path": str(decoder_checkpoint_path),
            "train_rows": train_rows,
            "validation_rows": len(validation_keys),
            "spectrum_rows": int(len(selected_spectra)),
            "spectrum_duplicate_rows_ignored": int(
                len(spectra) - len(selected_spectra)
            ),
            "checkpoint": str(output_dir / "last.pt"),
        }
    )
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=1) + "\n",
        encoding="utf-8",
    )
    return report


def train_from_structure_artifacts(
    *,
    structures_path: str | Path,
    output_dir: str | Path,
    excluded_keys: set[str],
    epochs: int,
    batch_size: int,
    fp_bits: int = 2048,
    d_model: int = 256,
    layers: int = 4,
    heads: int = 8,
    maxlen: int = 160,
    dropout: float = 0.1,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    seed: int = 2026,
    val_fraction: float = 0.05,
    max_train_keys: int = 0,
    max_validation_keys: int = 0,
    vram_limit_gib: float = 7.0,
    log_every: int = 100,
    device: torch.device | None = None,
) -> dict:
    """Load unique structures, split by key and train the fingerprint decoder."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but unavailable")
    structures_path = Path(structures_path)
    available = set(pq.ParquetFile(structures_path).schema_arrow.names)
    columns = [
        column
        for column in ("key14", "smiles", "formula")
        if column in available
    ]
    missing = {"key14", "smiles", "formula"} - set(columns)
    if missing:
        raise ValueError(f"structures table missing columns: {sorted(missing)}")
    frame = pd.read_parquet(structures_path, columns=columns)
    train_frame, validation_frame = prepare_structure_tables(
        frame,
        excluded_keys=excluded_keys,
        seed=seed,
        val_fraction=val_fraction,
        max_train_keys=max_train_keys,
        max_validation_keys=max_validation_keys,
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"key14": train_frame["key14"].astype(str)}).to_parquet(
        output_dir / "train_keys.parquet",
        index=False,
    )
    pd.DataFrame(
        {"key14": validation_frame["key14"].astype(str)}
    ).to_parquet(
        output_dir / "validation_keys.parquet",
        index=False,
    )
    stoi = build_vocab(
        pd.concat(
            [train_frame["smiles"], validation_frame["smiles"]],
            ignore_index=True,
        ).astype(str)
    )
    train = build_structure_dataset(
        train_frame,
        stoi=stoi,
        fp_bits=fp_bits,
        maxlen=maxlen,
    )
    validation = build_structure_dataset(
        validation_frame,
        stoi=stoi,
        fp_bits=fp_bits,
        maxlen=maxlen,
    )
    print(
        "[fp-decoder] "
        f"structures={len(frame):,} excluded={len(excluded_keys):,} "
        f"train={len(train['keys']):,} validation={len(validation['keys']):,} "
        f"vocab={len(stoi):,}",
        flush=True,
    )
    report = fit_generator_arrays(
        train["fingerprints"],
        train["formula_vectors"],
        train["masses"],
        train["sequences"],
        validation["fingerprints"],
        validation["formula_vectors"],
        validation["masses"],
        validation["sequences"],
        stoi=stoi,
        output_dir=output_dir,
        epochs=epochs,
        batch_size=batch_size,
        fp_bits=fp_bits,
        d_model=d_model,
        layers=layers,
        heads=heads,
        maxlen=maxlen,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        seed=seed,
        device=device,
        vram_limit_gib=vram_limit_gib,
        log_every=log_every,
    )
    report.update(
        {
            "structures_path": str(structures_path),
            "excluded_keys": len(excluded_keys),
            "train_keys": len(train["keys"]),
            "validation_keys": len(validation["keys"]),
            "checkpoint": str(Path(output_dir) / "last.pt"),
        }
    )
    (Path(output_dir) / "report.json").write_text(
        json.dumps(report, indent=1) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    try:
        from .train_dreams_adapter import load_query_keys
    except ImportError:
        from train_dreams_adapter import load_query_keys

    args = build_arg_parser().parse_args()
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if args.command == "train":
        report = train_from_structure_artifacts(
            structures_path=args.structures,
            output_dir=args.out,
            excluded_keys=load_query_keys(args.exclude_query),
            epochs=args.epochs,
            batch_size=args.batch_size,
            fp_bits=args.fp_bits,
            d_model=args.d_model,
            layers=args.layers,
            heads=args.heads,
            maxlen=args.maxlen,
            dropout=args.dropout,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
            val_fraction=args.val_fraction,
            max_train_keys=args.max_train_keys,
            max_validation_keys=args.max_validation_keys,
            vram_limit_gib=args.vram_limit_gib,
            log_every=args.log_every,
            device=device,
        )
        print(json.dumps(report, indent=1), flush=True)
        return
    if args.command == "eval-oracle":
        result = run_oracle_evaluation(
            checkpoint_path=args.checkpoint,
            queries_path=args.queries,
            output_path=args.out,
            beam_width=args.beam_width,
            maxlen=args.maxlen,
            fp_bits=args.fp_bits,
            limit=args.limit,
            device=device,
            vocab_path=args.vocab,
        )
        print(
            json.dumps(
                {key: value for key, value in result.items() if key != "rows"},
                indent=1,
            ),
            flush=True,
        )
        return
    if args.command == "eval-spectrum":
        result = run_spectrum_evaluation(
            decoder_checkpoint_path=args.decoder_checkpoint,
            spectrum_checkpoint_path=args.spectrum_checkpoint,
            query_path=args.query,
            embeddings_path=args.embeddings,
            output_path=args.out,
            threshold_low=args.threshold_low,
            threshold_high=args.threshold_high,
            num_queries=args.num_queries,
            beam_width=args.beam_width,
            maxlen=args.maxlen,
            fp_bits=args.fp_bits,
            limit=args.limit,
            device=device,
            vocab_path=args.vocab,
        )
        print(
            json.dumps(
                {key: value for key, value in result.items() if key != "rows"},
                indent=1,
            ),
            flush=True,
        )
        return
    if args.command == "calibrate-spectrum-fp":
        result = run_spectrum_fp_calibration(
            spectrum_checkpoint_path=args.spectrum_checkpoint,
            query_path=args.query,
            embeddings_path=args.embeddings,
            output_path=args.out,
            excluded_keys=load_query_keys(args.exclude_query),
            instrument=args.instrument,
            max_rows=args.max_rows,
            seed=args.seed,
            fp_bits=args.fp_bits,
            device=device,
        )
        print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()

