"""Train the spectrum-to-SMILES generator on a single GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

try:
    from .prepare_gen_train import (
        collision_energy_mean,
        normalize_adduct,
        normalize_instrument,
    )
except ImportError:
    from prepare_gen_train import (
        collision_energy_mean,
        normalize_adduct,
        normalize_instrument,
    )

BIN_WIDTH = 0.5
BIN_OFFSET = 10.0
N_BINS = 2000
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>"]
TWO_LETTER_SYMBOLS = {
    "He",
    "Li",
    "Be",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "Cl",
    "Ar",
    "Ca",
    "Sc",
    "Ti",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
}
ADDUCTS = [
    "<unk>",
    "[M+H]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M-H]-",
    "[M-H2O-H]-",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
    "[2M+H]+",
    "[2M+Na]+",
    "[2M-H]-",
    "[M+FA-H]-",
    "[M+2H]2+",
]
INSTRUMENTS = ["<unk>", "timsTOF", "Orbitrap", "QTOF", "IonTrap", "Other"]


@dataclass
class LoadedDataset:
    spectra: np.ndarray
    precursors: np.ndarray
    metadata: np.ndarray
    adducts: np.ndarray
    instruments: np.ndarray
    stoi: dict[str, int]
    sequences: list[list[int]]
    keys: list[str]
    embeddings: np.ndarray | None = None


def tokenize_smiles(smiles: str) -> list[str]:
    """Split a SMILES string while keeping common two-letter elements intact."""
    out: list[str] = []
    i = 0
    while i < len(smiles):
        two = smiles[i : i + 2]
        if two in TWO_LETTER_SYMBOLS or two in {"se", "as"}:
            out.append(two)
            i += 2
        else:
            out.append(smiles[i])
            i += 1
    return out


def bin_spectrum(mzs, intensities, precursor_mz: float) -> tuple[np.ndarray, float]:
    """Convert peak lists into the fixed-width spectrum used by the model."""
    mz = np.asarray(mzs, dtype=np.float64)
    intensity = np.asarray(intensities, dtype=np.float64)
    if mz.shape != intensity.shape:
        raise ValueError("mz and intensity lengths differ")
    bins = ((mz - BIN_OFFSET) / BIN_WIDTH).astype(np.int64)
    weights = np.sqrt(np.clip(intensity, 0.0, None))
    valid = (bins >= 0) & (bins < N_BINS)
    vec = np.bincount(bins[valid], weights=weights[valid], minlength=N_BINS).astype(
        np.float32
    )
    total = float(vec.sum())
    if total > 0:
        vec /= total
    return vec, min(float(precursor_mz) / 1000.0, 2.0)


def adduct_id(value) -> int:
    value = normalize_adduct(value)
    try:
        return ADDUCTS.index(value)
    except ValueError:
        return 0


def instrument_id(value) -> int:
    value = normalize_instrument(value)
    try:
        return INSTRUMENTS.index(value)
    except ValueError:
        return 0


def metadata_vector(
    precursor_mz: float,
    neutral_mass: float,
    collision_energy: float,
    adduct: str,
) -> np.ndarray:
    """Compact inference-available conditioning for the generator."""
    ce = float(collision_energy) if np.isfinite(collision_energy) else 0.0
    mass = (
        float(neutral_mass) if np.isfinite(neutral_mass) and neutral_mass > 0 else 0.0
    )
    text = normalize_adduct(adduct)
    polarity = 1.0 if text.endswith("+") else -1.0 if text.endswith("-") else 0.0
    return np.asarray(
        [
            mass / 1000.0,
            min(max(ce, 0.0), 500.0) / 100.0,
            float(ce > 0),
            polarity,
        ],
        dtype=np.float32,
    )


def drop_peaks(
    spectra: torch.Tensor,
    min_keep: float = 0.25,
) -> torch.Tensor:
    """Sparsify spectra to mimic low-peak library spectra."""
    if min_keep >= 1.0:
        return spectra
    keep_fraction = min_keep + (1.0 - min_keep) * torch.rand(
        (spectra.shape[0], 1), device=spectra.device
    )
    keep = torch.rand_like(spectra) < keep_fraction
    out = spectra * keep
    return out / out.sum(dim=1, keepdim=True).clamp_min(1e-9)


def encode_smiles(smiles: str, stoi: dict[str, int], maxlen: int) -> list[int]:
    """Encode a SMILES string with explicit BOS/EOS boundaries."""
    body = [stoi[token] for token in tokenize_smiles(smiles) if token in stoi]
    return [stoi["<bos>"]] + body[: maxlen - 2] + [stoi["<eos>"]]


def build_vocab(smiles_values) -> dict[str, int]:
    tokens: set[str] = set()
    for smiles in smiles_values:
        tokens.update(tokenize_smiles(str(smiles)))
    ordered = SPECIAL_TOKENS + sorted(tokens)
    return {token: index for index, token in enumerate(ordered)}


def split_keys(keys, seed: int, val_fraction: float) -> tuple[list[str], list[str]]:
    ordered = sorted(
        (str(key) for key in keys),
        key=lambda key: hashlib.sha256(f"{seed}:{key}".encode()).hexdigest(),
    )
    n_val = max(2, int(len(ordered) * val_fraction))
    n_val = min(n_val, len(ordered) - 1)
    return ordered[n_val:], ordered[:n_val]


def gpu_allocator_fraction(limit_gib: float, total_gib: float) -> float:
    """Return the CUDA allocator fraction for a process-level memory cap."""
    if limit_gib <= 0:
        raise ValueError("VRAM limit must be positive")
    if total_gib <= 0:
        raise ValueError("total GPU memory must be positive")
    if limit_gib > total_gib:
        raise ValueError(
            f"VRAM limit {limit_gib:.2f} GiB exceeds total GPU memory "
            f"{total_gib:.2f} GiB"
        )
    return limit_gib / total_gib


def configure_cuda_memory_limit(limit_gib: float) -> float:
    """Cap this process's CUDA allocator on the current indexed device."""
    device_index = torch.cuda.current_device()
    total_gib = (
        torch.cuda.get_device_properties(device_index).total_memory / 1024**3
    )
    fraction = gpu_allocator_fraction(limit_gib, total_gib)
    torch.cuda.set_per_process_memory_fraction(fraction, device=device_index)
    return fraction


def conditioning_margin_loss(
    correct_loss: torch.Tensor,
    shuffled_loss: torch.Tensor,
    margin: float,
    weight: float,
) -> torch.Tensor:
    """Reward the correct conditioning over a mismatched sample."""
    return correct_loss + weight * F.relu(
        margin + correct_loss - shuffled_loss
    )


class Seq2Seq(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_bins: int = N_BINS,
        d_model: int = 256,
        layers: int = 4,
        maxlen: int = 256,
        dropout: float = 0.1,
        n_adducts: int = len(ADDUCTS),
        n_instruments: int = len(INSTRUMENTS),
        embedding_dim: int = 0,
        decoder_conditioning: bool = False,
        decoder_film: bool = False,
        use_binned_spectrum: bool = True,
        encoder: str = "linear",
        conv_channels: int = 128,
    ):
        super().__init__()
        self.maxlen = maxlen
        self.d_model = d_model
        self.encoder_kind = encoder
        self.embedding_dim = embedding_dim
        self.use_binned_spectrum = use_binned_spectrum
        if not use_binned_spectrum and embedding_dim <= 0:
            raise ValueError(
                "DreaMS-only mode requires a positive embedding_dim"
            )
        self.proj = nn.Linear(n_bins, d_model) if use_binned_spectrum else None
        # Vì sao có conv: với memory dài 1, cross-attention của decoder suy biến thành
        # "cộng một hằng số theo từng mẫu", nên phổ không có kênh nào để tác động lên
        # từng vị trí của chuỗi SMILES. Đo được: thay phổ bằng 0 chỉ đổi loss 5e-5.
        # Tích chập cho ra K token, khôi phục cross-attention thật.
        if use_binned_spectrum and encoder == "cnn":
            token_count = -(-(-(-(-(-n_bins // 4) // 2) // 2)))
            if token_count > maxlen:
                raise ValueError(
                    f"CNN memory dài {token_count} token > maxlen {maxlen}; "
                    "tăng --maxlen hoặc giảm số tầng tích chập"
                )
            self.conv = nn.Sequential(
                nn.Conv1d(1, conv_channels, 9, stride=4, padding=4),
                nn.GELU(),
                nn.Conv1d(conv_channels, conv_channels, 7, stride=2, padding=3),
                nn.GELU(),
                nn.Conv1d(conv_channels, d_model, 5, stride=2, padding=2),
                nn.GELU(),
            )
        else:
            self.conv = None
        self.embedding_proj = (
            nn.Linear(embedding_dim, d_model, bias=False)
            if embedding_dim > 0
            else None
        )
        self.decoder_cond = (
            nn.Linear(d_model, d_model) if decoder_conditioning else None
        )
        self.decoder_film = (
            nn.Linear(d_model, 2 * d_model) if decoder_film else None
        )
        self.prec = nn.Linear(1, d_model)
        self.meta = nn.Sequential(
            nn.Linear(4, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.adduct = nn.Embedding(n_adducts, d_model, padding_idx=0)
        self.instrument = nn.Embedding(n_instruments, d_model, padding_idx=0)
        enc_layer = nn.TransformerEncoderLayer(
            d_model,
            8,
            4 * d_model,
            dropout,
            batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, layers, enable_nested_tensor=False)
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(maxlen, d_model)
        dec_layer = nn.TransformerDecoderLayer(
            d_model,
            8,
            4 * d_model,
            dropout,
            batch_first=True,
            norm_first=True,
        )
        self.dec = nn.TransformerDecoder(dec_layer, layers)
        self.out = nn.Linear(d_model, vocab_size)

    def encode_condition(
        self,
        spectrum,
        precursor,
        metadata=None,
        adduct_ids=None,
        instrument_ids=None,
        embeddings=None,
    ):
        condition = self.prec(precursor[:, None])
        if metadata is not None:
            condition = condition + self.meta(metadata)
        if adduct_ids is not None:
            condition = condition + self.adduct(adduct_ids)
        if instrument_ids is not None:
            condition = condition + self.instrument(instrument_ids)
        if embeddings is not None:
            if self.embedding_proj is None:
                raise ValueError("model was not configured for spectrum embeddings")
            normalized = F.normalize(embeddings, dim=-1)
            condition = condition + self.embedding_proj(normalized)
        if self.use_binned_spectrum:
            if spectrum is None:
                raise ValueError("binned spectrum is required")
            if self.conv is not None:
                tokens = self.conv(spectrum.unsqueeze(1)).transpose(1, 2)
                length = tokens.shape[1]
                positions = torch.arange(
                    min(length, self.pos.num_embeddings), device=tokens.device
                )
                encoder_input = tokens + self.pos(positions)[None] + condition.unsqueeze(1)
            else:
                encoder_input = (self.proj(spectrum) + condition).unsqueeze(1)
        else:
            if embeddings is None:
                raise ValueError("DreaMS-only mode requires spectrum embeddings")
            encoder_input = condition.unsqueeze(1)
        encoded = self.enc(encoder_input)
        return encoded, condition

    def decode_logits(self, hidden, memory, condition, causal_mask):
        decoded = self.dec(hidden, memory, tgt_mask=causal_mask)
        if self.decoder_film is not None:
            scale, shift = self.decoder_film(condition).chunk(2, dim=-1)
            decoded = (
                decoded * (1.0 + scale.unsqueeze(1))
                + shift.unsqueeze(1)
            )
        return self.out(decoded)

    def forward(
        self,
        spectrum,
        precursor,
        target,
        metadata=None,
        adduct_ids=None,
        instrument_ids=None,
        embeddings=None,
    ):
        batch_size, target_len = target.shape
        encoded, condition = self.encode_condition(
            spectrum,
            precursor,
            metadata=metadata,
            adduct_ids=adduct_ids,
            instrument_ids=instrument_ids,
            embeddings=embeddings,
        )
        positions = torch.arange(target_len, device=target.device)
        hidden = self.tok(target) + self.pos(positions)[None]
        if self.decoder_cond is not None:
            hidden = hidden + self.decoder_cond(condition).unsqueeze(1)
        causal_mask = torch.triu(
            torch.ones(target_len, target_len, device=target.device, dtype=torch.bool),
            1,
        )
        memory = (
            encoded.expand(batch_size, target_len, self.d_model)
            if encoded.shape[1] == 1
            else encoded
        )
        return self.decode_logits(hidden, memory, condition, causal_mask)


def make_model(**kwargs) -> Seq2Seq:
    return Seq2Seq(**kwargs)


def load_dataset(
    path: Path,
    maxlen: int,
    limit: int = 0,
    embeddings_path: Path | None = None,
) -> LoadedDataset:
    import pandas as pd

    available = set(pq.ParquetFile(path).schema_arrow.names)
    wanted = [
        "key",
        "smiles",
        "precursor_mz",
        "mz",
        "intensity",
        "neutral_mass",
        "adduct",
        "collision_energy_ev",
        "instrument",
    ]
    frame = pd.read_parquet(path, columns=[c for c in wanted if c in available])
    embedding_matrix = None
    if embeddings_path is not None:
        embedding_matrix = np.load(embeddings_path, mmap_mode="r")
        if len(embedding_matrix) != len(frame):
            raise ValueError(
                f"embedding rows {len(embedding_matrix)} != parquet rows {len(frame)}"
            )
    for column, value in (
        ("neutral_mass", 0.0),
        ("adduct", ""),
        ("collision_energy_ev", 0.0),
        ("instrument", "Other"),
    ):
        if column not in frame:
            frame[column] = value
    if limit:
        frame = frame.iloc[:limit]
    frame = frame[
        frame["smiles"].astype(str).str.len().le(maxlen - 2)
        & frame["key"].astype(str).ne("")
    ]
    original_indices = frame.index.to_numpy(dtype=np.int64)
    frame = frame.reset_index(drop=True)
    stoi = build_vocab(frame["smiles"].drop_duplicates())
    spectra = []
    precursors = []
    metadata = []
    adducts = []
    instruments = []
    encoded = []
    keys = []
    for row in frame.itertuples(index=False):
        precursor_mz = float(row.precursor_mz)
        vec, precursor = bin_spectrum(row.mz, row.intensity, precursor_mz)
        spectra.append(vec)
        precursors.append(precursor)
        metadata.append(
            metadata_vector(
                precursor_mz,
                float(row.neutral_mass),
                collision_energy_mean(row.collision_energy_ev),
                str(row.adduct),
            )
        )
        adducts.append(adduct_id(row.adduct))
        instruments.append(instrument_id(row.instrument))
        encoded.append(encode_smiles(str(row.smiles), stoi, maxlen))
        keys.append(str(row.key))
    if not spectra:
        raise ValueError("no usable training rows")
    return LoadedDataset(
        spectra=np.stack(spectra),
        precursors=np.asarray(precursors, dtype=np.float32),
        metadata=np.stack(metadata),
        adducts=np.asarray(adducts, dtype=np.int64),
        instruments=np.asarray(instruments, dtype=np.int64),
        stoi=stoi,
        sequences=encoded,
        keys=keys,
        embeddings=(
            np.asarray(embedding_matrix[original_indices])
            if embedding_matrix is not None
            else None
        ),
    )


def make_targets(
    sequences: list[list[int]], pad_id: int, device: torch.device
) -> torch.Tensor:
    max_len = max(len(seq) for seq in sequences)
    target = torch.full(
        (len(sequences), max_len), pad_id, dtype=torch.long, device=device
    )
    for row, seq in enumerate(sequences):
        target[row, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
    return target


def validation_loss(
    model: Seq2Seq,
    spectra: np.ndarray,
    precursors: np.ndarray,
    metadata: np.ndarray,
    adducts: np.ndarray,
    instruments: np.ndarray,
    sequences: list[list[int]],
    pad_id: int,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    embeddings: np.ndarray | None = None,
) -> float:
    model.eval()
    losses = []
    with torch.inference_mode():
        for start in range(0, len(spectra), batch_size):
            stop = start + batch_size
            spec = torch.as_tensor(spectra[start:stop], device=device)
            prec = torch.as_tensor(precursors[start:stop], device=device)
            meta = torch.as_tensor(metadata[start:stop], device=device)
            add = torch.as_tensor(adducts[start:stop], device=device)
            inst = torch.as_tensor(instruments[start:stop], device=device)
            emb = (
                torch.as_tensor(
                    embeddings[start:stop], dtype=torch.float32, device=device
                )
                if embeddings is not None
                else None
            )
            target = make_targets(sequences[start:stop], pad_id, device)
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                logits = model(
                    spec,
                    prec,
                    target[:, :-1],
                    metadata=meta,
                    adduct_ids=add,
                    instrument_ids=inst,
                    embeddings=emb,
                )
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    target[:, 1:].reshape(-1),
                    ignore_index=pad_id,
                )
            losses.append(float(loss))
    model.train()
    return float(np.mean(losses)) if losses else float("nan")


def train(args) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training run")
    if args.dreams_only and not args.embeddings:
        raise ValueError("--dreams-only requires --embeddings")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda")
    if args.vram_limit_gib:
        fraction = configure_cuda_memory_limit(args.vram_limit_gib)
        print(
            f"[train] vram_cap={args.vram_limit_gib:.2f}GiB "
            f"allocator_fraction={fraction:.4f}",
            flush=True,
        )
    data = load_dataset(
        Path(args.train),
        args.maxlen,
        args.limit,
        embeddings_path=Path(args.embeddings) if args.embeddings else None,
    )
    train_keys, val_keys = split_keys(data.keys, args.seed, args.val_fraction)
    train_key_set = set(train_keys)
    val_key_set = set(val_keys)
    train_rows = np.asarray(
        [row for row, key in enumerate(data.keys) if key in train_key_set],
        dtype=np.int64,
    )
    val_rows = np.asarray(
        [row for row, key in enumerate(data.keys) if key in val_key_set],
        dtype=np.int64,
    )
    if args.max_val_rows and len(val_rows) > args.max_val_rows:
        val_rows = np.random.default_rng(args.seed).choice(
            val_rows, size=args.max_val_rows, replace=False
        )
        val_rows.sort()
    val_sequences = [data.sequences[int(row)] for row in val_rows]

    model = make_model(
        vocab_size=len(data.stoi),
        n_bins=N_BINS,
        d_model=args.d_model,
        layers=args.layers,
        maxlen=args.maxlen,
        n_adducts=len(ADDUCTS),
        n_instruments=len(INSTRUMENTS),
        embedding_dim=(
            int(data.embeddings.shape[1]) if data.embeddings is not None else 0
        ),
        decoder_conditioning=args.decoder_conditioning,
        decoder_film=args.decoder_film,
        use_binned_spectrum=not args.dreams_only,
        encoder=args.encoder,
        conv_channels=args.conv_channels,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        print(f"[train] resumed {args.resume}", flush=True)

    amp_dtype = None
    scaler = None
    if args.amp == "bf16":
        amp_dtype = torch.bfloat16
    elif args.amp == "fp16":
        amp_dtype = torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=True)

    config = {
        "train": str(args.train),
        "vocab": data.stoi,
        "d_model": args.d_model,
        "layers": args.layers,
        "maxlen": args.maxlen,
        "n_bins": N_BINS,
        "amp": args.amp,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "seed": args.seed,
        "adducts": ADDUCTS,
        "instruments": INSTRUMENTS,
        "embeddings": str(args.embeddings) if args.embeddings else "",
        "embedding_dim": (
            int(data.embeddings.shape[1]) if data.embeddings is not None else 0
        ),
        "decoder_conditioning": args.decoder_conditioning,
        "decoder_film": args.decoder_film,
        "condition_margin_weight": args.condition_margin_weight,
        "use_binned_spectrum": not args.dreams_only,
        "encoder": args.encoder,
        "conv_channels": args.conv_channels,
        "vram_limit_gib": args.vram_limit_gib,
        "min_peak_keep": args.min_peak_keep,
        "rows": len(data.spectra),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps(config, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    metrics_path = out_dir / "metrics.json"
    metrics: list[dict] = []
    rng = np.random.default_rng(args.seed)
    global_step = 0
    t0 = time.time()
    model.train()
    print(
        f"[train] rows={len(data.spectra):,} train={len(train_rows):,} "
        f"val={len(val_rows):,} vocab={len(data.stoi)} "
        f"params={sum(p.numel() for p in model.parameters()) / 1e6:.1f}M "
        f"device={torch.cuda.get_device_name(0)} amp={args.amp} "
        f"condition_margin={args.condition_margin_weight:.2f}",
        flush=True,
    )

    for epoch in range(args.epochs):
        order = rng.permutation(len(train_rows))
        micro_batches = 0
        running = 0.0
        for start in range(0, len(order), args.batch_size):
            batch_rows = train_rows[order[start : start + args.batch_size]]
            spec = torch.as_tensor(data.spectra[batch_rows], device=device)
            spec = drop_peaks(spec, args.min_peak_keep)
            prec = torch.as_tensor(data.precursors[batch_rows], device=device)
            meta = torch.as_tensor(data.metadata[batch_rows], device=device)
            add = torch.as_tensor(data.adducts[batch_rows], device=device)
            inst = torch.as_tensor(data.instruments[batch_rows], device=device)
            emb = (
                torch.as_tensor(
                    data.embeddings[batch_rows], dtype=torch.float32, device=device
                )
                if data.embeddings is not None
                else None
            )
            targets = [
                data.sequences[int(row)]
                for row in order[start : start + args.batch_size]
            ]
            target = make_targets(targets, data.stoi["<pad>"], device)
            with torch.autocast(
                device_type="cuda",
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                logits = model(
                    spec,
                    prec,
                    target[:, :-1],
                    metadata=meta,
                    adduct_ids=add,
                    instrument_ids=inst,
                    embeddings=emb,
                )
                correct_loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    target[:, 1:].reshape(-1),
                    ignore_index=data.stoi["<pad>"],
                )
                loss = correct_loss
                if args.condition_margin_weight > 0 and len(batch_rows) > 1:
                    permutation = torch.arange(
                        len(batch_rows), device=device
                    ).roll(1)
                    shuffled_logits = model(
                        spec[permutation],
                        prec[permutation],
                        target[:, :-1],
                        metadata=meta[permutation],
                        adduct_ids=add[permutation],
                        instrument_ids=inst[permutation],
                        embeddings=(
                            emb[permutation] if emb is not None else None
                        ),
                    )
                    shuffled_loss = F.cross_entropy(
                        shuffled_logits.reshape(-1, shuffled_logits.shape[-1]),
                        target[:, 1:].reshape(-1),
                        ignore_index=data.stoi["<pad>"],
                    )
                    loss = conditioning_margin_loss(
                        correct_loss,
                        shuffled_loss,
                        margin=1.0,
                        weight=args.condition_margin_weight,
                    )
            if not math.isfinite(float(loss)):
                raise FloatingPointError(f"non-finite loss at step {global_step}")
            scaled_loss = loss / args.grad_accum
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            running += float(loss)
            micro_batches += 1
            if micro_batches % args.grad_accum == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % args.log_every == 0:
                    print(
                        f"[train] epoch={epoch + 1} step={global_step} "
                        f"loss={running / micro_batches:.4f} "
                        f"elapsed={time.time() - t0:.0f}s "
                        f"vram={torch.cuda.max_memory_allocated() / 1024**3:.2f}GiB",
                        flush=True,
                    )
                if args.max_steps and global_step >= args.max_steps:
                    break
        if len(order) % args.grad_accum:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            if args.max_steps and global_step >= args.max_steps:
                pass
        val_loss = validation_loss(
            model,
            data.spectra[val_rows],
            data.precursors[val_rows],
            data.metadata[val_rows],
            data.adducts[val_rows],
            data.instruments[val_rows],
            val_sequences,
            data.stoi["<pad>"],
            args.batch_size,
            device,
            amp_dtype,
            embeddings=(
                data.embeddings[val_rows] if data.embeddings is not None else None
            ),
        )
        record = {
            "epoch": epoch + 1,
            "step": global_step,
            "train_loss": round(running / max(micro_batches, 1), 5),
            "val_loss": round(val_loss, 5),
            "seconds": round(time.time() - t0, 1),
            "vram_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        }
        metrics.append(record)
        metrics_path.write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8")
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config,
            "metrics": metrics,
            "epoch": epoch + 1,
            "step": global_step,
        }
        torch.save(checkpoint, out_dir / f"epoch{epoch + 1}.pt")
        print(f"[train] {record}", flush=True)
        if args.max_steps and global_step >= args.max_steps:
            break

    return {
        "config": config,
        "metrics": metrics,
        "seconds": round(time.time() - t0, 1),
        "output": str(out_dir),
    }


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", default="artifacts/gen_bf16")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument(
        "--encoder", choices=["linear", "cnn"], default="linear",
        help="linear = Linear(2000->d) rồi memory dài 1 (bản cũ); "
             "cnn = tích chập cho ra ~125 token để cross-attention có tác dụng",
    )
    ap.add_argument("--conv-channels", type=int, default=128)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--maxlen", type=int, default=320)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--amp", choices=["bf16", "fp16", "off"], default="bf16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-val-rows", type=int, default=20000)
    ap.add_argument("--min-peak-keep", type=float, default=0.25)
    ap.add_argument("--embeddings", default="")
    ap.add_argument("--decoder-conditioning", action="store_true")
    ap.add_argument("--decoder-film", action="store_true")
    ap.add_argument("--condition-margin-weight", type=float, default=0.0)
    ap.add_argument("--dreams-only", action="store_true")
    ap.add_argument("--vram-limit-gib", type=float, default=0.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--resume", default="")
    return ap.parse_args()


def main() -> None:
    report = train(parse_args())
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
