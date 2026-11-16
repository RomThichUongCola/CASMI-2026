"""Train the spectrum-to-SMILES generator on a single GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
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
    peaks: np.ndarray | None = None
    peak_mask: np.ndarray | None = None
    fingerprints: np.ndarray | None = None
    structure_ids: np.ndarray | None = None
    n_structures: int = 0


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


PEAK_FOURIER = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
PEAK_DIM = 2 * len(PEAK_FOURIER) + 1
DEFAULT_PEAK_TOKENS = 128


def peak_features(mzs, intensities, n_tokens: int = DEFAULT_PEAK_TOKENS):
    """Mã hoá danh sách đỉnh thành token, giữ nguyên cấu trúc thưa của phổ.

    Vì sao không dùng vector 2000 bin: phổ MS2 thật chỉ có trung vị 21 bin khác 0 trên 2000.
    Một lớp tích chập trên vector dày đó có đầu ra gần như hằng số (đo được: độ lệch chuẩn
    GIỮA các phổ khác nhau chỉ 0,00011), vì phần lớn cửa sổ không chứa đỉnh nào. Đưa từng
    đỉnh thành một token thì mọi token đều mang thông tin.

    Đặc trưng mỗi đỉnh: sin/cos Fourier của m/z ở nhiều tần số (để phân giải vị trí chính xác)
    cộng cường độ đã chuẩn hoá căn bậc hai. Trả về (đặc trưng [n_tokens, PEAK_DIM], mask).
    """
    mz = np.asarray(mzs, dtype=np.float64).ravel()
    inten = np.asarray(intensities, dtype=np.float64).ravel()
    feats = np.zeros((n_tokens, PEAK_DIM), dtype=np.float32)
    mask = np.zeros((n_tokens,), dtype=np.float32)
    if mz.size == 0 or mz.shape != inten.shape:
        return feats, mask
    weight = np.sqrt(np.clip(inten, 0.0, None))
    order = np.argsort(-weight)[:n_tokens]
    mz = mz[order]
    weight = weight[order]
    keep = np.argsort(mz)
    mz = mz[keep]
    weight = weight[keep]
    top = float(weight.max()) if weight.size else 0.0
    if top > 0:
        weight = weight / top
    n = len(mz)
    for index, freq in enumerate(PEAK_FOURIER):
        angle = 2.0 * np.pi * freq * mz / 1000.0
        feats[:n, 2 * index] = np.sin(angle)
        feats[:n, 2 * index + 1] = np.cos(angle)
    feats[:n, -1] = weight
    mask[:n] = 1.0
    return feats, mask


def morgan_fingerprints(smiles_list, bits: int = 2048, radius: int = 2) -> np.ndarray:
    """Vân tay Morgan nhị phân, dùng làm đích căn chỉnh.

    Vì sao cần: lấy trung bình embedding token làm đại diện cấu trúc thì cosine giữa các
    phân tử khác nhau đo được 0,9970 — gần như trùng nhau, nên InfoNCE kẹt ở log(B) và
    không tạo được áp lực nào. Vân tay Morgan phân biệt được cấu trúc thật.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
    out = np.zeros((len(smiles_list), bits), dtype=np.uint8)
    for index, smiles in enumerate(smiles_list):
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            continue
        text = generator.GetFingerprint(molecule).ToBitString()
        if len(text) != bits:
            continue
        out[index] = np.frombuffer(text.encode("ascii"), dtype=np.uint8) - ord("0")
    return out


def structure_ids(smiles_list):
    """Gan moi cau truc mot chi so duy nhat (theo InChIKey14) de co vector rieng.

    Vi sao khong dung lai trung binh embedding token lam dai dien cau truc: cosine giua cac
    phan tu khac nhau do duoc 0,9970, nen InfoNCE ket o log(batch) va khong tao ap luc nao.
    Bang embedding theo cau truc thi luon tach duoc, nen khong co diem dung sap.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    lookup = {}
    ids = np.zeros((len(smiles_list),), dtype=np.int64)
    for index, smiles in enumerate(smiles_list):
        molecule = Chem.MolFromSmiles(str(smiles))
        key = Chem.MolToInchiKey(molecule)[:14] if molecule is not None else f"unknown{index}"
        if key not in lookup:
            lookup[key] = len(lookup)
        ids[index] = lookup[key]
    return ids, len(lookup)


def drop_peak_tokens(peaks, peak_mask, keep: float):
    """Tăng cường: bỏ ngẫu nhiên một phần đỉnh, giữ lại ít nhất một đỉnh mỗi mẫu."""
    if keep >= 1.0 or peak_mask is None:
        return peaks, peak_mask
    ratio = max(float(keep), 0.0)
    draw = torch.rand(peak_mask.shape, device=peak_mask.device)
    kept = peak_mask * (draw < ratio).float()
    empty = kept.sum(dim=1) == 0
    if bool(empty.any()):
        first = peak_mask.argmax(dim=1)
        kept[empty, first[empty]] = 1.0
    return peaks * kept.unsqueeze(-1), kept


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


ELEMENTS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Si", "B")
COMPOSITION_DIM = len(ELEMENTS) + 2   # dem tung nguyen to + tong nguyen tu nang + DBE


def composition_features(smiles: str) -> np.ndarray:
    """Thanh phan nguyen to cua mot SMILES: tin hieu roi rac, giau thong tin hon khoi luong.

    Khoi luong la mot so thuc; cong thuc la mot vector dem rang buoc cau truc manh hon nhieu.
    Day la dieu kien thu ba duoc thu: khoi luong (mo hinh dung duoc, ridge probe 0,1333),
    pho (khong dung duoc), cong thuc (chua tung thu o quy mo nay).
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog("rdApp.*")
    counts = dict.fromkeys(ELEMENTS, 0.0)
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", CalcMolFormula(mol)):
            if el in counts:
                counts[el] += float(n) if n else 1.0
    heavy = sum(v for k, v in counts.items() if k != "H")
    dbe = (
        counts["C"]
        - (counts["H"] + counts["F"] + counts["Cl"] + counts["Br"] + counts["I"]) / 2.0
        + counts["N"] / 2.0
        + 1.0
    )
    vec = [np.log1p(counts[e]) / np.log(64.0) for e in ELEMENTS]
    vec.append(np.log1p(heavy) / np.log(64.0))
    vec.append(max(min(dbe, 40.0), 0.0) / 20.0)
    return np.asarray(vec, dtype=np.float32)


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
        peak_dim: int = PEAK_DIM,
        peak_tokens: int = DEFAULT_PEAK_TOKENS,
        fp_bits: int = 0,
        oracle_fp_condition: bool = False,
        decoder_skip: bool = False,
        encoder_condition: bool = True,
        n_structures: int = 0,
        struct_dim: int = 256,
        meta_dim: int = 4,
    ):
        super().__init__()
        self.maxlen = maxlen
        self.d_model = d_model
        self.encoder_kind = encoder
        self.encoder_condition = encoder_condition
        self.embedding_dim = embedding_dim
        self.use_binned_spectrum = use_binned_spectrum
        if not use_binned_spectrum and embedding_dim <= 0:
            raise ValueError(
                "DreaMS-only mode requires a positive embedding_dim"
            )
        # Vì sao có ba kiểu đầu vào phổ:
        #  - "linear": Linear(2000 -> d) rồi memory dài 1. Cross-attention của decoder suy
        #    biến thành "cộng một hằng số theo từng mẫu"; đo được thay phổ bằng 0 chỉ đổi
        #    loss 5e-5, tức mô hình bỏ qua phổ hoàn toàn.
        #  - "cnn": tích chập trên vector 2000 bin cho ra 125 token. Vẫn hỏng, vì phổ thật
        #    chỉ có trung vị 21 bin khác 0; độ lệch chuẩn của đầu ra tích chập GIỮA các phổ
        #    khác nhau chỉ 0,00011, gần như hằng số.
        #  - "peaks": mỗi đỉnh là một token. Giữ nguyên cấu trúc thưa; đây là kiểu duy nhất
        #    mà mọi token đều mang thông tin.
        self.peak_in = None
        self.conv = None
        self.proj = None
        if use_binned_spectrum and encoder == "peaks":
            self.peak_in = nn.Linear(peak_dim, d_model)
            if peak_tokens > maxlen:
                raise ValueError(
                    f"số token đỉnh {peak_tokens} > maxlen {maxlen}"
                )
        elif use_binned_spectrum and encoder == "cnn":
            self.proj = nn.Linear(n_bins, d_model)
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
        elif use_binned_spectrum:
            self.proj = nn.Linear(n_bins, d_model)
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
            nn.Linear(meta_dim, d_model),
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
        # Vì sao có hai đầu căn chỉnh: CE next-token một mình có nghiệm dễ là mô hình ngôn
        # ngữ SMILES thuần. Đo được: L1 giữa phân phối token đầu của các phân tử khác nhau
        # là 0,66 lúc khởi tạo và chỉ còn 0,011 sau 4 epoch — train đã XOÁ bỏ phụ thuộc đầu
        # vào. Hạng tử tương phản dưới đây phạt trực tiếp việc memory không phân biệt được
        # cấu trúc, nên nó chặn nghiệm dễ đó.
        self.align_mem = nn.Linear(d_model, d_model)
        self.align_smi = nn.Linear(d_model, d_model)
        self.fp_head = nn.Linear(d_model, fp_bits) if fp_bits > 0 else None
        # Dieu kien ORACLE: cho decoder cross-attend vao CHINH dau van tay cua cau truc dung,
        # thay cho memory cua pho. Day la phep do co che, khong phai mo hinh de nop: no tra loi
        # "decoder CO dung duoc dieu kien khong" tach khoi "encoder co trich duoc cau truc khong".
        # Dung dau van tay chu khong dung vector hoc duoc la co chu y: vector hoc duoc se bi hoc
        # thuoc tung cau truc va thang gia.
        self.fp_cond = (
            nn.Linear(fp_bits, d_model) if (oracle_fp_condition and fp_bits > 0) else None
        )
        # Vì sao có skip: giữa encoder và decoder KHÔNG có đường tắt nào — mọi thông tin phổ
        # phải đi qua cross-attention, và decoder học cách bỏ qua nó. residual bên trong các
        # khối transformer không giúp gì cho việc này. Skip cộng thẳng memory đã gộp vào
        # hidden của decoder, cho phổ một đường ngắn hơn nhiều tới loss.
        self.skip_in = nn.Linear(d_model, d_model) if decoder_skip else None
        self.struct_emb = (
            nn.Embedding(n_structures, struct_dim) if n_structures > 0 else None
        )
        self.struct_proj = (
            nn.Linear(d_model, struct_dim) if n_structures > 0 else None
        )

    def encode_condition(
        self,
        spectrum,
        precursor,
        metadata=None,
        adduct_ids=None,
        instrument_ids=None,
        embeddings=None,
        peaks=None,
        peak_mask=None,
        condition_drop=None,
        peak_drop=None,
        oracle_fp=None,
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
        if condition_drop is not None:
            condition = condition.masked_fill(condition_drop[:, None], 0.0)
        if self.peak_in is not None:
            if peaks is None:
                raise ValueError("peak tokens are required")
            tokens = self.peak_in(peaks)
            if condition_drop is not None:
                tokens = tokens.masked_fill(condition_drop[:, None, None], 0.0)
            if peak_drop is not None:
                tokens = tokens.masked_fill(peak_drop[:, None, None], 0.0)
            length = tokens.shape[1]
            positions = torch.arange(
                min(length, self.pos.num_embeddings), device=tokens.device
            )
            encoder_input = tokens + self.pos(positions)[None]
            if self.encoder_condition:
                encoder_input = encoder_input + condition.unsqueeze(1)
            key_mask = None
            if peak_mask is not None:
                key_mask = ~(peak_mask > 0.5)
            encoded = self.enc(encoder_input, src_key_padding_mask=key_mask)
            return self._condition_memory(encoded, oracle_fp), condition
        if self.use_binned_spectrum:
            if spectrum is None:
                raise ValueError("binned spectrum is required")
            if self.conv is not None:
                tokens = self.conv(spectrum.unsqueeze(1)).transpose(1, 2)
                length = tokens.shape[1]
                positions = torch.arange(
                    min(length, self.pos.num_embeddings), device=tokens.device
                )
                encoder_input = tokens + self.pos(positions)[None]
                if self.encoder_condition:
                    encoder_input = encoder_input + condition.unsqueeze(1)
            elif self.encoder_condition:
                encoder_input = (self.proj(spectrum) + condition).unsqueeze(1)
            else:
                encoder_input = self.proj(spectrum).unsqueeze(1)
        else:
            if embeddings is None:
                raise ValueError("DreaMS-only mode requires spectrum embeddings")
            encoder_input = condition.unsqueeze(1)
        encoded = self.enc(encoder_input)
        return self._condition_memory(encoded, oracle_fp), condition

    def _condition_memory(self, encoded, oracle_fp):
        # Thay memory cua pho bang memory tu dau van tay cau truc dung (che do oracle).
        if self.fp_cond is None or oracle_fp is None:
            return encoded
        return self.fp_cond(oracle_fp).unsqueeze(1)

    def decoder_bias(self, condition, memory=None, peak_mask=None):
        """Bias cộng thẳng vào hidden của decoder: điều kiện + (tuỳ chọn) memory đã gộp."""
        bias = None
        if self.decoder_cond is not None:
            bias = self.decoder_cond(condition)
        if self.skip_in is not None and memory is not None:
            if peak_mask is not None:
                weights = peak_mask.unsqueeze(-1)
                pooled = (memory * weights).sum(1) / weights.sum(1).clamp(min=1.0)
            else:
                pooled = memory.mean(1)
            add = self.skip_in(pooled)
            bias = add if bias is None else bias + add
        return bias.unsqueeze(1) if bias is not None else None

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
        peaks=None,
        peak_mask=None,
        return_memory=False,
        condition_drop=None,
        peak_drop=None,
        oracle_fp=None,
    ):
        batch_size, target_len = target.shape
        encoded, condition = self.encode_condition(
            spectrum,
            precursor,
            metadata=metadata,
            adduct_ids=adduct_ids,
            instrument_ids=instrument_ids,
            embeddings=embeddings,
            peaks=peaks,
            peak_mask=peak_mask,
            condition_drop=condition_drop,
            peak_drop=peak_drop,
            oracle_fp=oracle_fp,
        )
        positions = torch.arange(target_len, device=target.device)
        hidden = self.tok(target) + self.pos(positions)[None]
        bias = self.decoder_bias(condition, encoded, peak_mask)
        if bias is not None:
            hidden = hidden + bias
        causal_mask = torch.triu(
            torch.ones(target_len, target_len, device=target.device, dtype=torch.bool),
            1,
        )
        memory = (
            encoded.expand(batch_size, target_len, self.d_model)
            if encoded.shape[1] == 1
            else encoded
        )
        logits = self.decode_logits(hidden, memory, condition, causal_mask)
        if return_memory:
            return logits, encoded, peak_mask
        return logits


def alignment_loss(
    model: Seq2Seq,
    memory,
    target,
    pad_id: int,
    peak_mask=None,
    temperature: float = 0.07,
):
    """InfoNCE: memory phải khớp đúng cấu trúc của chính nó trong batch.

    Pooled memory đại diện cho phổ; trung bình embedding token đại diện cho cấu trúc đích.
    Cặp đúng là đường chéo; mọi cặp lệch là âm bản trong batch. Đây là hạng tử DUY NHẤT
    trong huấn luyện phạt trực tiếp việc bỏ qua đầu vào.
    """
    if peak_mask is not None:
        weights = peak_mask.unsqueeze(-1)
        pooled = (memory * weights).sum(1) / weights.sum(1).clamp(min=1.0)
    else:
        pooled = memory.mean(1)
    structure = model.tok(target)
    valid = (target != pad_id).unsqueeze(-1).to(structure.dtype)
    structure = (structure * valid).sum(1) / valid.sum(1).clamp(min=1.0)

    z = torch.nn.functional.normalize(model.align_mem(pooled), dim=-1)
    g = torch.nn.functional.normalize(model.align_smi(structure), dim=-1)
    logits = z @ g.t() / temperature
    labels = torch.arange(z.shape[0], device=z.device)
    return torch.nn.functional.cross_entropy(logits, labels)


def fingerprint_loss(model: Seq2Seq, memory, fingerprints, peak_mask=None):
    """Memory gộp phổ phải dự đoán được vân tay Morgan của chính cấu trúc đích.

    Khác InfoNCE ở chỗ đích là vector 2048 bit phân biệt được từng cấu trúc, nên áp lực
    không thể bị "giải" bằng cách làm mọi đại diện trùng nhau.
    """
    if peak_mask is not None:
        weights = peak_mask.unsqueeze(-1)
        pooled = (memory * weights).sum(1) / weights.sum(1).clamp(min=1.0)
    else:
        pooled = memory.mean(1)
    logits = model.fp_head(pooled)
    target = fingerprints.to(logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, target)
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum(1)
    union = prob.sum(1) + target.sum(1) - inter
    soft = inter / union.clamp(min=1e-6)
    return bce + (1.0 - soft).mean()


def structure_contrast_loss(
    model: Seq2Seq, memory, struct_ids, peak_mask=None, temperature: float = 0.07
):
    """CLIP-style: memory pho phai khop dung vector cua cau truc dich trong batch.

    Khac `alignment_loss`: dich la tham so hoc duoc rieng cho tung cau truc, khong phai mot
    ham cua chinh mo hinh. Nho vay sap memory khong con la diem dung — bang embedding luon
    tach duoc cac cau truc, buoc phia pho phai bam theo.
    """
    if peak_mask is not None:
        weights = peak_mask.unsqueeze(-1)
        pooled = (memory * weights).sum(1) / weights.sum(1).clamp(min=1.0)
    else:
        pooled = memory.mean(1)
    z = torch.nn.functional.normalize(model.struct_proj(pooled), dim=-1)
    g = torch.nn.functional.normalize(model.struct_emb(struct_ids), dim=-1)
    logits = z @ g.t() / temperature
    labels = torch.arange(z.shape[0], device=z.device)
    return torch.nn.functional.cross_entropy(logits, labels)


def make_model(**kwargs) -> Seq2Seq:
    return Seq2Seq(**kwargs)


def load_dataset(
    path: Path,
    maxlen: int,
    limit: int = 0,
    embeddings_path: Path | None = None,
    peak_tokens: int = DEFAULT_PEAK_TOKENS,
    fp_bits: int = 0,
    want_structure_ids: bool = False,
    want_composition: bool = False,
    stoi: dict | None = None,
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
    # `stoi` truyen vao de tai lap dung tu vung cua mot checkpoint da luu. Khong co no,
    # doc mot lat cat cua parquet se dung tu vung khac va token id lech hoan toan.
    stoi = stoi if stoi is not None else build_vocab(frame["smiles"].drop_duplicates())
    spectra = []
    precursors = []
    metadata = []
    adducts = []
    instruments = []
    encoded = []
    keys = []
    peaks = []
    peak_masks = []
    for row in frame.itertuples(index=False):
        precursor_mz = float(row.precursor_mz)
        vec, precursor = bin_spectrum(row.mz, row.intensity, precursor_mz)
        spectra.append(vec)
        feats, pmask = peak_features(row.mz, row.intensity, peak_tokens)
        peaks.append(feats)
        peak_masks.append(pmask)
        precursors.append(precursor)
        vec_meta = metadata_vector(
            precursor_mz,
            float(row.neutral_mass),
            collision_energy_mean(row.collision_energy_ev),
            str(row.adduct),
        )
        if want_composition:
            vec_meta = np.concatenate([vec_meta, composition_features(str(row.smiles))])
        metadata.append(vec_meta)
        adducts.append(adduct_id(row.adduct))
        instruments.append(instrument_id(row.instrument))
        encoded.append(encode_smiles(str(row.smiles), stoi, maxlen))
        keys.append(str(row.key))
    if not spectra:
        raise ValueError("no usable training rows")
    ids, n_struct = (structure_ids(frame["smiles"].tolist()) if want_structure_ids else (None, 0))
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
        peaks=np.stack(peaks) if peaks else None,
        peak_mask=np.stack(peak_masks) if peak_masks else None,
        fingerprints=(
            morgan_fingerprints(frame["smiles"].tolist(), bits=fp_bits)
            if fp_bits > 0
            else None
        ),
        structure_ids=ids,
        n_structures=n_struct,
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
    peaks: np.ndarray | None = None,
    peak_mask: np.ndarray | None = None,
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
            pk = (
                torch.as_tensor(peaks[start:stop], device=device)
                if peaks is not None
                else None
            )
            pm = (
                torch.as_tensor(peak_mask[start:stop], device=device)
                if peak_mask is not None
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
                    peaks=pk,
                    peak_mask=pm,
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
        peak_tokens=args.peak_tokens,
        fp_bits=args.fp_bits if (args.fp_weight > 0 or args.oracle_fp_condition) else 0,
        oracle_fp_condition=args.oracle_fp_condition,
        want_structure_ids=args.struct_contrast_weight > 0,
        want_composition=args.formula_conditioning,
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
        peak_dim=PEAK_DIM,
        peak_tokens=args.peak_tokens,
        fp_bits=args.fp_bits if (args.fp_weight > 0 or args.oracle_fp_condition) else 0,
        oracle_fp_condition=args.oracle_fp_condition,
        decoder_skip=args.decoder_skip,
        encoder_condition=not args.no_encoder_condition,
        n_structures=data.n_structures if args.struct_contrast_weight > 0 else 0,
        struct_dim=args.struct_dim,
        meta_dim=(4 + COMPOSITION_DIM) if args.formula_conditioning else 4,
    ).to(device)
    # Bảng embedding theo cấu trúc phải nằm ngoài weight decay và có lr riêng: nó có 126k
    # hàng mà mỗi hàng chỉ được chạm tới ~1 lần mỗi epoch, nên decay kéo các hàng hiếm về 0
    # đúng lúc chúng cần giãn ra xa nhau.
    struct_params = []
    regular_params = []
    for name, param in model.named_parameters():
        if name.startswith("struct_emb."):
            struct_params.append(param)
        else:
            regular_params.append(param)
    groups = [{"params": regular_params, "lr": args.lr, "weight_decay": args.weight_decay}]
    if struct_params:
        groups.append({
            "params": struct_params,
            "lr": args.struct_lr,
            "weight_decay": 0.0,
        })
    optimizer = torch.optim.AdamW(groups)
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
        "condition_dropout": args.condition_dropout,
        "formula_conditioning": args.formula_conditioning,
        "train_constrain_formula": args.train_constrain_formula,
        "meta_dim": (4 + COMPOSITION_DIM) if args.formula_conditioning else 4,
        "use_binned_spectrum": not args.dreams_only,
        "encoder": args.encoder,
        "conv_channels": args.conv_channels,
        "peak_dim": PEAK_DIM,
        "peak_tokens": args.peak_tokens,
        "align_weight": args.align_weight,
        "fp_bits": args.fp_bits if (args.fp_weight > 0 or args.oracle_fp_condition) else 0,
        "oracle_fp_condition": bool(args.oracle_fp_condition),
        "decoder_skip": args.decoder_skip,
        "encoder_condition": not args.no_encoder_condition,
        "n_structures": data.n_structures if args.struct_contrast_weight > 0 else 0,
        "struct_dim": args.struct_dim,
        "struct_contrast_weight": args.struct_contrast_weight,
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
        running_align = 0.0
        running_fp = 0.0
        running_struct = 0.0
        for start in range(0, len(order), args.batch_size):
            batch_rows = train_rows[order[start : start + args.batch_size]]
            spec = torch.as_tensor(data.spectra[batch_rows], device=device)
            spec = drop_peaks(spec, args.min_peak_keep)
            pk = pm = None
            if data.peaks is not None:
                pk = torch.as_tensor(data.peaks[batch_rows], device=device)
                pm = torch.as_tensor(data.peak_mask[batch_rows], device=device)
                pk, pm = drop_peak_tokens(pk, pm, args.min_peak_keep)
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
            cdrop = None
            if args.condition_dropout > 0:
                cdrop = torch.rand(spec.shape[0], device=device) < args.condition_dropout
            keep = None if cdrop is None else ~cdrop
            with torch.autocast(
                device_type="cuda",
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                want_memory = (
                    args.align_weight > 0
                    or args.fp_weight > 0
                    or args.oracle_fp_condition
                    or args.struct_contrast_weight > 0
                )
                _oracle_fp = None
                if args.oracle_fp_condition and data.fingerprints is not None:
                    _oracle_fp = torch.as_tensor(
                        data.fingerprints[batch_rows], dtype=torch.float32, device=device
                    )
                outputs = model(
                    spec,
                    prec,
                    target[:, :-1],
                    metadata=meta,
                    adduct_ids=add,
                    instrument_ids=inst,
                    embeddings=emb,
                    peaks=pk,
                    peak_mask=pm,
                    return_memory=want_memory,
                    condition_drop=cdrop,
                    oracle_fp=_oracle_fp,
                )
                if want_memory:
                    logits, memory, memory_mask = outputs
                else:
                    logits = outputs
                if args.train_constrain_formula:
                    from c3_formula_constraint import prefix_allowed_mask as _pam
                    _m = _pam(
                        [data.sequences[i] for i in batch_rows],
                        {i: k for k, i in data.stoi.items()},
                        logits.shape[-1],
                    )
                    _L = int(logits.shape[1])
                    if _m.shape[1] < _L:      # chuoi ngan hon: phan du coi nhu duoc phep
                        import numpy as _np2
                        _pad = _np2.ones((_m.shape[0], _L - _m.shape[1], _m.shape[2]), bool)
                        _m = _np2.concatenate([_m, _pad], axis=1)
                    _mt = torch.as_tensor(_m[:, :_L, :], device=device)
                    logits = logits.masked_fill(~_mt, -1e4)
                correct_loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    target[:, 1:].reshape(-1),
                    ignore_index=data.stoi["<pad>"],
                )
                loss = correct_loss
                if want_memory and len(batch_rows) > 1 and args.align_weight > 0:
                    _m = memory if keep is None else memory[keep]
                    _y = target if keep is None else target[keep]
                    _pm = memory_mask if (keep is None or memory_mask is None) else memory_mask[keep]
                    align = alignment_loss(
                        model, _m, _y, data.stoi["<pad>"], peak_mask=_pm
                    )
                    loss = loss + args.align_weight * align
                    running_align += float(align)
                if (
                    want_memory
                    and args.struct_contrast_weight > 0
                    and data.structure_ids is not None
                ):
                    ids_batch = torch.as_tensor(
                        data.structure_ids[batch_rows], dtype=torch.long, device=device
                    )
                    _m = memory if keep is None else memory[keep]
                    _ids = ids_batch if keep is None else ids_batch[keep]
                    _pm = memory_mask if (keep is None or memory_mask is None) else memory_mask[keep]
                    if _m.shape[0] > 1:
                        scl = structure_contrast_loss(
                            model, _m, _ids, peak_mask=_pm
                        )
                        loss = loss + args.struct_contrast_weight * scl
                        running_struct += float(scl)
                if want_memory and args.fp_weight > 0 and data.fingerprints is not None:
                    fp_target = torch.as_tensor(
                        data.fingerprints[batch_rows], dtype=torch.float32, device=device
                    )
                    _m = memory if keep is None else memory[keep]
                    _fp = fp_target if keep is None else fp_target[keep]
                    _pm = memory_mask if (keep is None or memory_mask is None) else memory_mask[keep]
                    fpl = fingerprint_loss(model, _m, _fp, peak_mask=_pm)
                    loss = loss + args.fp_weight * fpl
                    running_fp += float(fpl)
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
                        peaks=(pk[permutation] if pk is not None else None),
                        peak_mask=(pm[permutation] if pm is not None else None),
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
            peaks=data.peaks[val_rows] if data.peaks is not None else None,
            peak_mask=(
                data.peak_mask[val_rows] if data.peak_mask is not None else None
            ),
        )
        if args.align_weight > 0:
            print(
                f"[train] align_loss_trung_binh={running_align / max(micro_batches, 1):.4f}",
                flush=True,
            )
        if args.fp_weight > 0:
            print(
                f"[train] fp_loss_trung_binh={running_fp / max(micro_batches, 1):.4f}",
                flush=True,
            )
        if args.struct_contrast_weight > 0:
            print(
                f"[train] struct_loss_trung_binh="
                f"{running_struct / max(micro_batches, 1):.4f}",
                flush=True,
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
        "--encoder", choices=["linear", "cnn", "peaks"], default="linear",
        help="linear = Linear(2000->d) rồi memory dài 1 (bản cũ); "
             "cnn = tích chập cho ra ~125 token để cross-attention có tác dụng",
    )
    ap.add_argument("--conv-channels", type=int, default=128)
    ap.add_argument("--peak-tokens", type=int, default=DEFAULT_PEAK_TOKENS)
    ap.add_argument(
        "--oracle-fp-condition",
        action="store_true",
        help="cho decoder cross-attend vao dau van tay CAU TRUC DUNG thay cho memory pho; phep do co che, khong dung de nop",
    )
    ap.add_argument(
        "--fp-weight", type=float, default=0.0,
        help="trọng số dự đoán vân tay Morgan từ memory; 0 = tắt",
    )
    ap.add_argument("--fp-bits", type=int, default=2048)
    ap.add_argument(
        "--struct-contrast-weight", type=float, default=0.0,
        help="trong so InfoNCE giua memory pho va bang embedding theo cau truc; 0 = tat",
    )
    ap.add_argument("--struct-dim", type=int, default=256)
    ap.add_argument(
        "--struct-lr", type=float, default=3e-3,
        help="lr riêng cho bảng embedding theo cấu trúc, tách khỏi weight decay",
    )
    ap.add_argument(
        "--no-encoder-condition", action="store_true",
        help="bỏ condition (precursor/khoi luong/adduct/instrument) khỏi token dau vao, "
             "de pho la kenh duy nhat toi decoder",
    )
    ap.add_argument(
        "--decoder-skip", action="store_true",
        help="cộng thẳng memory đã gộp vào hidden của decoder (không chỉ qua cross-attention)",
    )
    ap.add_argument(
        "--align-weight", type=float, default=0.0,
        help="trọng số InfoNCE giữa memory phổ và cấu trúc đích; 0 = tắt (hành vi cũ)",
    )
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
    ap.add_argument(
        "--train-constrain-formula",
        action="store_true",
        help="chan token vuot qua cong thuc ngay trong loss, de mo hinh hoc cach giu rang buoc",
    )
    ap.add_argument(
        "--formula-conditioning",
        action="store_true",
        help="noi vector thanh phan nguyen to vao metadata (dieu kien roi rac)",
    )
    ap.add_argument(
        "--condition-dropout",
        type=float,
        default=0.0,
        help="ti le mau bi bo dieu kien khi huan luyen; bat buoc > 0 de dung duoc CFG",
    )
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
