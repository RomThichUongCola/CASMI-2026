"""SpecGraphNet-v1: Static-shape dual-encoder + 4096-bit fingerprint + element predictor.

Designed for 100% static-shape execution across TPU v6e (XLA BF16), CUDA (FP16/BF16),
and CPU (FP32 for Kaggle inference).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, MACCSkeys, rdMolDescriptors
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    _MORGAN_GEN = GetMorganGenerator(radius=2, fpSize=4096)
except ImportError:  # pragma: no cover - not needed on inference/Colab cache-only training
    Chem = None  # type: ignore[assignment]
    Descriptors = None  # type: ignore[assignment]
    MACCSkeys = None  # type: ignore[assignment]
    rdMolDescriptors = None  # type: ignore[assignment]
    _MORGAN_GEN = None

MAX_PEAKS = 128
MAX_SPECTRA = 4
PEAK_RAW_DIM = 6
META_DIM = 6
FP_DIM = 4096
MACCS_DIM = 167
DESC_DIM = 20
MOL_FEAT_DIM = FP_DIM + MACCS_DIM + DESC_DIM  # 4283
ELEM_DIM = 11
ELEM_BIN_DIM = 6

ADDUCT_VOCAB: list[str] = [
    "<unk>",
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+NH4]+",
    "[M+K]+",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+C2H4O2-H]-",
    "[M+CH3COO]-",
    "[M]+",
    "[M]-",
]

ADDUCT_ALIASES: dict[str, str] = {
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
}

ADDUCT_TO_ID: dict[str, int] = {a: i for i, a in enumerate(ADDUCT_VOCAB)}

_ELEM_LIST = ("C", "H", "O", "N", "S", "P", "F", "Cl", "Br", "I")
_ELEM_SCALES = np.array([50.0, 100.0, 20.0, 10.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0], dtype=np.float32)


def adduct_to_id(adduct: str | None) -> int:
    """Map an adduct string (with aliases) to a fixed vocabulary ID."""
    if not adduct:
        return 0
    s = str(adduct).strip()
    s = ADDUCT_ALIASES.get(s, s)
    return ADDUCT_TO_ID.get(s, 0)


def featurize_spectrum(
    mzs: Any,
    intensities: Any,
    precursor_mz: float,
    neutral_mass: float,
    adduct: str | None,
    ce_ev: float | None = None,
    polarity: str | int | float | None = None,
) -> dict[str, np.ndarray | int]:
    """Featurize one MS/MS spectrum into static [128, 6] + [6] arrays."""
    mz_arr = np.asarray(mzs, dtype=np.float32).ravel()
    it_arr = np.asarray(intensities, dtype=np.float32).ravel()
    n = min(len(mz_arr), len(it_arr))
    mz_arr = mz_arr[:n]
    it_arr = it_arr[:n]

    valid = np.isfinite(mz_arr) & np.isfinite(it_arr) & (mz_arr > 0.0) & (it_arr > 0.0)
    mz_arr = mz_arr[valid]
    it_arr = it_arr[valid]
    n_peaks = int(len(mz_arr))

    peaks = np.zeros((MAX_PEAKS, PEAK_RAW_DIM), dtype=np.float32)
    peak_len = min(n_peaks, MAX_PEAKS)

    prec = float(precursor_mz) if precursor_mz is not None and np.isfinite(precursor_mz) else 0.0
    nm = float(neutral_mass) if neutral_mass is not None and np.isfinite(neutral_mass) else prec

    if peak_len > 0:
        if n_peaks > MAX_PEAKS:
            top_idx = np.argpartition(it_arr, -MAX_PEAKS)[-MAX_PEAKS:]
            mz_arr = mz_arr[top_idx]
            it_arr = it_arr[top_idx]
        order = np.argsort(mz_arr, kind="mergesort")
        mz_arr = mz_arr[order]
        it_arr = it_arr[order]

        max_it = float(np.max(it_arr))
        if max_it > 0.0:
            it_norm = np.clip(it_arr / max_it, 0.0, 1.0)
        else:
            it_norm = np.zeros_like(it_arr)

        denom_prec = max(prec, 1.0)
        log101 = math.log(101.0)
        peaks[:peak_len, 0] = mz_arr / 1000.0
        peaks[:peak_len, 1] = np.sqrt(it_norm)
        peaks[:peak_len, 2] = np.log1p(100.0 * it_norm) / log101
        peaks[:peak_len, 3] = (prec - mz_arr) / 1000.0
        peaks[:peak_len, 4] = mz_arr / denom_prec
        peaks[:peak_len, 5] = it_norm

    ce_known = 1.0 if (ce_ev is not None and np.isfinite(ce_ev) and float(ce_ev) > 0.0) else 0.0
    ce_val = float(np.clip(float(ce_ev), 0.0, 200.0) / 100.0) if ce_known > 0.0 else 0.0

    pol = 1.0
    if polarity is not None:
        if isinstance(polarity, str):
            p_str = polarity.strip().lower()
            if p_str in ("n", "neg", "negative", "-", "-1"):
                pol = -1.0
        elif float(polarity) < 0:
            pol = -1.0
    elif adduct and str(adduct).strip().endswith("-"):
        pol = -1.0

    meta = np.array(
        [
            nm / 1000.0,
            prec / 1000.0,
            ce_val,
            ce_known,
            pol,
            math.log1p(n_peaks) / 6.0,
        ],
        dtype=np.float32,
    )
    return {
        "peaks": peaks,
        "meta": meta,
        "adduct_id": adduct_to_id(adduct),
        "peak_len": peak_len,
    }


def featurize_molecule(smiles_or_mol: str | Chem.Mol) -> dict[str, np.ndarray] | None:
    """Featurize an RDKit molecule or SMILES into static fingerprint + descriptor targets."""
    if isinstance(smiles_or_mol, str):
        mol = Chem.MolFromSmiles(smiles_or_mol)
    else:
        mol = smiles_or_mol
    if mol is None:
        return None

    count_fp = _MORGAN_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32)
    fp4096_bin = (count_fp > 0.0).astype(np.float32)

    maccs = np.zeros(MACCS_DIM, dtype=np.float32)
    maccs_bits = MACCSkeys.GenMACCSKeys(mol)
    maccs[:] = np.asarray(maccs_bits, dtype=np.float32)[:MACCS_DIM]

    mol_h = Chem.AddHs(mol)
    counts = {el: 0 for el in _ELEM_LIST}
    for atom in mol_h.GetAtoms():
        sym = atom.GetSymbol()
        if sym in counts:
            counts[sym] += 1

    nC = counts["C"]
    nH = counts["H"]
    nO = counts["O"]
    nN = counts["N"]
    nS = counts["S"]
    nP = counts["P"]
    nF = counts["F"]
    nCl = counts["Cl"]
    nBr = counts["Br"]
    nI = counts["I"]

    dbe_val = nC - (nH + nF + nCl + nBr + nI) / 2.0 + nN / 2.0 + 1.0
    chiral_centers = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))

    desc20 = np.array(
        [
            Descriptors.ExactMolWt(mol) / 1000.0,
            Descriptors.MolLogP(mol) / 10.0,
            Descriptors.TPSA(mol) / 200.0,
            rdMolDescriptors.CalcFractionCSP3(mol),
            rdMolDescriptors.CalcNumRings(mol) / 10.0,
            rdMolDescriptors.CalcNumAromaticRings(mol) / 6.0,
            rdMolDescriptors.CalcNumAliphaticRings(mol) / 6.0,
            rdMolDescriptors.CalcNumHBD(mol) / 10.0,
            rdMolDescriptors.CalcNumHBA(mol) / 15.0,
            rdMolDescriptors.CalcNumRotatableBonds(mol) / 15.0,
            mol.GetNumHeavyAtoms() / 100.0,
            dbe_val / 20.0,
            nO / max(nC, 1),
            nN / max(nC, 1),
            1.0 if nN > 0 else 0.0,
            1.0 if nS > 0 else 0.0,
            1.0 if nP > 0 else 0.0,
            1.0 if nF > 0 else 0.0,
            1.0 if nCl > 0 else 0.0,
            chiral_centers / 15.0,
        ],
        dtype=np.float32,
    )

    mol_feat = np.empty(MOL_FEAT_DIM, dtype=np.float32)
    mol_feat[:FP_DIM] = np.log1p(count_fp)
    mol_feat[FP_DIM : FP_DIM + MACCS_DIM] = maccs
    mol_feat[FP_DIM + MACCS_DIM :] = desc20
    np.nan_to_num(mol_feat, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    elem_counts = np.array([counts[el] for el in _ELEM_LIST], dtype=np.float32)
    elem_target = np.empty(ELEM_DIM, dtype=np.float32)
    elem_target[:10] = elem_counts / _ELEM_SCALES
    elem_target[10] = dbe_val / 20.0

    elem_bin = np.array(
        [
            1.0 if nN > 0 else 0.0,
            1.0 if nS > 0 else 0.0,
            1.0 if nP > 0 else 0.0,
            1.0 if nF > 0 else 0.0,
            1.0 if nCl > 0 else 0.0,
            1.0 if nBr > 0 else 0.0,
        ],
        dtype=np.float32,
    )

    return {
        "fp4096_bin": fp4096_bin,
        "mol_feat": mol_feat,
        "elem_target": elem_target,
        "elem_bin": elem_bin,
    }


def featurize_spectrum_compact(
    mzs: Any,
    intensities: Any,
    precursor_mz: float,
    neutral_mass: float,
    adduct: str | None,
    ce_ev: float | None = None,
    polarity: str | int | float | None = None,
) -> dict[str, np.ndarray | int]:
    """Compact spectrum featurizer storing only [128, 2] (mz, it_norm) + [6] meta."""
    mz_arr = np.asarray(mzs, dtype=np.float32).ravel()
    it_arr = np.asarray(intensities, dtype=np.float32).ravel()
    n = min(len(mz_arr), len(it_arr))
    mz_arr = mz_arr[:n]
    it_arr = it_arr[:n]

    valid = np.isfinite(mz_arr) & np.isfinite(it_arr) & (mz_arr > 0.0) & (it_arr > 0.0)
    mz_arr = mz_arr[valid]
    it_arr = it_arr[valid]
    n_peaks = int(len(mz_arr))

    peaks_mz_it = np.zeros((MAX_PEAKS, 2), dtype=np.float32)
    peak_len = min(n_peaks, MAX_PEAKS)

    prec = float(precursor_mz) if precursor_mz is not None and np.isfinite(precursor_mz) else 0.0
    nm = float(neutral_mass) if neutral_mass is not None and np.isfinite(neutral_mass) else prec

    if peak_len > 0:
        if n_peaks > MAX_PEAKS:
            top_idx = np.argpartition(it_arr, -MAX_PEAKS)[-MAX_PEAKS:]
            mz_arr = mz_arr[top_idx]
            it_arr = it_arr[top_idx]
        order = np.argsort(mz_arr, kind="mergesort")
        mz_arr = mz_arr[order]
        it_arr = it_arr[order]

        max_it = float(np.max(it_arr))
        it_norm = np.clip(it_arr / max_it, 0.0, 1.0) if max_it > 0.0 else np.zeros_like(it_arr)
        peaks_mz_it[:peak_len, 0] = mz_arr
        peaks_mz_it[:peak_len, 1] = it_norm

    ce_known = 1.0 if (ce_ev is not None and np.isfinite(ce_ev) and float(ce_ev) > 0.0) else 0.0
    ce_val = float(np.clip(float(ce_ev), 0.0, 200.0) / 100.0) if ce_known > 0.0 else 0.0

    pol = 1.0
    if polarity is not None:
        if isinstance(polarity, str):
            p_str = polarity.strip().lower()
            if p_str in ("n", "neg", "negative", "-", "-1"):
                pol = -1.0
        elif float(polarity) < 0:
            pol = -1.0
    elif adduct and str(adduct).strip().endswith("-"):
        pol = -1.0

    meta = np.array(
        [
            nm / 1000.0,
            prec / 1000.0,
            ce_val,
            ce_known,
            pol,
            math.log1p(n_peaks) / 6.0,
        ],
        dtype=np.float32,
    )
    return {
        "peaks_mz_it": peaks_mz_it,
        "meta": meta,
        "adduct_id": adduct_to_id(adduct),
        "peak_len": peak_len,
    }


def expand_peaks_torch(
    peaks_mz_it: torch.Tensor,
    meta: torch.Tensor,
    peak_len: torch.Tensor,
) -> torch.Tensor:
    """Expand [B, S, 128, 2] (mz, it_norm) + meta [B, S, 6] + peak_len [B, S] -> [B, S, 128, 6]."""
    mz = peaks_mz_it[..., 0].float()
    it = peaks_mz_it[..., 1].float()
    prec = meta[..., 1:2].float() * 1000.0  # [B, S, 1]
    denom_prec = torch.clamp(prec, min=1.0)

    log101 = math.log(101.0)
    f0 = mz / 1000.0
    f1 = torch.sqrt(torch.clamp(it, min=0.0))
    f2 = torch.log1p(100.0 * torch.clamp(it, min=0.0)) / log101
    f3 = (prec - mz) / 1000.0
    f4 = mz / denom_prec
    f5 = it

    out = torch.stack([f0, f1, f2, f3, f4, f5], dim=-1)
    pos = torch.arange(MAX_PEAKS, device=out.device).view(1, 1, MAX_PEAKS)
    valid = (pos < peak_len.unsqueeze(-1)).unsqueeze(-1)
    return torch.where(valid, out, torch.zeros_like(out))


def featurize_molecule_compact(smiles_or_mol: str | Any) -> dict[str, np.ndarray] | None:
    """Compact molecule featurizer storing uint8 count FP [4096] + fp16 maccs+desc [187]."""
    res = featurize_molecule(smiles_or_mol)
    if res is None:
        return None
    if isinstance(smiles_or_mol, str):
        mol = Chem.MolFromSmiles(smiles_or_mol)
    else:
        mol = smiles_or_mol
    count_fp = _MORGAN_GEN.GetCountFingerprintAsNumPy(mol)
    fp_count_u8 = np.clip(count_fp, 0, 255).astype(np.uint8)
    maccs_desc_fp16 = res["mol_feat"][FP_DIM:].astype(np.float16)
    return {
        "fp_count_u8": fp_count_u8,
        "maccs_desc_fp16": maccs_desc_fp16,
        "elem_target": res["elem_target"],
        "elem_bin": res["elem_bin"],
    }


def expand_mol_feat_torch(
    fp_count_u8: torch.Tensor,
    maccs_desc_fp16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand [N, 4096] uint8 counts + [N, 187] fp16 maccs/desc -> (mol_feat [N, 4283], fp_bin [N, 4096])."""
    counts = fp_count_u8.float()
    fp_log = torch.log1p(counts)
    fp_bin = (fp_count_u8 > 0).float()
    mol_feat = torch.cat([fp_log, maccs_desc_fp16.float()], dim=-1)
    return mol_feat, fp_bin


class PreLNBlock(nn.Module):
    """Pre-LN Transformer block using SDPA with additive float attention mask."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, dim_feedforward)
        self.ff2 = nn.Linear(dim_feedforward, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, l, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, l, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if q.device.type == "tpu":
            attn_scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
            if attn_mask is not None:
                attn_scores = attn_scores + attn_mask
            attn_probs = F.softmax(attn_scores, dim=-1)
            if self.training and self.dropout > 0.0:
                attn_probs = F.dropout(attn_probs, p=self.dropout)
            attn_out = attn_probs @ v
        else:
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False,
            )
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, l, d)
        x = x + self.drop(self.out_proj(attn_out))

        h2 = self.norm2(x)
        ff = self.ff2(self.drop(F.gelu(self.ff1(h2))))
        x = x + self.drop(ff)
        return x


class ResMLPBlock(nn.Module):
    """Pre-LN Residual MLP block for the molecule encoder."""

    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.gelu(self.fc1(h))
        h = self.drop(h)
        h = self.fc2(h)
        h = self.drop(h)
        return x + h


def soft_tanimoto(pred_probs: torch.Tensor, target_bin: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Differentiable Tanimoto similarity between probabilities and binary fingerprint."""
    inter = (pred_probs * target_bin).sum(dim=-1)
    union = pred_probs.sum(dim=-1) + target_bin.sum(dim=-1) - inter
    return inter / (union + eps)


class SpecGraphNet(nn.Module):
    """Multi-spectrum Transformer + Molecule MLP dual encoder with FP & element heads."""

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        peak_layers: int = 6,
        fusion_layers: int = 2,
        mol_hidden: int = 1024,
        mol_blocks: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        freqs = (2.0 ** torch.linspace(-2.0, 7.0, 16)) * math.pi
        self.register_buffer("fourier_freqs", freqs, persistent=True)

        # 6 raw + 2 * 2 * 16 Fourier = 70
        self.peak_in = nn.Linear(PEAK_RAW_DIM + 64, d_model)
        self.meta_proj = nn.Linear(META_DIM, d_model)
        self.adduct_emb = nn.Embedding(len(ADDUCT_VOCAB), d_model)
        self.cls_spec = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.peak_blocks = nn.ModuleList(
            [PreLNBlock(d_model, nhead, d_model * 4, dropout=dropout) for _ in range(peak_layers)]
        )
        self.peak_norm = nn.LayerNorm(d_model)

        self.cls_mol = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fusion_blocks = nn.ModuleList(
            [PreLNBlock(d_model, nhead, d_model * 4, dropout=dropout) for _ in range(fusion_layers)]
        )
        self.fusion_norm = nn.LayerNorm(d_model)

        self.spec_proj = nn.Linear(d_model, d_model)
        self.fp_head = nn.Sequential(
            nn.Linear(d_model, 1024),
            nn.GELU(),
            nn.Linear(1024, FP_DIM),
        )
        self.elem_trunk = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.GELU(),
        )
        self.elem_head = nn.Linear(256, ELEM_DIM)
        self.elem_bin_head = nn.Linear(256, ELEM_BIN_DIM)

        self.mol_in = nn.Sequential(
            nn.Linear(MOL_FEAT_DIM, mol_hidden),
            nn.LayerNorm(mol_hidden),
            nn.GELU(),
        )
        self.mol_blocks = nn.ModuleList([ResMLPBlock(mol_hidden, dropout=dropout) for _ in range(mol_blocks)])
        self.mol_out = nn.Linear(mol_hidden, d_model)

        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def _encode_peaks(self, peaks: torch.Tensor) -> torch.Tensor:
        # peaks: [B*S, P, 6]
        mz_scaled = peaks[..., 0:1]  # mz / 1000
        nl_scaled = peaks[..., 3:4]  # (prec - mz) / 1000
        ang_mz = mz_scaled * self.fourier_freqs
        ang_nl = nl_scaled * self.fourier_freqs
        feat = torch.cat(
            [peaks, torch.sin(ang_mz), torch.cos(ang_mz), torch.sin(ang_nl), torch.cos(ang_nl)],
            dim=-1,
        )
        return self.peak_in(feat)

    def encode_spectra(
        self,
        peaks: torch.Tensor,
        meta: torch.Tensor,
        adduct_id: torch.Tensor,
        peak_len: torch.Tensor,
        spec_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Encode [B, S, P, 6] spectra into z_spec, fp_logits, elem_pred, elem_bin_logits."""
        b, s, p, _ = peaks.shape
        bs = b * s

        peaks_flat = peaks.view(bs, p, PEAK_RAW_DIM)
        meta_flat = meta.view(bs, META_DIM)
        add_flat = adduct_id.view(bs)
        plen_flat = peak_len.view(bs)

        peak_emb = self._encode_peaks(peaks_flat)  # [BS, P, D]
        cls_tok = self.cls_spec.expand(bs, 1, self.d_model)
        cls_tok = cls_tok + self.meta_proj(meta_flat).unsqueeze(1) + self.adduct_emb(add_flat).unsqueeze(1)
        x = torch.cat([cls_tok, peak_emb], dim=1)  # [BS, 1+P, D]

        pos = torch.arange(p, device=peaks.device).unsqueeze(0)  # [1, P]
        peak_valid = pos < plen_flat.unsqueeze(1)  # [BS, P]
        cls_valid = torch.ones((bs, 1), dtype=torch.bool, device=peaks.device)
        tok_valid = torch.cat([cls_valid, peak_valid], dim=1)  # [BS, 1+P]

        # Additive float mask [BS, 1, 1, 1+P]
        attn_mask = torch.where(tok_valid, 0.0, -1e4).to(dtype=x.dtype).view(bs, 1, 1, p + 1)

        for blk in self.peak_blocks:
            x = blk(x, attn_mask=attn_mask)
        x = self.peak_norm(x)
        h_spec = x[:, 0, :].view(b, s, self.d_model)  # [B, S, D]

        # Cross-spectrum fusion
        cls_mol = self.cls_mol.expand(b, 1, self.d_model)
        y = torch.cat([cls_mol, h_spec], dim=1)  # [B, 1+S, D]

        cls_m_valid = torch.ones((b, 1), dtype=torch.bool, device=peaks.device)
        fusion_valid = torch.cat([cls_m_valid, spec_valid.bool()], dim=1)  # [B, 1+S]
        fusion_mask = torch.where(fusion_valid, 0.0, -1e4).to(dtype=y.dtype).view(b, 1, 1, s + 1)

        for blk in self.fusion_blocks:
            y = blk(y, attn_mask=fusion_mask)
        y = self.fusion_norm(y)
        h_mol = y[:, 0, :]  # [B, D]

        z_spec = F.normalize(self.spec_proj(h_mol.float()), dim=-1)
        fp_logits = self.fp_head(h_mol)
        elem_h = self.elem_trunk(h_mol)
        elem_pred = self.elem_head(elem_h)
        elem_bin_logits = self.elem_bin_head(elem_h)

        return {
            "h_mol": h_mol,
            "z_spec": z_spec,
            "fp_logits": fp_logits,
            "elem_pred": elem_pred,
            "elem_bin_logits": elem_bin_logits,
        }

    def encode_molecules(self, mol_feat: torch.Tensor) -> torch.Tensor:
        """Encode [N, 4283] molecule features into L2-normalized [N, 512] embeddings."""
        h = self.mol_in(mol_feat)
        for blk in self.mol_blocks:
            h = blk(h)
        z_mol = F.normalize(self.mol_out(h).float(), dim=-1)
        return z_mol

    def forward(
        self,
        peaks: torch.Tensor,
        meta: torch.Tensor,
        adduct_id: torch.Tensor,
        peak_len: torch.Tensor,
        spec_valid: torch.Tensor,
        mol_feat: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        out = self.encode_spectra(peaks, meta, adduct_id, peak_len, spec_valid)
        out["z_mol"] = self.encode_molecules(mol_feat)
        return out

    def compute_losses(
        self,
        out: dict[str, torch.Tensor],
        fp_bin: torch.Tensor,
        elem_target: torch.Tensor,
        elem_bin: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute symmetric InfoNCE + BCE/soft-Tanimoto FP + SmoothL1/BCE element losses."""
        z_spec = out["z_spec"].float()
        z_mol = out["z_mol"].float()
        scale = torch.clamp(self.logit_scale, min=-0.5, max=math.log(50.0)).exp()
        logits = (z_spec @ z_mol.t()) * scale
        labels = torch.arange(logits.shape[0], device=logits.device)
        clip_loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))

        fp_logits = out["fp_logits"].float()
        fp_tgt = fp_bin.float()
        fp_bce = F.binary_cross_entropy_with_logits(fp_logits, fp_tgt)
        fp_tan = soft_tanimoto(torch.sigmoid(fp_logits), fp_tgt).mean()
        fp_loss = fp_bce + (1.0 - fp_tan)

        elem_pred = out["elem_pred"].float()
        elem_bin_logits = out["elem_bin_logits"].float()
        elem_diff = (elem_pred - elem_target.float()).abs()
        smooth_l1 = torch.where(elem_diff < 1.0, 0.5 * elem_diff * elem_diff, elem_diff - 0.5).mean()
        elem_loss = smooth_l1 + 0.5 * F.binary_cross_entropy_with_logits(
            elem_bin_logits, elem_bin.float()
        )

        total = clip_loss + 2.0 * fp_loss + 0.3 * elem_loss
        return {
            "total": total,
            "clip": clip_loss,
            "fp": fp_loss,
            "fp_tan": fp_tan,
            "elem": elem_loss,
        }
