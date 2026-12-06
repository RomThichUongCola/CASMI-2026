"""SpecGraphNet-v3: Exact float32 peak-defect Transformer + Stereo-free Multi-FP ResMLP.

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
import torch.utils.checkpoint as ckpt_utils

from casmi.nvidia_kernels import preferred_sdpa_ctx, varlen_qkvpacked_self_attn

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, MACCSkeys, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdFingerprintGenerator import GetAtomPairGenerator, GetMorganGenerator

    _R2_GEN = GetMorganGenerator(radius=2, fpSize=4096)
    _R3_GEN = GetMorganGenerator(radius=3, fpSize=2048)
    _AP_GEN = GetAtomPairGenerator(fpSize=2048)
    _TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
    _TAUT_ENUM.SetMaxTautomers(64)
    _TAUT_ENUM.SetMaxTransforms(64)
except ImportError:  # pragma: no cover
    Chem = None  # type: ignore[assignment]
    Descriptors = None  # type: ignore[assignment]
    MACCSkeys = None  # type: ignore[assignment]
    rdMolDescriptors = None  # type: ignore[assignment]
    _R2_GEN = _R3_GEN = _AP_GEN = _TAUT_ENUM = None

MAX_PEAKS = 128
MAX_SPECTRA = 6
PEAK_RAW_DIM = 8
META_DIM = 6
FP_R2_DIM = 4096
FP_R3_DIM = 2048
FP_AP_DIM = 2048
MACCS_DIM = 167
DESC_DIM = 19  # stereo-free: no chiral_centers
MACCS_DESC_DIM = MACCS_DIM + DESC_DIM  # 186
MOL_FEAT_DIM = FP_R2_DIM + FP_R3_DIM + FP_AP_DIM + MACCS_DESC_DIM  # 8378
ELEM_DIM = 11
ELEM_BIN_DIM = 6
N_FOURIER = 24  # multi-scale up to 2^13 * pi to resolve sub-0.01 Da mass defects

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
    if not adduct:
        return 0
    s = ADDUCT_ALIASES.get(str(adduct).strip(), str(adduct).strip())
    return ADDUCT_TO_ID.get(s, 0)


def featurize_spectrum_v3(
    mzs: Any,
    intensities: Any,
    precursor_mz: float,
    neutral_mass: float,
    adduct: str | None,
    ce_ev: float | None = None,
    polarity: str | int | float | None = None,
) -> dict[str, np.ndarray | int]:
    """Exact float32 m/z & uint16 intensity spectrum featurizer."""
    mz_arr = np.asarray(mzs, dtype=np.float32).ravel()
    it_arr = np.asarray(intensities, dtype=np.float32).ravel()
    n = min(len(mz_arr), len(it_arr))
    mz_arr, it_arr = mz_arr[:n], it_arr[:n]
    valid = np.isfinite(mz_arr) & np.isfinite(it_arr) & (mz_arr > 0.0) & (it_arr > 0.0)
    mz_arr, it_arr = mz_arr[valid], it_arr[valid]
    n_peaks = int(len(mz_arr))

    peaks_mz = np.zeros(MAX_PEAKS, dtype=np.float32)
    peaks_it_u16 = np.zeros(MAX_PEAKS, dtype=np.uint16)
    peak_len = min(n_peaks, MAX_PEAKS)

    prec = float(precursor_mz) if precursor_mz is not None and np.isfinite(precursor_mz) else 0.0
    nm = float(neutral_mass) if neutral_mass is not None and np.isfinite(neutral_mass) else prec

    if peak_len > 0:
        if n_peaks > MAX_PEAKS:
            top_idx = np.argpartition(it_arr, -MAX_PEAKS)[-MAX_PEAKS:]
            mz_arr, it_arr = mz_arr[top_idx], it_arr[top_idx]
        order = np.argsort(mz_arr, kind="mergesort")
        mz_arr, it_arr = mz_arr[order], it_arr[order]
        max_it = float(np.max(it_arr))
        it_norm = np.clip(it_arr / max_it, 0.0, 1.0) if max_it > 0.0 else np.zeros_like(it_arr)
        peaks_mz[:peak_len] = mz_arr
        peaks_it_u16[:peak_len] = np.round(it_norm * 65535.0).astype(np.uint16)

    ce_known = 1.0 if (ce_ev is not None and np.isfinite(ce_ev) and float(ce_ev) > 0.0) else 0.0
    ce_val = float(np.clip(float(ce_ev), 0.0, 200.0) / 100.0) if ce_known > 0.0 else 0.0
    pol = 1.0
    if polarity is not None:
        if isinstance(polarity, str):
            if polarity.strip().lower() in ("n", "neg", "negative", "-", "-1"):
                pol = -1.0
        elif float(polarity) < 0:
            pol = -1.0
    elif adduct and str(adduct).strip().endswith("-"):
        pol = -1.0

    meta = np.array(
        [nm / 1000.0, prec / 1000.0, ce_val, ce_known, pol, math.log1p(n_peaks) / 6.0],
        dtype=np.float32,
    )
    return {
        "peaks_mz": peaks_mz,
        "peaks_it_u16": peaks_it_u16,
        "meta": meta,
        "adduct_id": adduct_to_id(adduct),
        "peak_len": peak_len,
    }


def featurize_molecule_v3(smiles_or_mol: str | Any, canonicalize_tautomer: bool = True) -> dict[str, Any] | None:
    """Stereo-free, tautomer-canonicalized multi-FP molecule featurizer (zero chiral features)."""
    if isinstance(smiles_or_mol, str):
        mol = Chem.MolFromSmiles(smiles_or_mol)
    else:
        mol = Chem.Mol(smiles_or_mol) if smiles_or_mol is not None else None
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    if canonicalize_tautomer and _TAUT_ENUM is not None:
        try:
            mol = _TAUT_ENUM.Canonicalize(mol)
        except Exception:
            pass

    r2_cnt = _R2_GEN.GetCountFingerprintAsNumPy(mol)
    fp_r2_u8 = np.clip(r2_cnt, 0, 255).astype(np.uint8)
    fp_r3_bin = _R3_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8)
    fp_ap_bin = _AP_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8)

    maccs = np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)[:MACCS_DIM]
    counts = {el: 0 for el in _ELEM_LIST}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym in counts:
            counts[sym] += 1
        counts["H"] += atom.GetTotalNumHs()
    nC, nH, nO, nN = counts["C"], counts["H"], counts["O"], counts["N"]
    dbe = nC - (nH + counts["F"] + counts["Cl"] + counts["Br"] + counts["I"]) / 2.0 + nN / 2.0 + 1.0

    desc19 = np.array(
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
            dbe / 20.0,
            nO / max(nC, 1),
            nN / max(nC, 1),
            1.0 if nN > 0 else 0.0,
            1.0 if counts["S"] > 0 else 0.0,
            1.0 if counts["P"] > 0 else 0.0,
            1.0 if counts["F"] > 0 else 0.0,
            1.0 if counts["Cl"] > 0 else 0.0,
        ],
        dtype=np.float32,
    )
    md = np.concatenate([maccs, desc19]).astype(np.float32)
    np.nan_to_num(md, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    elem_t = np.empty(ELEM_DIM, dtype=np.float32)
    elem_t[:10] = np.array([counts[el] for el in _ELEM_LIST], dtype=np.float32) / _ELEM_SCALES
    elem_t[10] = dbe / 20.0
    elem_b = np.array(
        [
            1.0 if nN > 0 else 0.0,
            1.0 if counts["S"] > 0 else 0.0,
            1.0 if counts["P"] > 0 else 0.0,
            1.0 if counts["F"] > 0 else 0.0,
            1.0 if counts["Cl"] > 0 else 0.0,
            1.0 if counts["Br"] > 0 else 0.0,
        ],
        dtype=np.float32,
    )
    return {
        "fp_r2_u8": fp_r2_u8,
        "fp_r3_pack": np.packbits(fp_r3_bin),
        "fp_ap_pack": np.packbits(fp_ap_bin),
        "maccs_desc_fp16": md.astype(np.float16),
        "elem_target": elem_t,
        "elem_bin": elem_b,
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "exact_mass": float(Descriptors.ExactMolWt(mol)),
        "inchikey14": Chem.MolToInchiKey(mol)[:14],
    }


def expand_peaks_v3_torch(
    peaks_mz: torch.Tensor,
    peaks_it_u16: torch.Tensor,
    meta: torch.Tensor,
    peak_len: torch.Tensor,
) -> torch.Tensor:
    """Expand [B, S, 128] float32 m/z + uint16 it -> [B, S, 128, 8] with mass defects."""
    mz = peaks_mz.float()
    it = peaks_it_u16.float() / 65535.0
    prec = torch.clamp(meta[..., 1:2].float() * 1000.0, min=1.0)
    nl = prec - mz
    log101 = math.log(101.0)
    mz_def = mz - torch.round(mz)
    nl_def = nl - torch.round(nl)
    out = torch.stack(
        [
            mz / 1000.0,
            torch.sqrt(torch.clamp(it, min=0.0)),
            torch.log1p(100.0 * torch.clamp(it, min=0.0)) / log101,
            nl / 1000.0,
            mz / prec,
            it,
            mz_def,
            nl_def,
        ],
        dim=-1,
    )
    pos = torch.arange(peaks_mz.shape[-1], device=out.device).view(1, 1, peaks_mz.shape[-1])
    return torch.where((pos < peak_len.unsqueeze(-1)).unsqueeze(-1), out, torch.zeros_like(out))


def expand_mol_feat_v3_torch(
    fp_r2_u8: torch.Tensor,
    fp_r3_in: torch.Tensor,
    fp_ap_in: torch.Tensor,
    maccs_desc_fp16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack uint8/packed bit features into [N, 8378] mol_feat, [N, 4096] r2_bin, [N, 2048] r3_bin."""
    if fp_r3_in.shape[-1] == FP_R3_DIM:
        r3_bin = fp_r3_in.float()
    else:
        shifts = torch.arange(7, -1, -1, device=fp_r3_in.device, dtype=torch.uint8)
        r3_bin = ((fp_r3_in.unsqueeze(-1) >> shifts) & 1).reshape(fp_r3_in.shape[0], FP_R3_DIM).float()
    if fp_ap_in.shape[-1] == FP_AP_DIM:
        ap_bin = fp_ap_in.float()
    else:
        shifts = torch.arange(7, -1, -1, device=fp_ap_in.device, dtype=torch.uint8)
        ap_bin = ((fp_ap_in.unsqueeze(-1) >> shifts) & 1).reshape(fp_ap_in.shape[0], FP_AP_DIM).float()
    r2_log = torch.log1p(fp_r2_u8.float())
    r2_bin = (fp_r2_u8 > 0).float()
    mol_feat = torch.cat([r2_log, r3_bin, ap_bin, maccs_desc_fp16.float()], dim=-1)
    return mol_feat, r2_bin, r3_bin


class FP32LayerNorm(nn.LayerNorm):
    """LayerNorm computed in float32 on TPU for autocast compatibility; native fused kernel elsewhere."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if input.device.type == "tpu":
            w = self.weight.float() if self.weight is not None else None
            b = self.bias.float() if self.bias is not None else None
            return F.layer_norm(input.float(), self.normalized_shape, w, b, self.eps).to(input.dtype)
        return super().forward(input)


class PreLNBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model, self.nhead, self.head_dim, self.dropout = d_model, nhead, d_model // nhead, dropout
        self.norm1 = FP32LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm2 = FP32LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, dim_feedforward)
        self.ff2 = nn.Linear(dim_feedforward, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, l, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, l, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if q.device.type in ("tpu", "xla"):
            attn_scores = (q @ k.transpose(-2, -1)) * (self.head_dim**-0.5)
            if attn_mask is not None:
                attn_scores = attn_scores + attn_mask
            attn_probs = F.softmax(attn_scores, dim=-1)
            attn_out = attn_probs @ v
        else:
            with preferred_sdpa_ctx(q.device):
                attn_out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
                )
        x = x + self.drop(self.out_proj(attn_out.transpose(1, 2).contiguous().view(b, l, d)))
        return x + self.drop(self.ff2(self.drop(F.gelu(self.ff1(self.norm2(x))))))

    def forward_varlen(self, x_packed: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int) -> torch.Tensor:
        """Zero-pad Varlen FlashAttention-2 forward on [T, D] packed MS2 peaks (CUDA sm_80+)."""
        t, d = x_packed.shape
        qkv = self.qkv(self.norm1(x_packed)).view(t, 3, self.nhead, self.head_dim)
        attn_out = varlen_qkvpacked_self_attn(qkv, cu_seqlens, max_seqlen, causal=False)
        x_packed = x_packed + self.drop(self.out_proj(attn_out.reshape(t, d)))
        return x_packed + self.drop(self.ff2(self.drop(F.gelu(self.ff1(self.norm2(x_packed))))))


class ResMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = FP32LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.fc2(self.drop(F.gelu(self.fc1(self.norm(x))))))


def soft_tanimoto(pred_probs: torch.Tensor, target_bin: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    inter = (pred_probs * target_bin).sum(dim=-1)
    return inter / (pred_probs.sum(dim=-1) + target_bin.sum(dim=-1) - inter + eps)


class SpecGraphNetV3(nn.Module):
    """Exact-m/z multi-scale Fourier Transformer + Stereo-free Multi-FP ResMLP."""

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        peak_layers: int = 6,
        fusion_layers: int = 2,
        mol_hidden: int = 1024,
        mol_blocks: int = 4,
        dropout: float = 0.1,
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.grad_checkpoint = grad_checkpoint
        self.register_buffer("fourier_freqs", (2.0 ** torch.linspace(-2.0, 13.0, N_FOURIER)) * math.pi, persistent=True)
        # 8 raw + 2 * 2 * 24 Fourier = 104
        self.peak_in = nn.Linear(PEAK_RAW_DIM + 4 * N_FOURIER, d_model)
        self.meta_proj = nn.Linear(META_DIM, d_model)
        self.adduct_emb = nn.Embedding(len(ADDUCT_VOCAB), d_model)
        self.cls_spec = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.peak_blocks = nn.ModuleList([PreLNBlock(d_model, nhead, d_model * 4, dropout=dropout) for _ in range(peak_layers)])
        self.peak_norm = FP32LayerNorm(d_model)
        self.cls_mol = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fusion_blocks = nn.ModuleList([PreLNBlock(d_model, nhead, d_model * 4, dropout=dropout) for _ in range(fusion_layers)])
        self.fusion_norm = FP32LayerNorm(d_model)
        self.spec_proj = nn.Linear(d_model, d_model)

        self.fp_r2_head = nn.Sequential(nn.Linear(d_model, 1024), nn.GELU(), nn.Linear(1024, FP_R2_DIM))
        self.fp_r3_head = nn.Sequential(nn.Linear(d_model, 1024), nn.GELU(), nn.Linear(1024, FP_R3_DIM))
        self.elem_trunk = nn.Sequential(nn.Linear(d_model, 256), nn.GELU())
        self.elem_head = nn.Linear(256, ELEM_DIM)
        self.elem_bin_head = nn.Linear(256, ELEM_BIN_DIM)

        self.mol_in = nn.Sequential(nn.Linear(MOL_FEAT_DIM, mol_hidden), FP32LayerNorm(mol_hidden), nn.GELU())
        self.mol_blocks = nn.ModuleList([ResMLPBlock(mol_hidden, dropout=dropout) for _ in range(mol_blocks)])
        self.mol_out = nn.Linear(mol_hidden, d_model)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def _encode_peaks(self, peaks: torch.Tensor) -> torch.Tensor:
        ang_mz = peaks[..., 0:1] * self.fourier_freqs
        ang_nl = peaks[..., 3:4] * self.fourier_freqs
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
        b, s, p, _ = peaks.shape
        bs = b * s
        peak_emb = self._encode_peaks(peaks.view(bs, p, PEAK_RAW_DIM))
        cls_tok = (
            self.cls_spec.expand(bs, 1, self.d_model)
            + self.meta_proj(meta.view(bs, META_DIM)).unsqueeze(1)
            + self.adduct_emb(adduct_id.view(bs)).unsqueeze(1)
        )
        x = torch.cat([cls_tok, peak_emb], dim=1)
        pos = torch.arange(p, device=peaks.device).unsqueeze(0)
        peak_valid = pos < peak_len.view(bs).unsqueeze(1)
        if self.training:
            peak_valid = peak_valid & ((torch.rand_like(peak_valid.float()) > 0.10) | (pos < 3))
        tok_valid = torch.cat([torch.ones((bs, 1), dtype=torch.bool, device=peaks.device), peak_valid], dim=1)
        attn_mask = torch.where(tok_valid, 0.0, -1e4).to(dtype=x.dtype).view(bs, 1, 1, p + 1)
        for blk in self.peak_blocks:
            if self.training and self.grad_checkpoint:
                if x.device.type == "tpu" and blk.dropout > 0.0:
                    raise RuntimeError("grad_checkpoint on TPU with dropout > 0 corrupts backward gradients because preserve_rng_state=False")
                x = ckpt_utils.checkpoint(blk, x, attn_mask, use_reentrant=False, preserve_rng_state=(x.device.type != "tpu"))
            else:
                x = blk(x, attn_mask=attn_mask)
        h_spec = self.peak_norm(x)[:, 0, :].view(b, s, self.d_model)

        y = torch.cat([self.cls_mol.expand(b, 1, self.d_model), h_spec], dim=1)
        f_valid = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=peaks.device), spec_valid.bool()], dim=1)
        f_mask = torch.where(f_valid, 0.0, -1e4).to(dtype=y.dtype).view(b, 1, 1, s + 1)
        for blk in self.fusion_blocks:
            y = blk(y, attn_mask=f_mask)
        h_mol = self.fusion_norm(y)[:, 0, :]
        eh = self.elem_trunk(h_mol)
        return {
            "h_mol": h_mol,
            "z_spec": F.normalize(self.spec_proj(h_mol.float()), dim=-1),
            "fp_r2_logits": self.fp_r2_head(h_mol),
            "fp_r3_logits": self.fp_r3_head(h_mol),
            "elem_pred": self.elem_head(eh),
            "elem_bin_logits": self.elem_bin_head(eh),
        }

    def _encode_peak_bucket(
        self,
        peaks_flat: torch.Tensor,
        meta_flat: torch.Tensor,
        adduct_flat: torch.Tensor,
        peak_len_flat: torch.Tensor,
    ) -> torch.Tensor:
        """Encode M packed spectra [M, P, 8] -> [M, d_model]."""
        m, p, _ = peaks_flat.shape
        peak_emb = self._encode_peaks(peaks_flat)
        cls_tok = (
            self.cls_spec.expand(m, 1, self.d_model)
            + self.meta_proj(meta_flat).unsqueeze(1)
            + self.adduct_emb(adduct_flat).unsqueeze(1)
        )
        x = torch.cat([cls_tok, peak_emb], dim=1)
        pos = torch.arange(p, device=peaks_flat.device).unsqueeze(0)
        peak_valid = pos < peak_len_flat.unsqueeze(1)
        if self.training:
            peak_valid = peak_valid & ((torch.rand_like(peak_valid.float()) > 0.10) | (pos < 3))
        tok_valid = torch.cat([torch.ones((m, 1), dtype=torch.bool, device=peaks_flat.device), peak_valid], dim=1)
        attn_mask = torch.where(tok_valid, 0.0, -1e4).to(dtype=x.dtype).view(m, 1, 1, p + 1)
        for blk in self.peak_blocks:
            if self.training and self.grad_checkpoint:
                if x.device.type == "tpu" and blk.dropout > 0.0:
                    raise RuntimeError("grad_checkpoint on TPU with dropout > 0 corrupts backward gradients because preserve_rng_state=False")
                x = ckpt_utils.checkpoint(blk, x, attn_mask, use_reentrant=False, preserve_rng_state=(x.device.type != "tpu"))
            else:
                x = blk(x, attn_mask=attn_mask)
        return self.peak_norm(x)[:, 0, :]

    def _fuse_and_head(self, h_spec: torch.Tensor, spec_valid: torch.Tensor) -> dict[str, torch.Tensor]:
        b, s, _ = h_spec.shape
        y = torch.cat([self.cls_mol.expand(b, 1, self.d_model), h_spec], dim=1)
        f_valid = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=h_spec.device), spec_valid.bool()], dim=1)
        f_mask = torch.where(f_valid, 0.0, -1e4).to(dtype=y.dtype).view(b, 1, 1, s + 1)
        for blk in self.fusion_blocks:
            y = blk(y, attn_mask=f_mask)
        h_mol = self.fusion_norm(y)[:, 0, :]
        eh = self.elem_trunk(h_mol)
        return {
            "h_mol": h_mol,
            "z_spec": F.normalize(self.spec_proj(h_mol.float()), dim=-1),
            "fp_r2_logits": self.fp_r2_head(h_mol),
            "fp_r3_logits": self.fp_r3_head(h_mol),
            "elem_pred": self.elem_head(eh),
            "elem_bin_logits": self.elem_bin_head(eh),
        }

    def encode_spectra_packed(
        self,
        peaks_flat: torch.Tensor,
        meta_flat: torch.Tensor,
        adduct_flat: torch.Tensor,
        peak_len_flat: torch.Tensor,
        slot_idx: torch.Tensor,
        spec_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Encode only the M packed valid spectra, then scatter into [B, S, D] for fusion."""
        h_flat = self._encode_peak_bucket(peaks_flat, meta_flat, adduct_flat, peak_len_flat)
        h_pad = torch.cat([h_flat, torch.zeros((1, self.d_model), dtype=h_flat.dtype, device=h_flat.device)], dim=0)
        return self._fuse_and_head(h_pad[slot_idx], spec_valid)

    def encode_spectra_bucketed(
        self,
        buckets: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] | tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], ...],
        slot_idx: torch.Tensor,
        spec_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Encode multiple static-width spectrum buckets (e.g. L=32/64/128), concatenate, and scatter into [B, S, D]."""
        h_list = [self._encode_peak_bucket(pk, mt, ad, pl) for pk, mt, ad, pl in buckets]
        h_list.append(torch.zeros((1, self.d_model), dtype=h_list[0].dtype, device=h_list[0].device))
        h_pad = torch.cat(h_list, dim=0)
        return self._fuse_and_head(h_pad[slot_idx], spec_valid)

    def encode_molecules(self, mol_feat: torch.Tensor) -> torch.Tensor:
        h = self.mol_in(mol_feat)
        for blk in self.mol_blocks:
            h = blk(h)
        return F.normalize(self.mol_out(h).float(), dim=-1)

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

    def forward_packed(
        self,
        peaks_flat: torch.Tensor,
        meta_flat: torch.Tensor,
        adduct_flat: torch.Tensor,
        peak_len_flat: torch.Tensor,
        slot_idx: torch.Tensor,
        spec_valid: torch.Tensor,
        mol_feat: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        out = self.encode_spectra_packed(peaks_flat, meta_flat, adduct_flat, peak_len_flat, slot_idx, spec_valid)
        out["z_mol"] = self.encode_molecules(mol_feat)
        return out

    def forward_bucketed(
        self,
        buckets: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] | tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], ...],
        slot_idx: torch.Tensor,
        spec_valid: torch.Tensor,
        mol_feat: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        out = self.encode_spectra_bucketed(buckets, slot_idx, spec_valid)
        out["z_mol"] = self.encode_molecules(mol_feat)
        return out

    def compute_losses(
        self,
        out: dict[str, torch.Tensor],
        fp_r2_bin: torch.Tensor,
        fp_r3_bin: torch.Tensor,
        elem_target: torch.Tensor,
        elem_bin: torch.Tensor,
        formula_hash: torch.Tensor | None = None,
        hard_margin: float = 0.15,
        w_r2: float = 1.5,
        w_r3: float = 1.0,
        w_elem: float = 0.3,
    ) -> dict[str, torch.Tensor]:
        z_spec = out["z_spec"].float()
        z_mol = out["z_mol"].float()
        scale = torch.clamp(self.logit_scale, min=-0.5, max=math.log(50.0)).exp()
        logits = (z_spec @ z_mol.t()) * scale
        n = logits.shape[0]
        labels = torch.arange(n, device=logits.device)
        if formula_hash is not None and hard_margin > 0.0:
            eye = torch.eye(n, dtype=torch.bool, device=logits.device)
            same_f = (formula_hash.unsqueeze(1) == formula_hash.unsqueeze(0)) & (~eye)
            # Additive margin penalty on off-diagonal same-formula isomer negatives
            logits_h = logits + same_f.float() * (hard_margin * scale)
            clip_loss = 0.5 * (F.cross_entropy(logits_h, labels) + F.cross_entropy(logits_h.t(), labels))
        else:
            clip_loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))

        r2_logits, r2_tgt = out["fp_r2_logits"].float(), fp_r2_bin.float()
        r2_tan = soft_tanimoto(torch.sigmoid(r2_logits), r2_tgt).mean()
        r2_loss = F.binary_cross_entropy_with_logits(r2_logits, r2_tgt) + (1.0 - r2_tan)

        r3_logits, r3_tgt = out["fp_r3_logits"].float(), fp_r3_bin.float()
        r3_tan = soft_tanimoto(torch.sigmoid(r3_logits), r3_tgt).mean()
        r3_loss = F.binary_cross_entropy_with_logits(r3_logits, r3_tgt) + (1.0 - r3_tan)

        elem_diff = (out["elem_pred"].float() - elem_target.float()).abs()
        smooth_l1 = torch.where(elem_diff < 1.0, 0.5 * elem_diff * elem_diff, elem_diff - 0.5).mean()
        elem_loss = smooth_l1 + 0.5 * F.binary_cross_entropy_with_logits(
            out["elem_bin_logits"].float(), elem_bin.float()
        )
        total = clip_loss + w_r2 * r2_loss + w_r3 * r3_loss + w_elem * elem_loss
        return {
            "total": total,
            "clip": clip_loss,
            "r2_tan": r2_tan,
            "r3_tan": r3_tan,
        }
