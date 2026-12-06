"""SpecMolGNN-v1: Orthogonal 2D Molecular Graphormer + Exact-m/z Fourier Peak Transformer.

Static-shape PyTorch implementation (MAX_ATOMS=63 -> L=64 power-of-2 tile, zero PyG dependency)
for TPU v5e/v6e, CUDA BF16/FP16, and CPU inference.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from casmi.nvidia_kernels import preferred_sdpa_ctx
from casmi.specgraphnet_v3 import (
    ADDUCT_VOCAB,
    ELEM_BIN_DIM,
    ELEM_DIM,
    FP_R2_DIM,
    META_DIM,
    N_FOURIER,
    PEAK_RAW_DIM,
    FP32LayerNorm,
    PreLNBlock,
    soft_tanimoto,
)

try:
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    _TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
    _TAUT_ENUM.SetMaxTautomers(64)
    _TAUT_ENUM.SetMaxTransforms(64)
except ImportError:  # pragma: no cover
    Chem = None  # type: ignore[assignment]
    _TAUT_ENUM = None

MAX_ATOMS = 63
PAIR_TRIU_LEN = (MAX_ATOMS * (MAX_ATOMS - 1)) // 2  # 1953
ATOM_FEAT_EXP_DIM = 28

_ELEM_VOCAB = ("C", "H", "O", "N", "S", "P", "F", "Cl", "Br", "I", "B")
_ELEM_TO_ID = {e: i for i, e in enumerate(_ELEM_VOCAB)}
_TRIU_I, _TRIU_J = np.triu_indices(MAX_ATOMS, k=1)
_PAIR_LUT_NP = np.full((MAX_ATOMS, MAX_ATOMS), PAIR_TRIU_LEN, dtype=np.int32)
_PAIR_LUT_NP[_TRIU_I, _TRIU_J] = np.arange(PAIR_TRIU_LEN, dtype=np.int32)
_PAIR_LUT_NP[_TRIU_J, _TRIU_I] = np.arange(PAIR_TRIU_LEN, dtype=np.int32)
_PAIR_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _hybrid_id(hyb: Any) -> int:
    if Chem is None:
        return 0
    ht = Chem.HybridizationType
    if hyb == ht.SP:
        return 1
    if hyb == ht.SP2:
        return 2
    if hyb == ht.SP3:
        return 3
    if hyb in (ht.SP3D, ht.SP3D2):
        return 4
    return 0


def _bond_type_id(bond: Any) -> int:
    if Chem is None or bond is None:
        return 0
    bt = Chem.BondType
    t = bond.GetBondType()
    if t == bt.SINGLE:
        return 1
    if t == bt.DOUBLE:
        return 2
    if t == bt.TRIPLE:
        return 3
    if t == bt.AROMATIC:
        return 4
    return 1


def featurize_graph_v1(
    smiles_or_mol: str | Any,
    canonicalize_tautomer: bool = True,
) -> dict[str, Any] | None:
    """Stereo-free, tautomer-canonicalized 2D molecular graph featurizer (MAX_ATOMS=63)."""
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

    n_raw = mol.GetNumAtoms()
    if n_raw == 0:
        return None
    n_atoms = min(n_raw, MAX_ATOMS)
    atom_u8 = np.zeros((MAX_ATOMS, 6), dtype=np.uint8)
    ring_info = mol.GetRingInfo()
    large_ring_atoms: set[int] = set()
    for ring in ring_info.AtomRings():
        if len(ring) >= 7:
            large_ring_atoms.update(ring)

    for idx in range(n_atoms):
        a = mol.GetAtomWithIdx(idx)
        atom_u8[idx, 0] = _ELEM_TO_ID.get(a.GetSymbol(), len(_ELEM_VOCAB))
        atom_u8[idx, 1] = min(7, max(0, int(a.GetDegree())))
        atom_u8[idx, 2] = min(4, max(0, int(a.GetFormalCharge()) + 2))
        atom_u8[idx, 3] = min(4, max(0, int(a.GetTotalNumHs())))
        atom_u8[idx, 4] = _hybrid_id(a.GetHybridization())
        mask = 0
        if a.GetIsAromatic():
            mask |= 1
        if a.IsInRing():
            mask |= 2
        if a.IsInRingSize(3):
            mask |= 4
        if a.IsInRingSize(4):
            mask |= 8
        if a.IsInRingSize(5):
            mask |= 16
        if a.IsInRingSize(6):
            mask |= 32
        if idx in large_ring_atoms:
            mask |= 64
        atom_u8[idx, 5] = mask

    dmat = Chem.GetDistanceMatrix(mol)
    spd_mat = np.full((MAX_ATOMS, MAX_ATOMS), 15, dtype=np.uint8)
    sub_d = np.where(np.isfinite(dmat[:n_atoms, :n_atoms]) & (dmat[:n_atoms, :n_atoms] < 1000.0), dmat[:n_atoms, :n_atoms], 15.0)
    spd_mat[:n_atoms, :n_atoms] = np.clip(np.rint(sub_d), 0, 15).astype(np.uint8)

    bond_mat = np.zeros((MAX_ATOMS, MAX_ATOMS), dtype=np.uint8)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i < n_atoms and j < n_atoms:
            bt = _bond_type_id(b)
            bond_mat[i, j] = bt
            bond_mat[j, i] = bt

    packed_mat = (bond_mat << 4) | spd_mat
    pair_triu_u8 = packed_mat[_TRIU_I, _TRIU_J].astype(np.uint8)
    return {
        "atom_u8": atom_u8,
        "n_atoms": int(n_atoms),
        "pair_triu_u8": pair_triu_u8,
        "inchikey14": Chem.MolToInchiKey(mol)[:14],
    }


def expand_atom_feat_v1_torch(
    atom_u8: torch.Tensor,
    n_atoms: torch.Tensor,
) -> torch.Tensor:
    """Fast atom-only expansion [B,63,28] without building unused [B,63,63] pair mats."""
    b = atom_u8.shape[0]
    dev = atom_u8.device
    a_i32 = atom_u8.to(torch.int32)
    elem_id = a_i32[..., 0:1].clamp(0, 11)
    elem_oh = (elem_id == torch.arange(12, device=dev, dtype=torch.int32).view(1, 1, 12)).float()
    deg = a_i32[..., 1:2].float() * 0.25
    chg = (a_i32[..., 2:3].float() - 2.0) * 0.5
    num_h = a_i32[..., 3:4].float() * 0.25
    hyb_id = a_i32[..., 4:5].clamp(0, 4)
    hyb_oh = (hyb_id == torch.arange(5, device=dev, dtype=torch.int32).view(1, 1, 5)).float()
    rbits = a_i32[..., 5:6]
    shifts = torch.arange(7, device=dev, dtype=torch.int32).view(1, 1, 7)
    ring_feats = ((rbits >> shifts) & 1).float()
    nat_feat = (n_atoms.float() * (1.0 / float(MAX_ATOMS))).view(b, 1, 1).expand(b, MAX_ATOMS, 1)
    return torch.cat([elem_oh, deg, chg, num_h, hyb_oh, ring_feats, nat_feat], dim=-1)


def expand_graph_v1_torch(
    atom_u8: torch.Tensor,
    n_atoms: torch.Tensor,
    pair_triu_u8: torch.Tensor,
    pair_lut: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand compact uint8 graph tensors into float atom features [B,63,28] and symmetric [B,63,63] int32 mats."""
    dev = atom_u8.device
    atom_feat = expand_atom_feat_v1_torch(atom_u8, n_atoms)

    if pair_lut is None:
        lut = _PAIR_LUT_CACHE.get(dev)
        if lut is None:
            lut = torch.from_numpy(_PAIR_LUT_NP).to(dev)
            _PAIR_LUT_CACHE[dev] = lut
    else:
        lut = pair_lut
    p_pad = F.pad(pair_triu_u8.to(torch.int32), (0, 1), value=0)
    packed = p_pad[:, lut]
    bond_mat = (packed >> 4) & 0xF
    spd_mat = packed & 0xF
    return atom_feat, bond_mat, spd_mat


class GraphormerBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model, self.nhead, self.head_dim = d_model, nhead, d_model // nhead
        self.norm1 = FP32LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm2 = FP32LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, dim_feedforward)
        self.ff2 = nn.Linear(dim_feedforward, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        b, l, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, l, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if q.device.type in ("tpu", "xla"):
            scores = (q @ k.transpose(-2, -1)) * (self.head_dim**-0.5) + attn_bias
            attn_out = F.softmax(scores, dim=-1) @ v
        else:
            with preferred_sdpa_ctx(q.device):
                attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=0.0, is_causal=False)
        x = x + self.drop(self.out_proj(attn_out.transpose(1, 2).contiguous().view(b, l, d)))
        return x + self.drop(self.ff2(self.drop(F.gelu(self.ff1(self.norm2(x))))))


class MolGraphormerEncoder(nn.Module):
    """Static L=64 (CLS + 63 atoms) 2D Graphormer encoder with bond + SPD attention biases."""

    def __init__(
        self,
        d_model: int = 384,
        out_dim: int = 512,
        nhead: int = 8,
        layers: int = 6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.atom_in = nn.Sequential(nn.Linear(ATOM_FEAT_EXP_DIM, d_model), FP32LayerNorm(d_model), nn.GELU())
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.spd_emb = nn.Embedding(16, nhead)
        self.bond_emb = nn.Embedding(5, nhead)
        self.cls_bias = nn.Parameter(torch.zeros(1, nhead, 1, 1))
        self.blocks = nn.ModuleList([GraphormerBlock(d_model, nhead, d_model * 4, dropout=dropout) for _ in range(layers)])
        self.norm = FP32LayerNorm(d_model)
        self.mol_out = nn.Linear(d_model, out_dim)
        self.register_buffer("pair_lut", torch.from_numpy(_PAIR_LUT_NP.copy()), persistent=False)
        self.register_buffer("spd_lut80", torch.arange(80, dtype=torch.int32) & 0xF, persistent=False)
        self.register_buffer("bond_lut80", (torch.arange(80, dtype=torch.int32) >> 4).clamp(0, 4), persistent=False)
        self.register_buffer("c80", torch.arange(80, dtype=torch.int32).view(1, 1, 80), persistent=False)
        idx = torch.arange(MAX_ATOMS + 1, dtype=torch.int32)
        self.register_buffer("cls_mask", (idx.view(1, 1, MAX_ATOMS + 1, 1) == 0) | (idx.view(1, 1, 1, MAX_ATOMS + 1) == 0), persistent=False)
        self.register_buffer("pos63", torch.arange(MAX_ATOMS, dtype=torch.int32).unsqueeze(0), persistent=False)

    def forward_triu(
        self,
        atom_feat: torch.Tensor,
        n_atoms: torch.Tensor,
        pair_triu_u8: torch.Tensor,
    ) -> torch.Tensor:
        """TPU-fast exact forward using 80-entry MXU pair bias on upper-triangular pairs (zero scatter-add)."""
        b = atom_feat.shape[0]
        h_atoms = self.atom_in(atom_feat)
        x = torch.cat([self.cls_tok.expand(b, 1, self.d_model), h_atoms], dim=1)

        w80 = (self.spd_emb.weight[self.spd_lut80] + self.bond_emb.weight[self.bond_lut80]).to(dtype=x.dtype)
        p_oh = (pair_triu_u8.to(torch.int32).clamp(0, 79).unsqueeze(-1) == self.c80).to(dtype=x.dtype)
        p_bias_triu = p_oh @ w80  # [B, 1953, nhead]
        p_bias_pad = torch.cat([p_bias_triu, w80[0:1].unsqueeze(0).expand(b, 1, self.nhead)], dim=1)
        pair_bias = p_bias_pad[:, self.pair_lut].permute(0, 3, 1, 2)  # [B, nhead, 63, 63]
        attn_bias = F.pad(pair_bias, (1, 0, 1, 0), value=0.0)
        attn_bias = torch.where(self.cls_mask, self.cls_bias.to(dtype=x.dtype), attn_bias)

        atom_valid = self.pos63 < n_atoms.to(torch.int32).unsqueeze(1)
        tok_valid = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=x.device), atom_valid], dim=1)
        key_mask = torch.where(tok_valid, 0.0, -1e4).to(dtype=x.dtype).view(b, 1, 1, MAX_ATOMS + 1)
        attn_bias = attn_bias + key_mask

        for blk in self.blocks:
            x = blk(x, attn_bias)
        h_cls = self.norm(x)[:, 0, :]
        return F.normalize(self.mol_out(h_cls).float(), dim=-1)

    def forward(
        self,
        atom_feat: torch.Tensor,
        n_atoms: torch.Tensor,
        bond_mat: torch.Tensor,
        spd_mat: torch.Tensor,
    ) -> torch.Tensor:
        b = atom_feat.shape[0]
        h_atoms = self.atom_in(atom_feat)
        x = torch.cat([self.cls_tok.expand(b, 1, self.d_model), h_atoms], dim=1)

        pair_bias = (self.spd_emb(spd_mat.int()) + self.bond_emb(bond_mat.int())).permute(0, 3, 1, 2).to(dtype=x.dtype)
        attn_bias = F.pad(pair_bias, (1, 0, 1, 0), value=0.0)
        idx = torch.arange(MAX_ATOMS + 1, device=x.device, dtype=torch.int32)
        cls_mask = (idx.view(1, 1, MAX_ATOMS + 1, 1) == 0) | (idx.view(1, 1, 1, MAX_ATOMS + 1) == 0)
        attn_bias = torch.where(cls_mask, self.cls_bias.to(dtype=x.dtype), attn_bias)

        pos = torch.arange(MAX_ATOMS, device=x.device, dtype=torch.int32).unsqueeze(0)
        atom_valid = pos < n_atoms.to(torch.int32).unsqueeze(1)
        tok_valid = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=x.device), atom_valid], dim=1)
        key_mask = torch.where(tok_valid, 0.0, -1e4).to(dtype=x.dtype).view(b, 1, 1, MAX_ATOMS + 1)
        attn_bias = attn_bias + key_mask

        for blk in self.blocks:
            x = blk(x, attn_bias)
        h_cls = self.norm(x)[:, 0, :]
        return F.normalize(self.mol_out(h_cls).float(), dim=-1)


class SpecMolGNNV1(nn.Module):
    """Orthogonal 2D Graphormer + Exact-m/z Fourier Peak/Fusion Transformer."""

    def __init__(
        self,
        spec_dim: int = 512,
        nhead: int = 8,
        peak_layers: int = 6,
        fusion_layers: int = 2,
        mol_dim: int = 384,
        mol_layers: int = 6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = spec_dim
        self.register_buffer("fourier_freqs", (2.0 ** torch.linspace(-2.0, 13.0, N_FOURIER)) * math.pi, persistent=True)
        self.peak_in = nn.Linear(PEAK_RAW_DIM + 4 * N_FOURIER, spec_dim)
        self.meta_proj = nn.Linear(META_DIM, spec_dim)
        self.adduct_emb = nn.Embedding(len(ADDUCT_VOCAB), spec_dim)
        self.cls_spec = nn.Parameter(torch.randn(1, 1, spec_dim) * 0.02)
        self.peak_blocks = nn.ModuleList([PreLNBlock(spec_dim, nhead, spec_dim * 4, dropout=dropout) for _ in range(peak_layers)])
        self.peak_norm = FP32LayerNorm(spec_dim)
        self.cls_mol = nn.Parameter(torch.randn(1, 1, spec_dim) * 0.02)
        self.fusion_blocks = nn.ModuleList([PreLNBlock(spec_dim, nhead, spec_dim * 4, dropout=dropout) for _ in range(fusion_layers)])
        self.fusion_norm = FP32LayerNorm(spec_dim)
        self.spec_proj = nn.Linear(spec_dim, spec_dim)
        self.fp_r2_head = nn.Sequential(nn.Linear(spec_dim, 1024), nn.GELU(), nn.Linear(1024, FP_R2_DIM))
        self.elem_trunk = nn.Sequential(nn.Linear(spec_dim, 256), nn.GELU())
        self.elem_head = nn.Linear(256, ELEM_DIM)
        self.elem_bin_head = nn.Linear(256, ELEM_BIN_DIM)

        self.mol_encoder = MolGraphormerEncoder(d_model=mol_dim, out_dim=spec_dim, nhead=nhead, layers=mol_layers, dropout=dropout)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def _encode_peaks(self, peaks: torch.Tensor) -> torch.Tensor:
        ang_mz = peaks[..., 0:1] * self.fourier_freqs
        ang_nl = peaks[..., 3:4] * self.fourier_freqs
        feat = torch.cat([peaks, torch.sin(ang_mz), torch.cos(ang_mz), torch.sin(ang_nl), torch.cos(ang_nl)], dim=-1)
        return self.peak_in(feat)

    def _encode_peak_bucket(
        self,
        peaks_flat: torch.Tensor,
        meta_flat: torch.Tensor,
        adduct_flat: torch.Tensor,
        peak_len_flat: torch.Tensor,
    ) -> torch.Tensor:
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
            "elem_pred": self.elem_head(eh),
            "elem_bin_logits": self.elem_bin_head(eh),
        }

    def encode_spectra(
        self,
        peaks: torch.Tensor,
        meta: torch.Tensor,
        adduct_id: torch.Tensor,
        peak_len: torch.Tensor,
        spec_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        b, s, p, _ = peaks.shape
        h_flat = self._encode_peak_bucket(
            peaks.view(b * s, p, PEAK_RAW_DIM),
            meta.view(b * s, META_DIM),
            adduct_id.view(b * s),
            peak_len.view(b * s),
        )
        return self._fuse_and_head(h_flat.view(b, s, self.d_model), spec_valid)

    def encode_spectra_bucketed(
        self,
        buckets: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] | tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], ...],
        slot_idx: torch.Tensor,
        spec_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        h_list = [self._encode_peak_bucket(pk, mt, ad, pl) for pk, mt, ad, pl in buckets]
        h_list.append(torch.zeros((1, self.d_model), dtype=h_list[0].dtype, device=h_list[0].device))
        h_pad = torch.cat(h_list, dim=0)
        return self._fuse_and_head(h_pad[slot_idx], spec_valid)

    def encode_molecules(
        self,
        atom_feat: torch.Tensor,
        n_atoms: torch.Tensor,
        bond_mat: torch.Tensor,
        spd_mat: torch.Tensor,
    ) -> torch.Tensor:
        return self.mol_encoder(atom_feat, n_atoms, bond_mat, spd_mat)

    def forward(
        self,
        peaks: torch.Tensor,
        meta: torch.Tensor,
        adduct_id: torch.Tensor,
        peak_len: torch.Tensor,
        spec_valid: torch.Tensor,
        atom_feat: torch.Tensor,
        n_atoms: torch.Tensor,
        bond_mat: torch.Tensor,
        spd_mat: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        out = self.encode_spectra(peaks, meta, adduct_id, peak_len, spec_valid)
        out["z_mol"] = self.encode_molecules(atom_feat, n_atoms, bond_mat, spd_mat)
        return out

    def forward_bucketed(
        self,
        buckets: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] | tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], ...],
        slot_idx: torch.Tensor,
        spec_valid: torch.Tensor,
        atom_feat: torch.Tensor,
        n_atoms: torch.Tensor,
        bond_mat: torch.Tensor,
        spd_mat: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        out = self.encode_spectra_bucketed(buckets, slot_idx, spec_valid)
        out["z_mol"] = self.encode_molecules(atom_feat, n_atoms, bond_mat, spd_mat)
        return out

    def compute_losses(
        self,
        out: dict[str, torch.Tensor],
        fp_r2_bin: torch.Tensor,
        elem_target: torch.Tensor,
        elem_bin: torch.Tensor,
        w_r2: float = 0.8,
        w_elem: float = 0.2,
    ) -> dict[str, torch.Tensor]:
        z_spec, z_mol = out["z_spec"].float(), out["z_mol"].float()
        scale = torch.clamp(self.logit_scale, min=-0.5, max=math.log(50.0)).exp()
        logits = (z_spec @ z_mol.t()) * scale
        labels = torch.arange(logits.shape[0], device=logits.device)
        clip_loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))

        r2_logits, r2_tgt = out["fp_r2_logits"].float(), fp_r2_bin.float()
        r2_tan = soft_tanimoto(torch.sigmoid(r2_logits), r2_tgt).mean()
        r2_loss = F.binary_cross_entropy_with_logits(r2_logits, r2_tgt) + (1.0 - r2_tan)

        elem_diff = (out["elem_pred"].float() - elem_target.float()).abs()
        smooth_l1 = torch.where(elem_diff < 1.0, 0.5 * elem_diff * elem_diff, elem_diff - 0.5).mean()
        elem_loss = smooth_l1 + 0.5 * F.binary_cross_entropy_with_logits(
            out["elem_bin_logits"].float(), elem_bin.float()
        )
        total = clip_loss + w_r2 * r2_loss + w_elem * elem_loss
        return {"total": total, "clip": clip_loss, "r2_tan": r2_tan}
